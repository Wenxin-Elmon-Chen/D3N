import sys
import os

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, project_root)
sys.path.insert(0, os.path.join(project_root, "src"))
sys.path.insert(0, os.path.join(project_root, "runnables"))

from copy import deepcopy
from pathlib import Path

import logging
import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer, seed_everything
from torch.utils.data import DataLoader, Dataset

from src.models.igc import IGC
from pipelines.pipeline_utils import (
    load_ground_truth_capo,
    export_capo_results,
    _setup_file_logging,
    load_mimic_dataset_collection,
    close_mimic_data_cache,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
torch.set_default_dtype(torch.double)


class RebuttalIGC(IGC):
    """
    IGC variant for the rebuttal pipeline.

    The upstream `IGC.forward()` builds multi-step training tensors by assigning predictions into
    zero-initialized tensors, which breaks autograd for `projection_horizon > 0`.
    Here we accumulate tensors in Python lists and `torch.stack(...)` them instead.
    """

    def forward(self, batch):
        prev_treatments = batch["prev_treatments"]
        vitals = batch["vitals"] if self.has_vitals else None
        prev_outputs = batch["prev_outputs"]
        static_features = batch["static_features"]
        curr_treatments = batch["current_treatments"]
        active_entries = batch["active_entries"].clone()

        batch_size = prev_treatments.size(0)
        time_dim = prev_treatments.size(1)

        if self.training:
            if self.projection_horizon == 0:
                hr = self.build_hr(prev_treatments, vitals, prev_outputs, static_features, active_entries)
                pred_factuals = self.G_comp_heads[0].build_outcome(hr, curr_treatments)
                pred_pseudos = None
                pseudo_outcomes = None
                return pred_factuals, pred_pseudos, pseudo_outcomes, active_entries

            pred_pseudos_steps = []
            pseudo_outcomes_steps = []
            active_entries_steps = []

            for t in range(1, time_dim - self.projection_horizon):
                current_active_entries = batch["active_entries"].clone()
                current_active_entries[:, int(t + self.projection_horizon) :] = 0.0
                active_entries_steps.append(current_active_entries[:, t + self.projection_horizon - 1, :])

                with torch.no_grad():
                    indexes_cf = (torch.arange(0, time_dim, device=self.device) >= t - 1) * (
                        torch.arange(0, time_dim, device=self.device) < t + self.projection_horizon
                    )
                    curr_treatments_cf = curr_treatments.clone()
                    curr_treatments_cf[:, indexes_cf, :] = self.treatment_sequence.to(self.device)
                    prev_treatments_cf = torch.concat(
                        (prev_treatments[:, :1, :], curr_treatments_cf[:, :-1, :]),
                        dim=1,
                    )

                    hr_cf = self.build_hr(
                        prev_treatments_cf, vitals, prev_outputs, static_features, current_active_entries
                    )
                    pseudo_outcomes_list = []
                    for i in range(self.projection_horizon, 0, -1):
                        pseudo_outcome = self.G_comp_heads[i].build_outcome(hr_cf, curr_treatments_cf)[:, t + i - 1, :]
                        pseudo_outcomes_list.append(pseudo_outcome)
                    pseudo_outcomes = torch.stack(
                        list(reversed(pseudo_outcomes_list)) + [batch["outputs"][:, t + self.projection_horizon - 1, :]],
                        dim=1,
                    )

                hr = self.build_hr(prev_treatments, vitals, prev_outputs, static_features, current_active_entries)
                pred_pseudos_list = []
                for i in range(self.projection_horizon, -1, -1):
                    pred_pseudo = self.G_comp_heads[i].build_outcome(hr, curr_treatments)[:, t + i - 1, :]
                    pred_pseudos_list.append(pred_pseudo)
                pred_pseudos = torch.stack(list(reversed(pred_pseudos_list)), dim=1)

                pred_pseudos_steps.append(pred_pseudos)
                pseudo_outcomes_steps.append(pseudo_outcomes)

            if not pred_pseudos_steps:
                raise ValueError(
                    "IGC multi-step training produced no valid start times. "
                    "This usually means the input sequence is too short for the requested projection horizon."
                )

            pred_pseudos_all_steps = torch.stack(pred_pseudos_steps, dim=1)
            pseudo_outcomes_all_steps = torch.stack(pseudo_outcomes_steps, dim=1)
            active_entries_all_steps = torch.stack(active_entries_steps, dim=1)
            return None, pred_pseudos_all_steps, pseudo_outcomes_all_steps, active_entries_all_steps

        return super().forward(batch)


class IGCMIMICDataset(Dataset):
    """
    Lightweight dataset wrapper that exposes the sequence tensors expected by `src.models.igc.IGC`.

    Raw semi-synthetic MIMIC layout:
      raw[..., 0]   = Y_t
      raw[..., 1]   = A_t
      raw[..., 2:-1]= vitals_t
      raw[..., -1]  = Y_{t-1}
    """

    def __init__(
        self,
        raw_mimic_array: np.ndarray,
        *,
        subset_name: str,
        scaling_params: dict,
        static_dim: int = 1,
        counterfactual_treatment_seq=None,
    ):
        self.raw = np.asarray(raw_mimic_array, dtype=float)
        if self.raw.ndim != 3 or self.raw.shape[-1] < 4:
            raise ValueError(f"Expected raw MIMIC array of shape (n, T, d>=4), got {self.raw.shape}")

        self.subset_name = subset_name
        self.scaling_params = scaling_params
        self.static_dim = int(static_dim)
        self.counterfactual_treatment_seq = counterfactual_treatment_seq
        self._build_data()

    def _build_data(self):
        n, T, _ = self.raw.shape
        y_mean = float(np.asarray(self.scaling_params["output_means"]).reshape(-1)[0])
        y_std = float(np.asarray(self.scaling_params["output_stds"]).reshape(-1)[0])
        y_std = max(y_std, 1e-8)

        Y = self.raw[:, :, 0:1]
        A = self.raw[:, :, 1:2].copy()
        vitals = self.raw[:, :, 2:-1]
        Y_prev = self.raw[:, :, -1:]

        if self.counterfactual_treatment_seq is not None:
            cf_seq = np.asarray(self.counterfactual_treatment_seq, dtype=float).reshape(T)
            A[:, :, 0] = cf_seq

        # Append a masked dummy timestep so full-horizon IGC training still has one valid start time.
        A_pad = np.concatenate([A, np.zeros((n, 1, A.shape[-1]), dtype=float)], axis=1)
        vitals_pad = np.concatenate([vitals, vitals[:, -1:, :]], axis=1)
        Y_pad = np.concatenate([Y, np.zeros((n, 1, Y.shape[-1]), dtype=float)], axis=1)
        Y_prev_pad = np.concatenate([Y_prev, Y[:, -1:, :]], axis=1)

        prev_treatments = np.zeros_like(A_pad)
        prev_treatments[:, 1:, :] = A_pad[:, :-1, :]

        next_vitals = np.zeros((n, max(T, 0), vitals.shape[-1]), dtype=float)
        if T > 0:
            next_vitals[:, :-1, :] = vitals[:, 1:, :]
            next_vitals[:, -1, :] = vitals[:, -1, :]

        active_entries = np.ones((n, T + 1, 1), dtype=float)
        active_entries[:, -1, :] = 0.0

        self.data = {
            "sequence_lengths": np.full(n, T, dtype=int),
            "prev_treatments": prev_treatments.astype(float),
            "current_treatments": A_pad.astype(float),
            "vitals": vitals_pad.astype(float),
            "next_vitals": next_vitals,
            "static_features": np.zeros((n, self.static_dim), dtype=float),
            "active_entries": active_entries,
            "unscaled_outputs": Y_pad.astype(float),
            "outputs": ((Y_pad - y_mean) / y_std).astype(float),
            "prev_outputs": ((Y_prev_pad - y_mean) / y_std).astype(float),
        }

    def __len__(self):
        return int(self.raw.shape[0])

    def __getitem__(self, idx):
        return {
            "sequence_lengths": torch.tensor(self.data["sequence_lengths"][idx], dtype=torch.long),
            "prev_treatments": torch.tensor(self.data["prev_treatments"][idx], dtype=torch.double),
            "current_treatments": torch.tensor(self.data["current_treatments"][idx], dtype=torch.double),
            "vitals": torch.tensor(self.data["vitals"][idx], dtype=torch.double),
            "next_vitals": torch.tensor(self.data["next_vitals"][idx], dtype=torch.double),
            "static_features": torch.tensor(self.data["static_features"][idx], dtype=torch.double),
            "active_entries": torch.tensor(self.data["active_entries"][idx], dtype=torch.double),
            "unscaled_outputs": torch.tensor(self.data["unscaled_outputs"][idx], dtype=torch.double),
            "outputs": torch.tensor(self.data["outputs"][idx], dtype=torch.double),
            "prev_outputs": torch.tensor(self.data["prev_outputs"][idx], dtype=torch.double),
        }


def _combine_train_val(train_split, val_split, dataset_kind: str):
    if dataset_kind.startswith("mimic_extract"):
        return np.concatenate([train_split, val_split], axis=0)
    raise ValueError(f"Invalid dataset kind: {dataset_kind}")


def _compute_output_scaling(raw_mimic_array: np.ndarray):
    y = np.asarray(raw_mimic_array)[..., 0].reshape(-1)
    y = y[~np.isnan(y)]
    if y.size == 0:
        raise ValueError("Could not compute IGC scaling parameters: no non-NaN outcomes found.")
    return {
        "output_means": np.array([float(y.mean())]),
        "output_stds": np.array([float(max(y.std(), 1e-8))]),
    }


def _get_igc_name(args: DictConfig):
    return args.model.get("name", "igc")


def _set_igc_hparam(args: DictConfig, key: str, value):
    if hasattr(args.model, key):
        setattr(args.model, key, value)


def _build_igc_args(args: DictConfig, cf_seq, max_seq_length: int, projection_horizon: int):
    return OmegaConf.create(
        {
            "exp": {
                "seed": int(args.exp.seed),
                "gpus": list(args.exp.get("gpus", [])),
                "max_epochs": int(args.exp.max_epochs),
                "logging": False,
                "update_alpha": bool(args.exp.get("update_alpha", False)),
                "unscale_rmse": False,
                "percentage_rmse": False,
            },
            "dataset": {
                "val_batch_size": int(args.dataset.get("val_batch_size", args.model.get("batch_size", 128))),
                "projection_horizon": int(projection_horizon),
                "treatment_sequence": [[float(a)] for a in cf_seq],
            },
            "model": {
                "name": _get_igc_name(args),
                "dim_treatments": int(args.dataset.dim_treatments),
                "dim_vitals": int(args.dataset.get("dim_vitals", args.dataset.dim_dynamic - args.dataset.dim_outcomes)),
                "dim_static_features": int(args.dataset.dim_static),
                "dim_outcomes": int(args.dataset.dim_outcomes),
                "igc": {
                    "max_seq_length": int(max_seq_length),
                    "seq_hidden_units": int(args.model.seq_hidden_units),
                    "hr_size": int(args.model.hr_size),
                    "fc_hidden_units": int(args.model.fc_hidden_units),
                    "dropout_rate": float(args.model.dropout_rate),
                    "num_layer": int(args.model.get("num_layer", 1)),
                    "num_heads": int(args.model.get("num_heads", 1)),
                    "max_grad_norm": float(args.model.get("max_grad_norm", 0.0)),
                    "batch_size": int(args.model.get("batch_size", 128)),
                    "attn_dropout": bool(args.model.get("attn_dropout", True)),
                    "disable_cross_attention": bool(args.model.get("disable_cross_attention", False)),
                    "isolate_subnetwork": args.model.get("isolate_subnetwork", "_"),
                    "projection_horizon": int(projection_horizon),
                    "self_positional_encoding": {
                        "absolute": bool(args.model.get("self_positional_encoding_absolute", False)),
                        "trainable": bool(args.model.get("self_positional_encoding_trainable", True)),
                        "max_relative_position": int(args.model.get("self_positional_encoding_max_relative_position", max_seq_length)),
                    },
                    "optimizer": {
                        "optimizer_cls": args.model.get("optimizer_cls", "adam"),
                        "learning_rate": float(args.model.get("learning_rate", 1e-3)),
                        "weight_decay": float(args.model.get("weight_decay", 0.0)),
                        "lr_scheduler": bool(args.model.get("lr_scheduler", False)),
                    },
                },
            },
        }
    )


def _trainer_kwargs(args: DictConfig):
    kwargs = {"enable_checkpointing": False, "enable_progress_bar": False}
    if len(args.exp.gpus) > 0 and torch.cuda.is_available():
        kwargs.update({"accelerator": "gpu", "devices": [int(args.exp.gpus[0])]})
    else:
        kwargs["accelerator"] = "cpu"
    return kwargs


def _extract_terminal_predictions(preds: np.ndarray):
    preds = np.asarray(preds)
    if preds.ndim == 3:
        return preds[:, -1, 0]
    if preds.ndim == 2:
        return preds[:, -1]
    if preds.ndim == 1:
        return preds
    raise ValueError(f"Unexpected IGC prediction shape: {preds.shape}")


def train_igc_model(train_dataset, val_dataset, args, cf_seq):
    projection_horizon = len(cf_seq) - 1
    igc_args = _build_igc_args(
        args=args,
        cf_seq=cf_seq,
        max_seq_length=train_dataset.data["current_treatments"].shape[1],
        projection_horizon=projection_horizon,
    )
    igc_cfg = igc_args.model.igc

    model = RebuttalIGC(
        igc_args,
        dataset_collection=None,
        autoregressive=True,
        has_vitals=True,
        projection_horizon=projection_horizon,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(igc_cfg.batch_size),
        shuffle=True,
        drop_last=True,
    )
    val_loader = None
    if val_dataset is not None:
        val_loader = DataLoader(
            val_dataset,
            batch_size=int(igc_args.dataset.val_batch_size),
            shuffle=False,
        )

    trainer = Trainer(
        max_epochs=int(args.exp.max_epochs),
        logger=False,
        gradient_clip_val=float(igc_cfg.max_grad_norm),
        **_trainer_kwargs(args),
    )
    if val_loader is None:
        trainer.fit(model, train_loader)
    else:
        trainer.fit(model, train_loader, val_loader)
    return model, trainer


def tune_hyperparameters(train_dataset, val_dataset, args, cf_seq):
    tune_range = int(args.model.get("tune_range", 0))
    logger.info(f"Running simple random search with {tune_range} trials")

    hparams_grid = {k: v for k, v in args.model.get("hparams_grid", {}).items() if v is not None and len(v) > 0}
    if not hparams_grid:
        logger.warning("No hyperparameter grid specified. Skipping tuning.")
        return None

    logger.info(f"Tuning hyperparameters: {list(hparams_grid.keys())}")
    best_loss = float("inf")
    best_config = None

    import random

    for trial in range(tune_range):
        trial_config = {k: random.choice(v) for k, v in hparams_grid.items()}
        logger.info(f"Trial {trial + 1}/{tune_range}: {trial_config}")

        trial_args = deepcopy(args)
        for k, v in trial_config.items():
            _set_igc_hparam(trial_args, k, v)

        try:
            model, _ = train_igc_model(train_dataset, val_dataset, trial_args, cf_seq)
            preds = model.get_predictions(val_dataset)
            pred_terminal = _extract_terminal_predictions(preds)
            true_terminal = val_dataset.data["outputs"][:, -1, 0]
            val_loss = float(np.mean((pred_terminal - true_terminal) ** 2))
            logger.info(f"  Trial val terminal MSE: {val_loss:.6f}")

            if val_loss < best_loss:
                best_loss = val_loss
                best_config = trial_config.copy()
                logger.info(f"  New best loss: {best_loss:.6f}")
        except Exception as e:
            logger.warning(f"  Trial failed: {e}")
            continue

    if best_config:
        logger.info(f"Best hyperparameters found: {best_config} (loss: {best_loss:.6f})")
    else:
        logger.warning("No successful trials completed.")
    return best_config


def estimate_capo_for_one_sequence(model: IGC, eval_dataset: IGCMIMICDataset):
    preds = model.get_predictions(eval_dataset)
    pred_terminal = _extract_terminal_predictions(preds)
    y_mean = float(np.asarray(eval_dataset.scaling_params["output_means"]).reshape(-1)[0])
    y_std = float(np.asarray(eval_dataset.scaling_params["output_stds"]).reshape(-1)[0])
    return float(np.mean(pred_terminal) * y_std + y_mean)


@hydra.main(config_name="config.yaml", config_path="../config/", version_base=None)
def main(args: DictConfig):
    """
    Training / evaluation script for IGC (IGC-net) CAPO estimation.
    """
    results = {}

    OmegaConf.set_struct(args, False)
    OmegaConf.register_new_resolver("sum", lambda x, y: x + y, replace=True)
    logger.info("\n" + OmegaConf.to_yaml(args, resolve=True))

    # Split randomness: keep data generation fixed while training varies by experiment seed.
    exp_seed = int(args.exp.seed)
    seed_everything(exp_seed)

    dataset_collections = {}
    cf_seqs = [tuple(list(seq)) for seq in args.dataset.cf_seqs]
    for cf_seq in cf_seqs:
        dataset_collections[tuple(cf_seq)] = load_mimic_dataset_collection(
            args, cf_seq, project_root, exp_seed
        )

    for cf_seq, dataset_collection in dataset_collections.items():
        logger.info(f"Dataset loaded for cf_seq: {cf_seq}")
        logger.info(f"Train samples: {len(dataset_collection.train_f)}")
        logger.info(f"Val samples: {len(dataset_collection.val_f)}")

    close_mimic_data_cache(args.dataset.name, logger=logger)

    seed_everything(exp_seed)

    base_output_dir = Path(os.path.join(project_root, args.exp.output_dir))
    output_dir = base_output_dir / f"exp_seed={exp_seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_name = _get_igc_name(args)
    log_path = _setup_file_logging(output_dir, f"{model_name}_{args.dataset.name}_seed={exp_seed}_log.txt")
    logger.info(f"Logging to {log_path}")

    logger.info("Loading ground truth CAPO...")
    ground_truth_apo = load_ground_truth_capo(args, cf_seqs, project_root=project_root, logger=logger)

    best_hparams = None
    if bool(args.model.get("tune_hparams", False)):
        seq_t = tuple(cf_seqs[0])
        logger.info(f"Tuning hyperparameters for cf_seq={seq_t} ...")
        train_raw = dataset_collections[seq_t].train_f
        val_raw = dataset_collections[seq_t].val_f
        scaling_params = _compute_output_scaling(train_raw)
        train_dataset = IGCMIMICDataset(
            train_raw,
            subset_name="train",
            scaling_params=scaling_params,
            static_dim=int(args.dataset.dim_static),
        )
        val_dataset = IGCMIMICDataset(
            val_raw,
            subset_name="val",
            scaling_params=scaling_params,
            static_dim=int(args.dataset.dim_static),
        )
        best_hparams = tune_hyperparameters(train_dataset, val_dataset, args, seq_t)

    logger.info("Training a separate IGC model for each counterfactual sequence...")
    for cf_seq in cf_seqs:
        seq_t = tuple(cf_seq)
        seq_args = deepcopy(args)
        if best_hparams:
            for k, v in best_hparams.items():
                _set_igc_hparam(seq_args, k, v)

        concat_raw = _combine_train_val(
            dataset_collections[seq_t].train_f,
            dataset_collections[seq_t].val_f,
            args.dataset.name,
        )
        scaling_params = _compute_output_scaling(concat_raw)

        train_dataset = IGCMIMICDataset(
            concat_raw,
            subset_name="train+val",
            scaling_params=scaling_params,
            static_dim=int(args.dataset.dim_static),
        )
        model, _ = train_igc_model(train_dataset, None, seq_args, seq_t)

        # No sample splitting: evaluate on the same factual population used for final fitting.
        eval_dataset = IGCMIMICDataset(
            concat_raw,
            subset_name="train+val_cf",
            scaling_params=scaling_params,
            static_dim=int(args.dataset.dim_static),
            counterfactual_treatment_seq=cf_seq,
        )
        igc_estimate = estimate_capo_for_one_sequence(model, eval_dataset)
        igc_bias = igc_estimate - ground_truth_apo[seq_t]

        logger.info(f"Results for {cf_seq}:")
        logger.info(f"  Ground truth: {ground_truth_apo[seq_t]:.6f}")
        logger.info(f"  IGC:          {igc_estimate:.6f} (bias: {igc_bias:.6f})")

        results[seq_t] = {
            "igc_estimate": igc_estimate,
            "igc_bias": igc_bias,
            "ground_truth": ground_truth_apo[seq_t],
        }

    logger.info("Exporting results...")
    export_capo_results(
        model_name=model_name,
        dataset_name=args.dataset.name,
        capo_results=results,
        ground_truth_apo=ground_truth_apo,
        cf_seqs=cf_seqs,
        output_dir=output_dir,
        args=args,
        estimate_field="igc_estimate",
        bias_field="igc_bias",
        results_filename=f"{model_name}_{args.dataset.name}_capo_results.json",
        best_hparams=best_hparams,
        logger=logger,
    )

    return results


if __name__ == "__main__":
    argv_rest = sys.argv[1:]
    if not any(a.startswith("+dataset=") or a.startswith("dataset=") for a in argv_rest):
        sys.argv.append("+dataset=mimic_extract")
    if not any(a.startswith("+model=") or a.startswith("model=") for a in argv_rest):
        sys.argv.append("+model=igc_tuned_tau15_numz5")
    main()
