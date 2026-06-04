import os
import json
from typing import Any, Dict, Iterable, Optional

import logging
from omegaconf import OmegaConf
from pathlib import Path
import numpy as np


def load_ground_truth_capo(args, cf_seqs: Iterable, project_root: str, logger=None) -> Dict[tuple, float]:
    """
    Load ground truth CAPO from the JSON file produced by `pipelines/compute_mimic_extract_ground_truth.py`.

    Returns a dict keyed by `tuple(cf_seq)` with float values.
    """
    ground_truth_file = args.dataset.ground_truth_output_file
    if not os.path.isabs(ground_truth_file):
        ground_truth_file = os.path.join(project_root, ground_truth_file)

    with open(ground_truth_file, "r") as f:
        ground_truth_data = json.load(f)

    ground_truth_apo: Dict[tuple, float] = {}
    for seq_str, val in ground_truth_data["ground_truth_capo"].items():
        seq_tuple = tuple(eval(seq_str))  # stored as str(tuple/list)
        ground_truth_apo[seq_tuple] = float(val)

    if logger is not None:
        logger.info("Ground truth CAPO loaded from file:")
        for seq in cf_seqs:
            logger.info(f"  {tuple(seq)}: {ground_truth_apo[tuple(seq)]:.4f}")

    return ground_truth_apo


def export_capo_results(
    *,
    model_name: str,
    dataset_name: str,
    capo_results: Dict[tuple, Dict[str, Any]],
    ground_truth_apo: Dict[tuple, float],
    cf_seqs: Iterable,
    output_dir,
    args,
    estimate_field: str,
    bias_field: str,
    results_filename: str,
    best_hparams: Optional[Dict[str, Any]] = None,
    outcome_scale: Optional[Dict[str, Any]] = None,
    logger=None,
) -> Dict[str, Any]:
    """
    Export CAPO estimation results to a JSON summary + the resolved Hydra config YAML.

    This standardizes the output format across pipelines (D3-Net, DLTMLE, IGC, DeepACE, LTMLE, g-computation).
    """
    results_summary: Dict[str, Any] = {
        "model": model_name,
        "exp_config": OmegaConf.to_container(args.exp, resolve=True) if hasattr(args, "exp") else None,
        "dataset_config": OmegaConf.to_container(args.dataset, resolve=True),
        "model_config": OmegaConf.to_container(args.model, resolve=True),
        "hyperparameter_tuning": {
            "enabled": bool(args.model.get("tune_hparams", False)),
            "best_hyperparameters": best_hparams if best_hparams else None,
            "tune_range": args.model.get("tune_range", None),
        },
        "results": {},
    }
    if outcome_scale is not None:
        results_summary["outcome_scale"] = outcome_scale

    for cf_seq in cf_seqs:
        seq_key = str(list(cf_seq))
        results_summary["results"][seq_key] = {
            "ground_truth": float(ground_truth_apo[tuple(cf_seq)]),
            estimate_field: float(capo_results[tuple(cf_seq)][estimate_field]),
            bias_field: float(capo_results[tuple(cf_seq)][bias_field]),
        }

    results_file = output_dir / results_filename
    with open(results_file, "w") as f:
        json.dump(results_summary, f, indent=2)

    config_file = output_dir / f"{model_name}_{dataset_name}_experiment_config.yaml"
    with open(config_file, "w") as f:
        OmegaConf.save(args, f)

    if logger is not None:
        logger.info(f"Results exported to {output_dir}")

    return results_summary


def export_capo_results_multi(
    *,
    model_name: str,
    dataset_name: str,
    per_sequence_results: Dict[tuple, Dict[str, Any]],
    ground_truth_apo: Dict[tuple, float],
    cf_seqs: Iterable,
    output_dir,
    args,
    results_filename: str,
    best_hparams: Optional[Dict[str, Any]] = None,
    outcome_scale: Optional[Dict[str, Any]] = None,
    logger=None,
) -> Dict[str, Any]:
    """
    Export CAPO results when each sequence has multiple metrics (e.g., gcomp + ltmle).

    `per_sequence_results[(...)]` should be a dict of JSON-serializable scalars, e.g.:
      {"gcomp_estimate": 0.1, "gcomp_bias": 0.01, "ltmle_estimate": 0.09, "ltmle_bias": 0.0}
    """
    results_summary: Dict[str, Any] = {
        "model": model_name,
        "exp_config": OmegaConf.to_container(args.exp, resolve=True) if hasattr(args, "exp") else None,
        "dataset_config": OmegaConf.to_container(args.dataset, resolve=True),
        "model_config": OmegaConf.to_container(args.model, resolve=True),
        "hyperparameter_tuning": {
            "enabled": bool(args.model.get("tune_hparams", False)),
            "best_hyperparameters": best_hparams if best_hparams else None,
            "tune_range": args.model.get("tune_range", None),
        },
        "results": {},
    }
    if outcome_scale is not None:
        results_summary["outcome_scale"] = outcome_scale

    for cf_seq in cf_seqs:
        seq_key = str(list(cf_seq))
        seq_name = tuple(cf_seq)
        row = {"ground_truth": float(ground_truth_apo[seq_name])}

        # Copy and cast to float where appropriate
        for k, v in per_sequence_results[seq_name].items():
            try:
                row[k] = float(v)
            except Exception:
                row[k] = v
        results_summary["results"][seq_key] = row

    results_file = output_dir / results_filename
    with open(results_file, "w") as f:
        json.dump(results_summary, f, indent=2)

    config_file = output_dir / f"{model_name}_{dataset_name}_experiment_config.yaml"
    with open(config_file, "w") as f:
        OmegaConf.save(args, f)

    if logger is not None:
        logger.info(f"Results exported to {output_dir}")

    return results_summary


def _setup_file_logging(output_dir: Path, filename: str) -> Path:
    """
    Write logs to `output_dir/filename` in addition to console.
    """
    log_path = output_dir / filename
    root_logger = logging.getLogger()

    # Avoid adding duplicate file handlers (e.g. if Hydra re-invokes main).
    for h in root_logger.handlers:
        if isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == str(log_path):
            return log_path

    fh = logging.FileHandler(log_path, mode="w")
    fh.setLevel(logging.INFO)
    fh.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(name)s - %(message)s"))
    root_logger.addHandler(fh)
    return log_path


def infer_y_bounds_from_mimic_splits(*splits, y_index: int = 0):
    """Return (y_max, y_min) from MIMIC arrays shaped (n, T, d), using Y at index `y_index`."""
    arrs = [np.asarray(a) for a in splits if a is not None]
    if not arrs:
        raise ValueError("Could not infer y bounds: no non-NaN Y values found in provided splits.")
    if any(a.ndim != 3 for a in arrs):
        bad = next(a for a in arrs if a.ndim != 3)
        raise ValueError(f"Expected a 3D array (n, T, d) for MIMIC splits, got shape={bad.shape}")

    y = np.concatenate([a[..., y_index].reshape(-1) for a in arrs], axis=0)
    y = y[~np.isnan(y)]
    if y.size == 0:
        raise ValueError("Could not infer y bounds: no non-NaN Y values found in provided splits.")
    return float(y.max() + 0.001), float(y.min() - 0.001) # the small offset is to stabilize LTMLE, because the one-step LTMLE operate on the logit space.


def load_mimic_dataset_collection(args, cf_seq, project_root: str, seed: int):
    """Instantiate MIMICSynDatasetCollection for mimic_extract or mimic_extract_complex."""
    dataset_name = args.dataset.name
    h5file_path = os.path.join(project_root, args.dataset.h5file_path)
    if dataset_name.startswith("mimic_extract_complex"):
        from src.data.mimic_extract_complex.dataset import MIMICSynDatasetCollection
    elif dataset_name.startswith("mimic_extract"):
        from src.data.mimic_extract.dataset import MIMICSynDatasetCollection
    else:
        raise ValueError(f"Invalid dataset kind: {dataset_name}")

    return MIMICSynDatasetCollection(
        num_patients=args.dataset.num_patients,
        config=args.dataset,
        h5file_path=h5file_path,
        cf_treatment_sequence=cf_seq,
        seed=seed,
    )


def close_mimic_data_cache(dataset_name: str, logger=None) -> None:
    """Close cached MIMIC HDF5 handles after dataset construction."""
    if not dataset_name.startswith("mimic_extract"):
        return
    try:
        if dataset_name.startswith("mimic_extract_complex"):
            from src.data.mimic_extract_complex.dataset import MIMICDataCache
        elif dataset_name.startswith("mimic_extract"):
            from src.data.mimic_extract.dataset import MIMICDataCache
        else:
            return
        MIMICDataCache.close_all()
    except Exception as e:
        if logger is not None:
            logger.warning(f"Failed to close MIMIC H5 cache cleanly: {e}")
