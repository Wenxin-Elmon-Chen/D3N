D3-Net Paper Experiment Reproduction
====================================

This folder contains the code and Hydra configs needed to reproduce the main D3-Net vs baseline experiments: tau-step-ahead CAPO prediction on 6 MIMIC-Extract semi-synthetic DGPs.

The private MIMIC-Extract data files and generated result files are intentionally not included. To run the experiments, place the private HDF5 file at:

```text
data/semi-syn/MIMIC_Extract/all_hourly_data.h5
```

Generated Monte Carlo ground-truth files will also be written under `data/semi-syn/MIMIC_Extract/`.

## Setup

Create an environment and install the Python dependencies:

```console
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run commands from this repository root. Pipeline scripts add `src/` and `runnables/` to `sys.path` automatically.

The LTMLE and g-computation baselines call R through `rpy2` and use `runnables/ltmle_runner_capo.R`. The included `renv.lock` is a reference for the R package environment (`ltmle`, `SuperLearner`, `arm`, `xgboost`, `randomForest`).

## Included Code

- `config/`: dataset and model configs for the 6 paper DGPs and 6 methods.
- `src/`: MIMIC semi-synthetic data generators and model implementations.
- `pipelines/`: experiment launchers, training/evaluation entrypoints, shared utilities, and ground-truth generation.
- `runnables/`: data adapters and R runner for LTMLE/g-computation.

## Experiments

| Launcher | Hardware | Methods | Default seeds |
|----------|----------|---------|---------------|
| `pipelines/pipelines_python.sh` | GPU + CPU | DLTMLE-Correct, D3-Net, IGC-net, DeepACE | 1800–1819 |
| `pipelines/pipelines_r.sh` | CPU + R | LTMLE, g-computation | 1800–1819 |

All launchers sweep 6 datasets: `mimic_extract_{tau10,tau20}` and `mimic_extract_complex_{tau10,tau20}` (where bare names use tau=15).

Full reproduction job counts (20 repeats): Python launcher 480 jobs, R launcher 240 jobs.

## Reproduction Flow

Run all commands from this directory.

1. Place the private MIMIC-Extract HDF5 file at the path above.

2. Generate ground-truth CAPO JSON files for each dataset:

```console
for dataset in mimic_extract_tau10 mimic_extract mimic_extract_tau20 \
               mimic_extract_complex_tau10 mimic_extract_complex mimic_extract_complex_tau20; do
  python pipelines/compute_mimic_extract_ground_truth.py +dataset=${dataset}
done
```

3. Run the experiment launchers:

```console
bash pipelines/pipelines_python.sh
bash pipelines/pipelines_r.sh
```

Override concurrency and seeds via environment variables, e.g. `GPU_IDS=0,1 N_REPEATS=20 EXP_SEED_START=1800 MAX_CPU_JOBS=1`.

4. Results are written under `results/<model_name>/exp_seed=<seed>/`.

5. Aggregate results into summary tables:

```console
python pipelines/aggregate_results.py
```

## Acknowledgments

This repository builds on the code structure adapted from the [G-transformer](https://github.com/konstantinhess/G_transformer) and [DeepLTMLE](https://github.com/shirakawatoru/dltmle-icml-2024). We thank the authors of those projects for making their work available.