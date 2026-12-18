# IRTGD：Invariant Robust Tensor Gradient Descent

## Overview

[**Invariant Robust Estimation for Sparse Tucker Tensor Models under Heavy-Tailed Distributions**](https://www.jmlr.org/papers/v27/26-1938.html)<br>
Xiaoyu Zhang, Zhiyun Fan, Wenyang Zhang, and Di Wang<br>
*Journal of Machine Learning Research*, 27(276), 1–93, 2026

## Requirements

Use a fresh Python 3.12 environment and run all commands from the repository root.

```bash
python -m pip install -r requirements.txt
```

The Quick Start and simulations generate their own data. Only the EEG and HyperLeaf analyses require additional files.

## Repository Structure

| Path | Contents |
| --- | --- |
| [`algorithms/functions.py`](algorithms/functions.py) | Third-order tensor regression, initialization, and cross-validation |
| [`algorithms/functions_4d.py`](algorithms/functions_4d.py) | Fourth-order tensor regression |
| [`simulation/`](simulation/) | Simulation scripts, Slurm jobs, plotting code, and reference figures |
| [`realdata/`](realdata/) | EEG and HyperLeaf preprocessing, model fitting, saved fits, and analysis scripts |

## Quick Start

Run the two Python blocks in the same session. The first generates 400 observations with 8 × 8 × 8 tensor predictors and heavy-tailed noise, fits IRTGD with Tucker rank (2, 2, 2), and computes predictions. For linear regression, `train` uses the method name `'srgd'` for IRTGD.

```python
import numpy as np
from algorithms.functions import TuckerState, TrainConfig, sparse_hooi_init, train

rng = np.random.default_rng(20261030)
n, shape, ranks = 400, (8, 8, 8), (2, 2, 2)
factors = []
for p, r in zip(shape, ranks):
    U = np.zeros((p, r))
    U[:4] = np.linalg.qr(rng.normal(size=(4, r)))[0]
    factors.append(U)

truth = TuckerState(rng.normal(size=ranks), factors)
A_star = truth.to_tensor()
X = rng.normal(size=(n, *shape))
y = np.einsum('nijk,ijk->n', X, A_star) + 0.1 * rng.standard_t(3, size=n)

state0 = sparse_hooi_init(
    X, y, ranks=ranks, sparsity=(6, 6, 6),
    R=0.99, truncation='quant', init_method='linear', n_iter=5,
)
cfg = TrainConfig(
    eta=0.05, max_iter=100, tau=np.sqrt(n / np.log(max(shape))),
    clip_type='blockwise', sparsity=(4, 4, 4),
    tol=0.0, verbose=0, qr_every=0,
)
state_hat, history = train(state0, X, y, 'srgd', cfg, A_star=A_star)
A_hat = state_hat.to_tensor()
y_hat = np.einsum('nijk,ijk->n', X, A_hat)
assert history.convergence != -1 and np.isfinite(A_hat).all()
print('coefficient shape:', A_hat.shape)
print('iterations:', history.n_iter, 'relative error:', history.final_error)
print('support sizes:', [len(s) for s in state_hat.supports])
```

**Using your own data.** Start at `sparse_hooi_init` with `X` of shape `(n, p1, p2, p3)`, `y` of shape `(n,)`, and `n, *shape = X.shape`. Choose `ranks` and `sparsity` so that `rank ≤ sparsity ≤ dimension` in each mode. Omit `A_star=A_star` and the relative error report. The model has no intercept. Estimate centering and scaling parameters on the training data only.

### Parameter selection

This block selects the step size `eta` and clipping threshold `tau` by five-fold cross-validation. It initializes each fit on that fold’s training data and refits on all observations using the pair with the lowest mean validation error.

```python
from dataclasses import replace
from algorithms.functions import cv_select

def init_fn(X_train, y_train, seed):
    return sparse_hooi_init(X_train, y_train, ranks, (6, 6, 6),
                            R=0.99, truncation='quant', n_iter=5)


grid = [{'eta': eta, 'tau': tau}
        for eta in (0.05, 0.01) for tau in (5.0, 10.0)]
best, cv_table = cv_select(X, y, 'srgd', cfg, grid, init_fn,
                           k_fold=5, seed=42, n_jobs=1)
if not any(np.isfinite(row['mean_score']) for row in cv_table):
    raise RuntimeError('All CV candidates failed. Check the data scale, rank and step size.')

state_hat, history = train(init_fn(X, y, 42), X, y, 'srgd', replace(cfg, **best))
print('selected parameters:', best)
```

## Simulation Experiments

The repository includes the reference figures as PDFs. Generate the simulation results locally by running each script over the full ID range below. Each setting uses 200 Monte Carlo replications with seeds defined in the scripts.

| Figure | Experiment | Script under `simulation/` | IDs (inclusive) |
| --- | --- | --- | --- |
| 1 | Tail behavior and phase transition | [`exp1/exp1.py`](simulation/exp1/exp1.py) | `--rep-id` 0–199 |
| 2 | Convergence under invariant updates | [`exp2/exp2.py`](simulation/exp2/exp2.py) | `--rep-id` 0–199 |
| 3 | Method comparison | [`exp3/exp3.py`](simulation/exp3/exp3.py) | `--task-id` 0–399 |
| 4 | Rank sensitivity | [`rank/exp_rank.py`](simulation/rank/exp_rank.py) | `--task-id` 0–99 |
| 5 | Runtime | [`runtime/exp_runtime.py`](simulation/runtime/exp_runtime.py) | `--task-id` 0–99 |
| 7 | Fourth-order extension | [`exp3_4d/exp3.py`](simulation/exp3_4d/exp3.py) | `--task-id` 0–199 |
| 8 | Logistic regression trajectories | [`logistic/logi_trajectory.py`](simulation/logistic/logi_trajectory.py) | `--rep-id` 0–199 |
| 9 | Logistic regression errors | [`logistic/logi_finalerrors.py`](simulation/logistic/logi_finalerrors.py) | `--rep-id` 0–199 |

Use `--dry-run` to check a single configuration without fitting a model.

```bash
python -B simulation/exp1/exp1.py --rep-id 0 --dry-run
```

This Bash example runs all 200 replications for Figure 1 sequentially. To run tasks in parallel, adapt the Slurm scripts to your cluster.

```bash
(
  set -e
  for rep in {0..199}; do
    python -B simulation/exp1/exp1.py --rep-id "$rep" --output-dir reproduced/exp1
  done
  python -B simulation/exp1/plot.py --results-dir reproduced/exp1 --output reproduced/figures/exp1.pdf
)
```

## Real Data Analysis

Each dataset’s `result/` directory contains the saved fits and predictions. The processed EEG data are included in the repository.

| Source | Processed inputs | Paper results |
| --- | --- | --- |
| [UCI EEG Database](https://doi.org/10.24432/C5TS3D) | `realdata/EEG/data/eeg_tfr_S1_122.mat` | Figures 6 and 10–12, Tables 2 and 4–5 |
| [HyperLeaf2024](https://www.kaggle.com/competitions/HyperLeaf2024/data) | `realdata/HyperLeaf/data/X.npy` and `realdata/HyperLeaf/data/cohort.csv` | Figure 13, Table 7 |

For HyperLeaf, download the original ZIP from [Kaggle](https://www.kaggle.com/competitions/HyperLeaf2024/data). Pass the ZIP directly to the preprocessing script, adjusting the path as needed.

```bash
python -B realdata/HyperLeaf/preprocess.py --raw-zip HyperLeaf2024.zip
```

The script generates the processed inputs in `realdata/HyperLeaf/data/`.

Regenerate the five figures and four CSV tables from the saved fits with the following commands.

```bash
for dataset in EEG HyperLeaf; do
  python -B "realdata/$dataset/analyze.py" --output-dir "reproduced/tables/$dataset"
  python -B "realdata/$dataset/plot.py" --output-dir reproduced/figures
done
```

### Refit the models or verify EEG preprocessing

The following commands run the full analyses, including cross-validation, and save the new results separately.

```bash
for dataset in EEG HyperLeaf; do
  results="reproduced/$dataset/result"
  python -B "realdata/$dataset/run.py" all --output-dir "$results"
  python -B "realdata/$dataset/analyze.py" --result-dir "$results" --output-dir "reproduced/refit/tables/$dataset"
  python -B "realdata/$dataset/plot.py" --result-dir "$results" --output-dir reproduced/refit/figures
done
```

To verify EEG preprocessing, keep the processed MAT file in place and download the original ZIP from UCI.

```bash
python -B realdata/EEG/preprocess.py --raw-zip realdata/EEG/data/raw_eeg_database.zip
```
