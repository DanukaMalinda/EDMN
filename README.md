# EDMN

EDMN: Enhanced Distribution Matching with Quantification-Aware Neural Networks for Quantification.

Quantification is the task of estimating the class distribution in an independent, unlabeled dataset. EDMN trains a
quantification-aware neural network with a composite loss that keeps the output entropy high while preserving class
identity, and then applies enhanced distribution matching over the inter-class conditional probability distributions
of its outputs.

This repository provides an implementation of EDMN that you can run on the benchmark datasets or adapt to your own data.

## What you can do with this repository
- **Estimate class prevalence** with EDMN on 58 benchmark datasets (22 multiclass, 36 binary), each with its own tuned
  temperature, label smoothing and histogram settings.
- **Compare EDMN with other quantifiers like for like**: the baselines use the same network architecture, training procedure and context as EDMN, on exactly the same training and test data: CC, ACC, PACC, HDy, DyS and EMQ on
  the network's posteriors, the SCMQ ensemble (median of EMQ, GAC, GPAC and FM), and ED, ReadMe, PWK and QT on the input features.
- **Try three search strategies** for the distribution matching on the same trained network: gradient descent on the
  joint-histogram objective (scales with the number of classes), the same objective solved with SLSQP, and the original
  neighbourhood search.
- **Tune temperature, label smoothing and histogram bins** for a dataset of your own, using only its training data.
- **Build result tables** (MAE or NKLD per dataset and method) with one command.

## Setup
```bash
pip install -r requirements.txt
cd src/                    # every command below runs from src/
```

## Quick start
```bash
python -m methods.edmn --dataset yeast                       # EDMN with the dataset's own settings
python -m methods.posterior_baselines --dataset yeast        # CC, ACC, PACC, HDy, DyS, EMQ
python -m methods.ensembles --dataset yeast                 # SCMQ: median of EMQ, GAC, GPAC, FM
python -m methods.feature_baselines --dataset yeast          # ED, ReadMe, PWK, QT
python evaluate.py                                           # mean MAE per dataset and method
```
Results are written to `results/<method>/rep<r>/<dataset>.csv` (MAE, NKLD and the estimate for every configuration).
A run that is interrupted resumes where it stopped. Nothing else is saved: no splits, posteriors or weights.

## Experimental protocol
`sampling.py` draws every configuration (train/test ratio x training prevalence x test prevalence) in memory with seed
`11 + rep`. Each training part is split 80/20 into fit and context sets. Every method uses the same draws, so results
are directly comparable. The training prevalence differs from the test prevalence, which is the setting in which
quantification matters.

By default (`--context crossfit`) the histograms that EDMN matches against are built from the out-of-fold posteriors of
**all** training samples, using 5 fold models whose test posteriors are pooled. `--context ctx` uses the single held-out
20% instead (5x faster). Features are standardised with training statistics only.

## EDMN
```bash
python -m methods.edmn --dataset yeast --rep 0
python -m methods.edmn --dataset yeast --search slsqp gradient neighborhood     # compare estimators
python -m methods.edmn --all mc                                                 # all multiclass datasets
python -m methods.edmn --dataset yeast --T 2 --eps 0.025 --bins 12 --dm HD      # override any setting
```

| Flag | Meaning |
|---|---|
| `--search` | `gradient` (default): joint-histogram EDM minimised by Adam on a softmax-parametrised mixture (scales with the number of classes); `slsqp`: the same objective solved with SLSQP; `neighborhood`: discrete neighbourhood search on the T_ij histograms (any `--dm`). Several can be given. |
| `--network` | `ldm`: cross-entropy + L_DM; `noldm`: cross-entropy only |
| `--T`, `--eps` | softmax temperature and label smoothing |
| `--hist_bins` | neighbourhood search: bins of the T_ij histograms (default 20) |
| `--steps`, `--lr` | gradient search: Adam steps (300) and learning rate (0.1) |
| `--bins`, `--dm`, `--cond` | slsqp / gradient: bins of the joint histogram, distance, class-conditional joint histogram |
| `--context` | `crossfit` (default) or `ctx` |
| `--selection` | checkpoint selection on held-out data: `edm` (EDM MAE) or `ce` (cross-entropy) |
| `--tuned file.json` | T / eps / bins from `tune.py` |
| `--only_cfgs`, `--max_configs` | run a subset of the configurations |

`configs/datasets.json` holds the settings of each benchmark dataset (temperature, label smoothing, bins, distance,
network). The methods read the entry of the dataset they run on. A flag on the command line always takes precedence, and a
dataset without an entry uses a generic setting.

## Your own dataset
Add a loader under `data/<name>/` that returns `X, y` (see any folder in `data/`) and register it in `src/data_loader.py`,
then tune and run:
```bash
python tune.py --dataset <name>                                           # writes results/tuned/tuned_<name>.json
python -m methods.edmn --dataset <name> --tuned ../results/tuned/tuned_<name>.json
```
`tune.py` scans temperature (`--temps`), label smoothing (`--epsilons`) and bins (`--bins_list`) on a fit/validation
split of several training configurations and keeps the setting with the lowest validation EDM MAE. Test data is never used.

## Baselines and tables
```bash
python -m methods.posterior_baselines --dataset yeast --methods pacc emq
python -m methods.ensembles --dataset yeast --network ldm --merge mean
python -m methods.feature_baselines --dataset yeast --methods qt pwk readme ed
python evaluate.py --metric nkld --methods edmn features --out results/nkld.csv
```
`evaluate.py` averages over all configurations and repetitions, adds the mean over datasets and counts the datasets on
which each method is best.

## Layout
```
src/
  sampling.py              draws the configurations (in memory)
  methods/                 edmn.py, posterior_baselines.py, ensembles.py, feature_baselines.py, common.py
  tune.py                  temperature / label smoothing / bins selection
  evaluate.py              result tables
  edm.py, distance_metrics.py, enn.py, edmn_tuned.py, multiclass_models.py,
  bench_estimators.py, quapy_baselines.py, ensemble_quantifiers.py, feature_quantifiers.py, data_loader.py
configs/datasets.json      per-dataset settings
data/<dataset>/            dataset loaders
QuaPy/                     QuaPy copy used by the posterior baselines
results/                   output
```
