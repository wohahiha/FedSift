# FedSift

FedSift is a federated learning method for diabetes risk screening with record-level differential privacy. Five
clients train a shared model on their private records under record-wise gradient clipping and Gaussian noise. The
server uses the public records (20% of the record groups, drawn once per dataset and split in half into the control
set V_ctrl and the selection set V_sel), whose owners consented to their use, to train the initial model, to
transform the update direction with public curvature, to screen the length of each server step by its loss on these
records, and to choose the delivered model. This repository holds the code of the paper *FedSift: Privacy-Preserving
Federated Learning for Diabetes Risk Screening*: the method, the four datasets, the comparison methods, the attack
evaluation and the statistical analysis, together with every input file the evaluation reads.

## Method

Each training run has 50 rounds. In every round each client makes one full-batch update and the server combines the
updates by sample count.

- **Record clipping and output-weight gradient scaling** (paper Section 4.2, Eqs. 1-2). Each record gradient is
  clipped to norm C, and Gaussian noise with standard deviation σC is added to the clipped sum. On the network tasks,
  the clients' sums are combined by secure aggregation in fixed-point arithmetic. Two of the four Survey search
  settings use output-weight gradient scaling: each record gradient is divided blockwise by scales computed from the
  current output weights, so that its norm is at most one, and the server multiplies each block of the noisy sum by its
  scale.
- **Noise schedule and privacy accounting** (Section 4.2, Eqs. 6 and 7). The noise multiplier is calibrated to the
  whole run at ε ∈ {4, 8, 12} with δ = 10⁻⁵: with PRV accounting for logistic regression on Pima and Debrecen, and with
  zCDP accounting for the networks on Clinical and Survey. On Clinical and Survey the hyperparameter search is charged
  to the budget: it receives half of the zCDP parameter allowed for ε = 4, and the training run receives the rest.
- **Public initialization** (Eq. 3). The server fits the initial model on the public records with an L2 penalty on
  every weight except the output intercept.
- **FedAdam moments with the short-memory direction** (Eqs. 8-11). The server keeps FedAdam's first and second
  moments and a short-memory average of the increments (decay 0.5). The update takes its direction from the
  short-memory average and its length from the FedAdam step.
- **Curvature transformation** (Eqs. 12-13). The Hessian of the logistic loss on the public records (the Gauss-Newton
  matrix for the network) gives a matrix M with condition number at most 10, rebuilt every five rounds, that changes
  the update direction and keeps its length. Clinical, with 4,417 parameters, uses the diagonal of the matrix; Survey, Pima
  and Debrecen use its eigendecomposition.
- **Loss-difference screening** (Section 4.4, Eqs. 17-19). Every second round, the server compares the step lengths
  α ∈ {0, 0.25, 0.5, 0.75, 1} by their record-wise losses on the control set. It accepts the lengths whose mean
  improvement over the full step is positive and larger than 0.5 standard errors, takes the accepted length with the
  lowest mean loss, and keeps the full step when none is accepted.
- **Output selection** (Eq. 22). After the last round, the server delivers the final model or its running average
  (decay 0.9), whichever has the lower log loss on the control set.
- **Threshold selection** (Section 4.5). Among the predicted probabilities on the selection set that reach a recall
  of 0.85, the classification threshold is the one with the highest specificity; when none reaches it, the one with
  the highest recall.

[docs/method.md](docs/method.md) maps every step to the module and function that implements it.

## Datasets

| Task | Source | Records | Predictors | Model |
|---|---|---:|---:|---|
| Pima | OpenML dataset 37 (Pima Indians Diabetes Database) | 768 | 8 | logistic regression, 9 parameters |
| Debrecen | UCI dataset 329 (Diabetic Retinopathy Debrecen) | 1,151 | 19 | logistic regression, 20 parameters |
| Clinical | UCI dataset 296 (Diabetes 130-US Hospitals, 1999-2008): 30-day readmission, one encounter per patient | 69,980 | 274 | network with one hidden layer of 16 tanh units, 4,417 parameters |
| Survey | UCI dataset 891 (CDC Diabetes Health Indicators, BRFSS 2015) | 253,680 | 21 | network with one hidden layer of 16 tanh units, 369 parameters |
| External check | 2025 BRFSS (CDC), scored with the Survey models | 201,093 | 21 | the Survey models, applied as trained |

The package ships the six input files of the four tasks byte for byte, and every reader checks the SHA-256 of its
file before it parses it. The 2025 BRFSS file comes from the CDC's
[2025 BRFSS page](https://www.cdc.gov/brfss/annual_data/annual_2025.html) (`LLCP2025XPT.zip`).
[docs/data.md](docs/data.md) lists every file, its hash and how the public records are drawn;
[NOTICE.md](NOTICE.md) gives each dataset's source and licence.

## Compared methods

The evaluation runs these arms. Each comparison method keeps its published definition and its own parameter search;
Uniform Sift screens its server step on V_ctrl without noise on all four tasks, as in paper Section 5.1.

| Arm | Paper label |
|---|---|
| `fedsift` | FedSift |
| `dp-fedavg`, `dp-fedadam`, `dp-fedyogi` | DP-FedAvg, DP-FedAdam, DP-FedYogi |
| `uniform-sift` | Uniform Sift |
| `fedavg` | FedAvg (non-private reference) |
| `fedsift-no-public-init` | Without public initialization |
| `fedsift-no-short-memory` | Without the short-memory direction |
| `fedsift-no-curvature` | Without curvature transformation |
| `fedsift-no-screening` | Without screening |
| `fedsift-no-output-selection` | Without output selection |
| `fedsift-no-gradient-scaling` | Without output-weight gradient scaling (Survey) |
| `fedsift-no-init-no-curvature` | Without initialization and curvature (Pima, Debrecen) |
| `full-step-control` | Full-step control |
| `min-public-loss-control` | Minimum-public-loss selection |
| `full-step-curvature` | Full-step control with curvature transformation (Pima, Debrecen) |

## Installation

```
git clone https://github.com/wohahiha/FedSift.git
cd FedSift
python -m pip install -e ".[test]"
```

The package needs Python 3.13 or newer and installs numpy 2.2.6, scipy 1.15.2 and cryptography 46.0.3. The published
results were computed with Python 3.13, numpy 2.2.6, scipy 1.15.2 and one BLAS thread per process; the `fedsift`
command sets the thread variables (`OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS`) to 1 for every command it runs.

## Quick start

```
fedsift check-data              # every packaged file against its recorded SHA-256
fedsift tags --dataset pima     # the run tags of the Pima evaluation campaigns
python -m pytest                # the test suite on packaged and synthetic data
```

## Reproducing the paper

The evaluation is a set of campaigns, one per dataset, experiment and budget, each named by a run tag. Every campaign
goes through the same three commands, and two analysis commands turn the finished campaigns into the paper's tables:

```
fedsift plan    --root runs --run-tag TAG
fedsift run     --root runs --run-tag TAG --fit fedsift.fits:fit --calibration fedsift.fits:calibration --workers 8
fedsift collect --root runs --run-tag TAG
fedsift extract --campaign runs/TAG ... --out-rows rows.csv --dataset-dir datasets
fedsift analyze --rows rows.csv --dataset-dir datasets --out analysis
```

On Clinical and Survey, the server learning rate of each method is first calibrated on its grid at each budget
(`fedsift rate-grid`, `fedsift calibrations`, `fedsift rate-report`). The attack results come from
`fedsift attack-reads` and `fedsift analyze-attacks`, and the 2025 BRFSS results from `fedsift brfss2025 score` and
`fedsift brfss2025 analyze`. [docs/reproduction.md](docs/reproduction.md) gives the full sequence with inputs, outputs
and measured run times.

## Tests

```
python -m pytest                       # the default suite
python -m pytest -m slow               # the longer tests
FEDSIFT_REAL_DATA_TESTS=1 python -m pytest -m real_data    # tests that read the packaged records
```

The tests run from the packaged files and from synthetic records with recorded expected values, including a
known-answer test of the random streams. The recorded values are SHA-256 digests of arrays computed on Windows x86-64,
the platform of the published results, and the test workflow runs there; numpy's `log`, `sin` and `cos` can round the
last bit differently on other operating systems, which changes these digests. The 2025 BRFSS tests run on a synthetic
SAS transport file built from the 2025 codebook.

## Repository layout

```
src/fedsift/              the method, the evaluation protocol and the analysis
  accounting/             zCDP budgets and PRV noise tables
  data/                   dataset readers, record groups, consent draw, client partitions, SAS transport reader
  resources/              the six dataset files, the Pima/Debrecen schedules and the evaluation design
  cli.py                  the fedsift command
src/uniformsift/          the Uniform Sift modules FedSift builds on (network model, clients, secure aggregation)
scripts/                  planning, running, extraction and analysis scripts behind the fedsift command
tests/                    the test suite
docs/                     method map, reproduction guide, data description
```

## Citation

Please cite this repository when you use the code; [CITATION.cff](CITATION.cff) holds the entry.

> WOHAHIHA. FedSift: privacy-preserving federated learning for diabetes risk screening, version 2026.12.
> https://github.com/wohahiha/FedSift

## License

The code is released under the MIT License ([LICENSE](LICENSE)). The datasets keep their own licences, listed in
[NOTICE.md](NOTICE.md).
