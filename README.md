# FedSift

**Differentially private federated learning for diabetes and diabetic retinopathy classification.**

FedSift trains a shared model across clients and uses public data to select server updates. Local training clips each record's gradient and adds Gaussian noise. The server combines client updates, maintains adaptive optimizer statistics, and compares candidate step sizes on the public control set. The implementation includes privacy accounting, public-data preprocessing and initialization, and experiments on curvature-based update transformations.

The repository provides the algorithms, experiment configurations, two benchmark datasets, saved model results, figure inputs, and regression tests. A Python package and the `fedsift` command connect training, evaluation, and result reproduction.

## Installation

Use Python 3.10 or later. The recorded numerical experiments use Linux; Windows users can run them through WSL 2.

```bash
git clone https://github.com/wohahiha/FedSift.git
cd FedSift
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e .
```

The installation pins NumPy, SciPy, scikit-learn, PyTorch, Opacus, and pandas in [pyproject.toml](pyproject.toml). The CPU command follows the [PyTorch 2.5.1 installation guide](https://pytorch.org/get-started/previous-versions/#v251). On Windows, activate the environment with `.venv\Scripts\Activate.ps1`.

## Quick start

```bash
fedsift check-data
fedsift verify-source
fedsift demo --rounds 3 --seed 17 --output results/demo.json
```

`check-data` verifies dataset checksums, record counts, labels, and feature order. `verify-source` checks the installed source and resources against their SHA-256 manifest. The demo trains a small synthetic classification problem and saves its model and evaluation results. `python -m fedsift` offers the same interface.

## Method

1. Fit preprocessing parameters using the public data assigned to the experiment, and initialize the shared model under the selected public-data configuration.
2. Train each client model with record-level gradient clipping, Gaussian noise, and the specified privacy schedule.
3. Aggregate client updates and calculate the adaptive server direction. The configured curvature transformation uses public data to adjust that direction.
4. Evaluate candidate server steps on the public control set and apply the selected update. Save the model, accounting result, and evaluation records for the corresponding experiment.

The implementation separates data roles for parameter selection, public control, threshold selection, and outer evaluation. Comparisons include FedAvg, DP-FedAvg, DP-FedAdam, DP-FedYogi, and the registered FedSift mechanisms. Method configurations and random streams identify each saved comparison.

## Datasets

| Dataset | Classification task | Records | Predictors | Packaged input |
| --- | --- | ---: | ---: | --- |
| Pima Indians Diabetes | Diabetes | 768 | 8 | [pima.csv](src/fedsift/resources/datasets/pima.csv) |
| Diabetic Retinopathy Debrecen | Retinopathy signs from extracted image features | 1,151 | 19 | [debrecen.arff](src/fedsift/resources/datasets/debrecen.arff) |

The [dataset guide](docs/datasets.md) describes the sources, target encoding, file identities, and attribution. Dataset files and their registry are included in the installed package.

## Experiments and saved results

| Experiment package | Research question |
| --- | --- |
| `fedsift.experiments.mechanism_study` | How do parameter scales, second-moment correction, clipping, and regularization affect training? |
| `fedsift.experiments.mechanism_validation` | How do the selected mechanisms affect subgroups, stability, and computation cost? |
| `fedsift.experiments.public_information_study` | How do public initialization, step search, curvature transformations, and their combinations affect prediction? |
| `fedsift.experiments.model_validation` | How do the final models perform in prediction, membership inference, attribute reconstruction, and client attack evaluations? |

The final model records use three repetitions of five-fold outer evaluation. Private-model comparisons use ten noise streams per fold. Saved records contain data memberships, preprocessing parameters, selected configurations, accounting inputs, and prediction outputs. The [experiment guide](docs/experiments.md) describes the modules, and the [artifact guide](docs/artifacts.md) locates the result bundles and recorded runtime.

## Reproduce the final model results

```bash
fedsift replay-models \
  --records artifacts/reference/final_models.json.gz \
  --protocol artifacts/reference/protocol.json \
  --output results/final_models
```

This command rebuilds 30 outer-fold inputs from the packaged raw datasets, evaluates 630 saved model states, and recalculates binary metrics for 1,830 saved outputs. It checks the input checksums and compares calculated values with the references at an absolute tolerance of `1e-12`. Each report identifies the recalculated fields.

Add `--retrain` to execute the registered training calculations and compare their outputs. Training replay uses the recorded numerical environment and thread settings. The [usage guide](docs/usage.md) explains the commands; the [reproducibility guide](docs/reproducibility.md) records the completed numerical checks and the measured training comparison.

## Figures

```bash
python -m pip install -e ".[figures]"
fedsift figures --output results/figures
```

The plotting code uses saved result values and produces PNG, SVG, and PDF files. The eight figures cover algorithm workflows, mechanism comparisons, privacy attacks, and client attacks. Chinese labels use Microsoft YaHei and DejaVu Sans; the [usage guide](docs/usage.md#figures) describes the drawing environment. A generation record stores plotting dependency versions and output checksums.

## Validation

```bash
python scripts/run_tests.py --jobs 2 --profile core
python scripts/run_tests.py --jobs 2 --profile all
python scripts/verify_artifacts.py
```

The core profile covers numerical updates, clipping and noise, control decisions, datasets, preprocessing, metrics, and mechanism kernels. Each test module runs in a separate process with one numerical thread. The full profile also covers experiment planning, accounting, and complete training contracts. Artifact verification checks the included files against [artifacts/manifest.json](artifacts/manifest.json).

## Repository structure

```text
src/fedsift/          algorithms, experiment modules, commands, figures, resources
tests/               algorithm and experiment regression tests
scripts/             test runner and artifact verification
docs/                usage, datasets, experiments, reproduction, contribution
artifacts/reference/ saved model results and benchmark comparison records
artifacts/records/   recorded experiment identities and runtime contracts
artifacts/runtime/   offline numerical runtime and dependency records
.github/workflows/   automated regression tests
pyproject.toml       package metadata, dependencies, command entry point
```

Training, metrics, privacy accounting, and preprocessing are implemented within `fedsift`. Configurations, datasets, and plotting values are packaged in `src/fedsift/resources/`. Generated reports and figures are written to `results/` or the chosen output path.

## License

The source code uses the [MIT License](LICENSE). Dataset sources and their licenses are listed in the [dataset guide](docs/datasets.md). See [Contributing](docs/contributing.md) for naming conventions, project organization, and validation before submitting changes.
