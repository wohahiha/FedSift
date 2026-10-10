# Usage

`fedsift --help` lists the commands. `check-data` validates Pima and Debrecen; `demo` executes a short synthetic training example; `verify-source` checks installed bytes; `figures` produces the eight figures. `python -m fedsift` is an equivalent entry point.

## Result paths

Generated results default to `results/` in a source checkout. A wheel installation uses the current working directory. Paths are selected explicitly with these variables:

| Variable | Purpose |
| --- | --- |
| `FEDSIFT_RESULTS_ROOT` | Parent directory for generated results |
| `FEDSIFT_OUTPUT_ROOT` | Current run inside that parent |
| `FEDSIFT_REFERENCE_ROOT` | Saved reference records for comparison |
| `FEDSIFT_RECORDS_ROOT` | Runtime contracts and execution authorization records |
| `FEDSIFT_STUDY_RECORD` | Saved study identity JSON |
| `FEDSIFT_WORKSPACE` | Workspace for workflows using external data |
| `FEDSIFT_<STUDY>_ROOT` | One study's output, e.g. `FEDSIFT_MECHANISM_STUDY_ROOT` |

## Saved-result reproduction

Supply saved model states, preprocessing parameters, selection records and predictions through `FEDSIFT_REFERENCE_ROOT`. Supply the recorded runtime and execution authorization through `FEDSIFT_RECORDS_ROOT`. `fedsift reproduce --help` lists the reproduction commands. They check source bytes and the runtime before evaluating saved models or reconstructing an experiment.

For a new Linux study, `fedsift capture-runtime --output results/records/environment/runtime_contract.json` records the process, packages and thread settings. Capture it before execution. Replaying an existing study uses that study's saved contract.

Set `OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1` and `NUMEXPR_NUM_THREADS=1` for numerical runs. The test runner applies these settings to child processes. Resource measurements also check the Linux process configuration.

## Figures

Install the `figures` dependency group and run `fedsift figures --output results/figures`. The figures use Chinese labels with Microsoft YaHei and DejaVu Sans; provide these fonts in the drawing environment. The input CSVs are installed with the package. `generation.json` records the actual plotting dependencies and output checksums.

## Final-model reconstruction

```bash
fedsift replay-models --records artifacts/reference/final_models.json.gz --protocol artifacts/reference/protocol.json --output results/final_models
```

The checksum-verified reference bundle contains 30 outer-fold memberships, preprocessing parameters, configurations, accounting records and saved model outputs. The default command reconstructs features and labels from the packaged Pima and Debrecen files, evaluates 630 saved models and recomputes the binary metrics of 1,830 outputs with absolute tolerance `1e-12`. It also recomputes stable log loss for the 630 records containing model weights. The other records retain their saved stable-loss values. Individual checks list the recomputed and retained fields.

Add `--retrain` to retrain 630 clean verification models and 1,200 predictive models. Exact comparison uses the recorded numerical environment, including package builds, CPU calculations and thread settings. Each run writes to its selected output directory. The [reproducibility guide](reproducibility.md) describes the completed checks and the current training comparison.

The repository includes the final-model bundle at the path above. Both input file checksums and the recorded scientific source identity are registered in the installed package. An installed wheel accepts the same files through explicit paths. The [artifact guide](artifacts.md) describes the benchmark comparison records and offline runtime.
