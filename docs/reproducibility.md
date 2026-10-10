# Reproducibility

The source distribution owns its algorithms, metrics, privacy accounting, preprocessing, datasets and configurations. It installs and runs with its own package. External experiment records are supplied through command arguments or the paths in the usage guide.

## Completed checks

| Check | Coverage | Result |
| --- | --- | --- |
| Core regression tests | 132 tests in 17 isolated modules | Passed |
| Saved benchmark trajectories | 42 trajectories covering 55 method/fold scopes | Maximum parameter error 0; probabilities and metrics within `1e-12` |
| Relocated numerical calculation | 60 paired calculations across Pima and Debrecen | Parameters, probabilities, diagnostics and metrics identical |
| Final saved model evaluation | 630 models and 30 outer-fold inputs rebuilt from raw data | Passed at `1e-12` |
| Final saved binary metrics | 1,830 outputs and 27,510 metric values | Maximum absolute error `2.220446049250313e-16` |
| Installed package | Wheel installation with imports of the other project blocked | Source, data, command entry and training example passed |

The saved-model check recomputes probabilities from the supplied weights. All outputs undergo raw-data label and membership checks and binary-metric recalculation. Stable losses are recalculated for the 630 records containing weights. The other records retain their saved stable-loss values; each check records its coverage.

## Training replay

`fedsift replay-models --retrain` reconstructs inputs and executes the registered training calculations. Its default comparison tolerance is `1e-12`. The computation follows the saved configuration, accounting schedule, random stream and data memberships.

Exact historical training replay also uses the original numerical environment. Matching package versions preserves the declared software interfaces; CPU calculations and compiled numerical libraries also affect the result of iterative public-data optimization. Capture the runtime before a fresh study and use that study's runtime for its training replay.

The current local comparison measured all 1,830 training outputs. Pima results matched closely; Debrecen public-data optimization produced differences in some retrained models, including one FedAvg comparison with a changed decision threshold. The source relocation itself produced identical results in the 60 paired calculations. The completed historical-result verification is the saved-model and metric check above. Full historical training equality remains a check in the original numerical environment.

## Source and artifact identities

`resources/contracts/release_sources.json` commits the installed files. `reference_models.json` commits the compact reference bundle and its complete original scientific-review source. Method IDs and seed namespaces remain the saved experiment identities. Python module names describe their current function.

The GitHub repository includes the compact final-model bundle and the recorded benchmark inputs under `artifacts/`. Git LFS stores the offline runtime, selection archives, and large execution receipts. File checksums are verified before reading the records. A source package or wheel accepts these reference inputs through explicit paths. The [artifact guide](artifacts.md) lists their locations and retrieval commands.
