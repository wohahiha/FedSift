# Experiment modules

| Package under `fedsift.experiments` | Purpose |
| --- | --- |
| `mechanism_study` | Parameter scaling, second-moment correction, clipping and regularization |
| `mechanism_validation` | Parameter, subgroup, stability and computation-cost validation |
| `public_information_study` | Public initialization, step search and curvature transformations |
| `model_validation` | Prediction, membership inference, reconstruction and client attacks |

Numerical kernels take explicit data and configurations. Workflow modules also require their saved split, selection and accounting records. Source fingerprints resolve against the installed package. Methods, random-stream namespaces and serialization identities are recorded separately from Python names, preserving the relation between saved predictions and their scientific settings.

Public-information workflows use local execution by default. A deployment may select a remote adapter through `FEDSIFT_REMOTE_ADAPTER=module:Class`. Server addresses, SSH identities and Windows services belong to that deployment.

Shared binary metrics are in `fedsift.benchmark_metrics`; reference training and privacy schedule calibration are in `fedsift.reference_training`.
