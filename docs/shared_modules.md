# Shared numerical modules

FedSift contains its own training, privacy accounting, public control, preprocessing and evaluation modules. `benchmark_metrics.py`, `record_io.py` and `reference_training.py` support the common evaluation definitions and reference trajectory checks used by the four FedSift study packages.

UniformSift has a separate self-contained distribution. Its numerical modules are maintained inside that distribution, with source checksums and regression tests. Each project can be installed and executed using only its own source and external experiment input artifacts. Shared-rule updates are reviewed and tested in each project.

FedSift's uniform-schedule ablation remains part of its comparison design. The UniformSift paper's parameter-search and experiment workflow are maintained in the UniformSift project.
