"""FedSift: privacy-preserving federated learning for diabetes risk screening on Clinical, Survey, Pima and Debrecen.

Modules:
  constants    the evaluation's seed root and the SHA-256 digests of its checked inputs
  package_files the packaged resource files and the data-folder resolution (--data-dir, FEDSIFT_DATA_DIR)
  config       configuration schema, module switches, arm builders and validator
  runner       task runner: seeds, one exclusive status file per task, failure records, no retry
  clients_mlp  MLP clients: clipped update, structural bound, released delta, query caps
  clients_lr   LR clients: keyed noise, client update, query caps
  server       server step: moments, short-memory direction, curvature transformation, cap, guard, output selection
  kernel       the federated round loop and its delta sources
  noise        keyed Gaussian noise streams for the MLP clients
  schedule     noise schedules
  public_reference consented public reference layer: consent intake, public initialization, curvature, calibration
  screen       loss-difference screening of the guarded candidates with receipts
  threshold    decision threshold on the selection set
  data         dataset adapters, consent sampler, partitions, SAS XPORT, BRFSS 2025 tools (subpackage)
  accounting   zCDP budgets and PRV noise-schedule tables (subpackage)
  comparators  comparator arms on the same kernel
  search       candidate lists, rosters, search views, selection order
  attacks      membership inference, reconstruction and malicious-client harness
  evaluation   LR prediction and evaluation metrics of a delivered model
  execution    planning and running evaluation tasks: manifests, materialization, scheduler, completion report
  fits         fit and calibration entries of the evaluation tasks
  protocol     the evaluation protocol: items, arms, budgets, rate families, draws, calibration limits
  seeds        seed root, seed rows, bootstrap and attack seeds, design-file check
  attack_evaluation attacked fits, membership and reconstruction reads and their analysis
  experiment_plan campaign definitions, the learning-rate calibration rounds, attack and reuse nodes
  statistics   analysis statistics: Holm, block t, failure scoring, bootstrap
  cli          the fedsift command-line entry point

Importing the package imports no submodule; each is imported by name, as the tests and scripts do.
"""

__all__ = ["constants", "package_files", "config", "runner", "clients_mlp", "clients_lr", "server", "kernel", "noise", "schedule",
           "public_reference", "screen", "threshold", "data", "accounting", "comparators", "search", "attacks",
           "evaluation", "execution", "fits", "protocol", "seeds", "attack_evaluation", "experiment_plan", "statistics",
           "cli"]
