# Method map

This page links each step of the paper's FedSift (Section 4) and of its evaluation (Section 5) to the code. Paths are
relative to `src/`; equation and algorithm numbers are those of the paper.

## One training run (Algorithm 1)

| Paper step | Module | Main functions and classes |
|---|---|---|
| Federated round loop, Algorithm 1 | `fedsift/kernel.py` | `run_rounds`, `MLPClientsSource`, `LRClientsSource` |
| Logistic-regression client update, Eqs. 1, 2, 4 and 8, Algorithm 2 | `fedsift/clients_lr.py` | `LRClient`, `aggregate_round`, `aggregation_weights`, `weight_decay` |
| Network client update, Eq. 5 | `fedsift/clients_mlp.py`, `uniformsift/clients.py`, `uniformsift/models.py` | `MLPClient`, `training_round`, `FederatedClient` |
| Output-weight gradient scaling (Section 4.2, Survey) | `fedsift/clients_mlp.py` | `isotropic_geometry`, `normalized_gradient_sum`, `restore_gradient`, `FullDimensionNoise` |
| Secure aggregation in fixed-point arithmetic (footnote to Section 4.2) | `uniformsift/secure_aggregation.py`, `uniformsift/privacy.py` | `privatize_sum`, `SecureSumServer`, `fixed_point_sensitivity` |
| Keyed Gaussian noise streams | `fedsift/noise.py` (networks), `fedsift/clients_lr.py` (logistic regression) | `KeyedGaussianNoise`, `noise_key`, `LRNoise` |
| Noise schedule, constant or two-stage (Section 4.2) | `fedsift/schedule.py` | `zcdp_constant_sigmas`, `zcdp_two_phase_sigmas`, `scaled_sigmas` |
| zCDP accounting and the in-budget search, Eqs. 6 and 7 | `fedsift/accounting/zcdp.py` | `search_cap`, `search_sigma`, `formal_sigmas`, `budget_for_config`, `epsilon_of_rho` |
| PRV accounting for logistic regression | `fedsift/accounting/prv_tables.py` | `load_table`, `lookup`, `sigmas_for_config` |
| Public initialization, Eq. 3 | `fedsift/public_reference.py` | `public_init_lr`, `public_init_mlp`, `initial_parameters` |
| Combined increment and FedAdam moments, Eqs. 8-10 | `fedsift/server.py` | `direction`, `ServerState`, `ServerSettings` |
| Short-memory direction, Eq. 11 | `fedsift/server.py` | `direction` (the `short_memory` setting) |
| Public curvature, Eq. 12 (Hessian; Gauss-Newton matrix for the network) | `fedsift/public_reference.py` | `lr_curvature`, `mlp_gauss_newton`, `metric_from_matrix`, `CurvatureHook` |
| Curvature transformation and refresh, Eq. 13 | `fedsift/server.py` | `transform`, `curve`, `refresh_due` |
| Candidate models w + αd, α in {0, 0.25, 0.5, 0.75, 1} | `fedsift/server.py` | `candidate` |
| Loss-difference screening, Eqs. 17-19, Algorithm 4 | `fedsift/screen.py` | `ScreenHook`, `control_losses`, `screen_hook_from_config` |
| Running average and output selection, Eq. 22 | `fedsift/server.py`, `fedsift/fits.py` | `ema_update`, `delivered`, `output_selection` |

The configuration of every arm, with its sections `record_clipping`, `output_weight_scaling`, `noise_schedule`,
`accounting`, `public_initialization`, `server_moments`, `short_memory_direction`, `curvature_transformation`,
`loss_difference_screening`, `output_selection` and `threshold_selection`, is built and validated in
`fedsift/config.py`. The rule that picks eigenvectors up to 512 parameters and the diagonal above it is
`config.curvature_mode`.

## Hyperparameters and threshold (Section 4.5, Algorithm 5)

| Paper step | Module | Main functions and classes |
|---|---|---|
| Candidate settings: 48 per arm on Pima and Debrecen, 4 on Clinical and Survey | `fedsift/search.py`, `resources/schedules/rosters_pima_debrecen.json` | `candidate_configs`, `roster`, `native_roster` |
| Inner cross-validation on pooled out-of-fold log loss, ties by AP, AUROC, Brier score and candidate index | `fedsift/search.py`, `fedsift/runner.py` | `pooled_oof_metrics`, `select_candidate`, `run_inner_cv_search`, `execute_inner_search` |
| Server-learning-rate calibration on the control set (Clinical, Survey) | `fedsift/public_reference.py`, `fedsift/fits.py` | `CalibrationSource`, `calibration_config`, `calibration` |
| In-budget search on V_ref (Clinical, Survey) | `fedsift/fits.py` | `search_scores` |
| Final fit of one task | `fedsift/fits.py` | `fit`, `fit_on`, `formal_metrics` |
| Classification threshold at recall 0.85 | `fedsift/threshold.py` | `select_threshold`, `operating_point` |

## Data, public records and partitions (Section 5.1)

| Paper step | Module | Main functions and classes |
|---|---|---|
| Dataset readers with SHA-256 checks | `fedsift/data/pima.py`, `debrecen.py`, `clinical.py`, `survey.py` | `load` in each module |
| Bounded encoding of the Clinical and Survey predictors | `uniformsift/raw_inputs.py` | `encode_raw_inputs` |
| Record groups of identical feature values | `fedsift/data/common.py` | `feature_group_id` |
| Public records: 20% of the record groups per class, split into V_ctrl and V_sel; the four consent scenarios | `fedsift/data/consent.py`, `fedsift/public_reference.py` | `draw`, `table_csv`, `consent_table_from_draw`, `consent_intake` |
| Outer and inner folds that keep record groups whole; client partitions (label skew on Pima and Debrecen) | `fedsift/data/partitions.py` | `stratified_group_folds`, `generate_client_partition`, `evaluation_partitions` |
| Preprocessing fitted on V_ctrl | `fedsift/public_reference.py` | `fit_lr_preprocessing`, `fit_mlp_preprocessing`, `prepare_reference` |
| Client, control and selection arrays of one split | `fedsift/data/assemble.py` | `assemble` |

## Comparison methods

| Method | Module |
|---|---|
| DP-FedAvg, DP-FedAdam, DP-FedYogi (server rules in `server.direction`) and FedAvg | `fedsift/server.py`, `fedsift/kernel.py` |
| Uniform Sift with its screen on V_ctrl | `fedsift/comparators.py`, `uniformsift/selection.py` |
| Full-step control, minimum-public-loss selection, full step with curvature | `fedsift/config.py`, `fedsift/server.py` |

## Evaluation (Sections 5.2 and 5.3)

| Paper step | Module |
|---|---|
| Datasets, arms, budgets, block counts, campaign kinds and run tags | `fedsift/protocol.py`, `resources/design.json` |
| Seeds of every block, fold and bootstrap from one seed root | `fedsift/seeds.py`, `fedsift/runner.py` (`task_seeds`), `fedsift/constants.py` |
| Campaign plans, the learning-rate rounds and the task runner | `fedsift/experiment_plan.py`, `fedsift/execution.py`, `fedsift/runner.py` |
| Paired t-tests, Holm correction, record-group bootstrap, simultaneous intervals, divergence and failure scoring | `fedsift/statistics.py` |
| Membership inference, attribute reconstruction, label flipping and sign attacks | `fedsift/attacks.py`, `fedsift/attack_evaluation.py` |
| 2025 BRFSS external check: SAS transport reader, recoding, scoring | `fedsift/data/xport.py`, `fedsift/data/brfss2025.py` |
| Evaluation metrics of a delivered model | `fedsift/evaluation.py`, `fedsift/statistics.py` |
