"""The evaluation protocol: every choice the evaluation code needs, as data plus small pure functions.

The planner (experiment_plan), the attack evaluation and the analysis read from this module the comparisons that run,
their arms, privacy budgets and block counts, the noise draws per fit, the Holm families of Section 5.2, the limits of
the server-learning-rate grids, the consent-scenario arms, the attacked arms of Section 5.3 and the block-count
reduction rule. The module imports nothing from the package, reads no file and computes nothing from the seed root;
tests/test_protocol.py checks its names against config.py and its counts against hand counts.

The privacy budgets epsilon 4, 8 and 12 have equal standing (Section 5.2): every private comparison runs at all three
budgets with the same number of blocks, and the analysis is one run over all budgets, presented in the order epsilon 4,
8, 12.
"""

from __future__ import annotations

PROTOCOL_SCHEMA = "fedsift-protocol"

# ---------------------------------------------------------------------------
# Datasets, budgets, folds, repetitions
# ---------------------------------------------------------------------------

DATASETS = ("clinical", "survey", "pima", "debrecen")
MLP_DATASETS = ("clinical", "survey")     # config.DATASETS[...]["model"] == "mlp"
LR_DATASETS = ("pima", "debrecen")        # config.DATASETS[...]["model"] == "lr"
BRFSS2025 = "brfss2025"                   # the 2025 survey, scored with the Survey models without refitting

# epsilon 4, 8 and 12 are equal-standing budgets of every private comparison; the tuple is also the presentation order
BUDGETS = (4.0, 8.0, 12.0)
PRESENTATION_ORDER = BUDGETS              # results are presented in the order epsilon 4, 8, 12
DELTA = 1e-5                              # delta of the PRV accounting on Pima/Debrecen (Section 5.2)

OUTER_FOLDS = (0, 1, 2, 3, 4)             # outer five-fold cross-validation on every dataset
# Pima/Debrecen repeat the outer partitioning three times at every budget; a block's loss is the mean over the
# three repetitions
LR_REPS = (0, 1, 2)
INNER_FOLDS = (0, 1, 2)                   # Pima/Debrecen three-fold inner validation per outer development part

CANDIDATES_PER_ARM = {"clinical": 4, "survey": 4, "pima": 48, "debrecen": 48}   # candidate settings per search

# ---------------------------------------------------------------------------
# Arms (Section 5.1)
# ---------------------------------------------------------------------------

CLAIMANT = "fedsift"                      # FedSift
# the four comparison methods at their published definitions
NATIVE_ARMS = ("dp-fedavg", "dp-fedadam", "dp-fedyogi", "uniform-sift")
NATIVE_DP_ARMS = ("dp-fedavg", "dp-fedadam", "dp-fedyogi")   # the methods FedSift is tested to be superior to
NATIVE_UNIFORMSIFT = "uniform-sift"
NATIVE_DP_FEDAVG = "dp-fedavg"
NATIVE_DP_FEDADAM = "dp-fedadam"
NATIVE_DP_FEDYOGI = "dp-fedyogi"
# the two mechanism controls, outside every Holm family, at every budget
FULL_STEP_CONTROL = "full-step-control"
MIN_PUBLIC_LOSS_CONTROL = "min-public-loss-control"
CONTROL_ARMS = (FULL_STEP_CONTROL, MIN_PUBLIC_LOSS_CONTROL)
# the full-step control with FedSift's curvature transformation (zeta 0.1, refresh 1); the third control on Pima/Debrecen
CURVATURE_FULL = "full-step-curvature"
CURVATURE_FULL_DATASETS = LR_DATASETS
FEDAVG = "fedavg"                         # non-private reference outside every family; no budget, one fit per block
DESCRIPTIVE_UNIFORMSIFT_RUN = False       # Uniform Sift's own descriptive row is not run; the analysis labels it

# FedSift's ablations: mechanism (configuration section) -> the arm that switches it off
ABLATION_MODULES = ("public_initialization", "curvature_transformation", "short_memory_direction",
                  "loss_difference_screening", "output_selection")
ABLATION_BY_MODULE = {"public_initialization": "fedsift-no-public-init",
                    "curvature_transformation": "fedsift-no-curvature",
                    "short_memory_direction": "fedsift-no-short-memory",
                    "loss_difference_screening": "fedsift-no-screening",
                    "output_selection": "fedsift-no-output-selection"}
ABLATION_ARMS = tuple(ABLATION_BY_MODULE[m] for m in ABLATION_MODULES)
ABLATION_DATASETS = DATASETS                   # all five mechanisms are active on all four datasets at all budgets

# on Survey, a further ablation replaces output-weight gradient scaling by record-wise clipping with C = 8 (Section 5.1)
INCLUDE_GRADIENT_SCALING_ABLATION = True
GRADIENT_SCALING_MODULE = "output_weight_scaling"
GRADIENT_SCALING_ABLATION = "fedsift-no-gradient-scaling"
GRADIENT_SCALING_DATASETS = ("survey",)

# FedSift without public initialization and curvature transformation on Pima/Debrecen at every budget: a descriptive
# row outside every family
INCLUDE_BASE_ABLATION_ARM = True
BASE_ABLATION_ARM = "fedsift-no-init-no-curvature"
BASE_ABLATION_DATASETS = LR_DATASETS


# ---------------------------------------------------------------------------
# Items: what the evaluation runs, at which budgets and on which datasets
# ---------------------------------------------------------------------------
# One item is one campaign kind. Each private item runs at epsilon 4, 8 and 12 with the same number of blocks; FedAvg
# has no budget and runs once per block, in the main comparison, in each consent scenario and as an attack target.
# 'blocks' names the design size: "n" (the dataset's block count) or "scenario_n" (the consent scenarios' block count).
# 'reducible' marks the items outside the main comparison whose block counts the reduction rule may scale.

SCENARIOS = ("B1+", "B1-", "B2", "B3")    # the four consent scenarios of Section 5.2
SCENARIO_TAG_NAMES = {"B1+": "b1p", "B1-": "b1m", "B2": "b2", "B3": "b3"}

# the items, their budgets, datasets, design sizes and reducibility
ITEMS = {
    # main comparison: FedSift and the four comparison methods
    "b0": dict(budgets=BUDGETS, datasets=DATASETS, blocks="n", reducible=False, scenarios=False, attack=False,
               source="Sections 5.1-5.2: FedSift and the four comparison methods"),
    # the full-step control and minimum-public-loss selection at every budget, outside every family
    "controls": dict(budgets=BUDGETS, datasets=DATASETS, blocks="n", reducible=True, scenarios=False, attack=False,
                     source="Section 5.1: mechanism controls"),
    # FedAvg, the non-private reference: no budget, once per block
    "reference": dict(budgets=(None,), datasets=DATASETS, blocks="n", reducible=False, scenarios=False, attack=False,
                      source="Section 5.1: non-private FedAvg reference"),
    # the full-step control with curvature transformation on Pima/Debrecen at every budget
    "curvfull": dict(budgets=BUDGETS, datasets=CURVATURE_FULL_DATASETS, blocks="n", reducible=True, scenarios=False,
                     attack=False, source="Section 5.1: full-step control with curvature transformation"),
    # one-at-a-time ablations on all four datasets, with the gradient-scaling ablation and the descriptive row by flag
    "ablations": dict(budgets=BUDGETS, datasets=ABLATION_DATASETS, blocks="n", reducible=True, scenarios=False, attack=False,
                source="Sections 5.1-5.2: ablations"),
    # consent scenarios: FedSift and the four comparison methods per scenario and budget (no controls)
    "scenario": dict(budgets=BUDGETS, datasets=DATASETS, blocks="scenario_n", reducible=True, scenarios=True,
                     attack=False, source="Section 5.2: consent scenarios"),
    # FedAvg in each consent scenario, once per block
    "scenario_reference": dict(budgets=(None,), datasets=DATASETS, blocks="scenario_n", reducible=True,
                               scenarios=True, attack=False, source="Section 5.2: FedAvg in the consent scenarios"),
    # malicious-client units on the main-comparison models of the attacked private arms at every budget, the
    # full-step control attacked as a control
    "attack": dict(budgets=BUDGETS, datasets=DATASETS, blocks="n", reducible=True, scenarios=False, attack=True,
                   source="Section 5.3: malicious clients"),
    # malicious-client units on FedAvg's main-comparison models, once per block
    "attack_reference": dict(budgets=(None,), datasets=DATASETS, blocks="n", reducible=True, scenarios=False,
                             attack=True, source="Section 5.3: malicious clients against FedAvg"),
}
CAMPAIGN_KINDS = tuple(ITEMS)


def item_arms(item, dataset, epsilon=None):
    """The arms of one item on one dataset at one budget (epsilon None for the reference items); () where the item does
    not run on the dataset. Attack items return the attacked target arms."""
    _check_item(item, dataset, epsilon)
    if dataset not in ITEMS[item]["datasets"]:
        return ()
    if item == "b0":
        return (CLAIMANT,) + NATIVE_ARMS
    if item == "controls":
        return CONTROL_ARMS
    if item in ("reference", "scenario_reference", "attack_reference"):
        return (FEDAVG,)
    if item == "curvfull":
        return (CURVATURE_FULL,)
    if item == "ablations":
        arms = ABLATION_ARMS
        if INCLUDE_GRADIENT_SCALING_ABLATION and dataset in GRADIENT_SCALING_DATASETS:
            arms += (GRADIENT_SCALING_ABLATION,)
        if INCLUDE_BASE_ABLATION_ARM and dataset in BASE_ABLATION_DATASETS:
            arms += (BASE_ABLATION_ARM,)
        return arms
    if item == "scenario":
        return SCENARIO_ARMS
    if item == "attack":
        return ATTACKED_PRIVATE_ARMS + ATTACK_CONTROL_ARMS
    raise ValueError(f"unknown item {item}")


def item_budgets(item):
    return ITEMS[item]["budgets"]


def evaluation_arms(dataset):
    """Every arm the evaluation runs (or attacks) on one dataset, in any item."""
    out = []
    for item in CAMPAIGN_KINDS:
        for eps in item_budgets(item):
            for arm in item_arms(item, dataset, eps):
                if arm not in out:
                    out.append(arm)
    return tuple(out)


# ---------------------------------------------------------------------------
# Draws and design sizes
# ---------------------------------------------------------------------------

# On Clinical/Survey, Uniform Sift and minimum-public-loss selection train one model per fold for each of three noise
# draws and are averaged over the draws in each block, in every item that runs them (main comparison, controls,
# consent scenarios); on Pima/Debrecen every arm runs one draw (Section 5.2).
THREE_DRAW_ARMS = (NATIVE_UNIFORMSIFT, MIN_PUBLIC_LOSS_CONTROL)
DRAWS_THREE = 3
THREE_DRAW_DATASETS = MLP_DATASETS


def draws(dataset, arm):
    """Noise draws per formal fit of one arm (formal nodes only; calibration runs and searches are shared by the
    draws)."""
    return DRAWS_THREE if dataset in THREE_DRAW_DATASETS and arm in THREE_DRAW_ARMS else 1


# Blocks per dataset, equal across budgets: 40 on Clinical and 20 on Survey; Pima/Debrecen from the design file
# (90 and 15)
N_BLOCKS_KEPT = {"clinical": 40, "survey": 20}
N_BLOCKS_FROM_DESIGN = LR_DATASETS

# Consent-scenario blocks: Clinical from the design file (10); Survey 5, Pima 20, Debrecen 20. On Pima/Debrecen
# item_blocks caps a scenario item at the blocks of the item whose selected settings it reuses (Debrecen: 15).
SCENARIO_N_KEPT = {"survey": 5, "pima": 20, "debrecen": 20}
SCENARIO_N_FROM_DESIGN = ("clinical",)


def n_blocks(dataset, design_file=None):
    """The block count of one dataset at every budget: the fixed value on Clinical/Survey, the design file's on
    Pima/Debrecen (design_file = the parsed design file, schema DESIGN_SCHEMA)."""
    if dataset in N_BLOCKS_KEPT:
        return N_BLOCKS_KEPT[dataset]
    if dataset not in N_BLOCKS_FROM_DESIGN:
        raise ValueError(f"unknown dataset {dataset}")
    if design_file is None:
        raise ValueError(f"the block count on {dataset} comes from the evaluation design file")
    return int(design_file["datasets"][dataset]["n"]["value"])


def scenario_n(dataset, design_file=None):
    """The consent-scenario block count of one dataset at every budget."""
    if dataset in SCENARIO_N_KEPT:
        return SCENARIO_N_KEPT[dataset]
    if dataset not in SCENARIO_N_FROM_DESIGN:
        raise ValueError(f"unknown dataset {dataset}")
    if design_file is None:
        raise ValueError("the Clinical consent-scenario block count comes from the evaluation design file")
    return int(design_file["datasets"][dataset]["scenario_n"]["value"])


# Consent scenarios: on Clinical/Survey each method repeats its search in each scenario, starting from the server-rate
# grid its epsilon has after the grid-edge rounds, with its own calibration runs on the scenario's V_ctrl and V_sel;
# on Pima/Debrecen each method reuses the setting selected in the main comparison for the same split and block.
SCENARIO_ARMS = (CLAIMANT,) + NATIVE_ARMS   # no controls; FedAvg runs in scenario_reference
SCENARIO_RESEARCH = {"clinical": True, "survey": True, "pima": False, "debrecen": False}
# the item whose inner search gives a Pima/Debrecen consent-scenario item its selected setting; item_blocks caps the
# scenario item at that item's blocks
XI_SOURCE_ITEMS = {"scenario": "b0", "scenario_reference": "reference"}

# ---------------------------------------------------------------------------
# Compute limit and block-count reduction rule
# ---------------------------------------------------------------------------

# The planned design must fit in 240 hours of wall time at up to six single-thread processes; the 4-process and
# 80-hour readings are reported beside it. When it does not fit, first one common factor s in {3/4, 1/2} scales the
# block count of every reducible item of the dataset at every budget; then, if needed, the main comparison's block
# count is capped at the largest DESIGN_BLOCK_GRID value that fits, the same at every budget, and labelled
# "underpowered".
COMPUTE_LIMIT_HOURS = 240
COMPUTE_PROCESSES = 6
COMPUTE_SIDE_READINGS = dict(workers=4, hours=80)
REDUCTION_FACTORS = (0.75, 0.5)
# a scaled block count is rounded up, so an item keeps at least the stated share of its blocks
REDUCTION_ROUNDING = "ceil"
UNDERPOWERED_LABEL = "underpowered"


def _ceil(x):
    k = int(x)
    return k if k == x else k + 1


def item_blocks(item, dataset, design_file=None, reduction=None, b0_cap=None):
    """Blocks of one item on one dataset, equal at every budget. reduction: None or one of REDUCTION_FACTORS (applies to
    reducible items only); b0_cap: None or a DESIGN_BLOCK_GRID value capping the dataset's block count (the main
    comparison first; every item derived from it follows). Scenario items scale their own scenario block count; on
    Pima/Debrecen a scenario item is then capped at the blocks of the item whose selected settings it reuses."""
    if item not in ITEMS:
        raise ValueError(f"unknown item {item}")
    if reduction is not None and reduction not in REDUCTION_FACTORS:
        raise ValueError(f"reduction factor {reduction} is not one of {REDUCTION_FACTORS}")
    if b0_cap is not None and b0_cap not in DESIGN_BLOCK_GRID:
        raise ValueError(f"block cap {b0_cap} is not a value of the design block grid")
    if ITEMS[item]["blocks"] == "scenario_n":
        n = scenario_n(dataset, design_file)
    else:
        n = n_blocks(dataset, design_file)
        if b0_cap is not None:
            n = min(n, int(b0_cap))
    if reduction is not None and ITEMS[item]["reducible"]:
        n = _ceil(n * reduction)
    if item in XI_SOURCE_ITEMS and not SCENARIO_RESEARCH[dataset]:
        # scenario block b reuses the setting selected in block b of the source item, so a Pima/Debrecen
        # consent-scenario item has min(its scaled scenario block count, the source item's blocks under the same
        # design file, reduction and cap) blocks
        n = min(n, item_blocks(XI_SOURCE_ITEMS[item], dataset, design_file, reduction, b0_cap))
    return n


def design_rows(dataset, design_file=None, reduction=None, b0_cap=None):
    """The evaluation design of one dataset as rows: one per (item, epsilon, scenario, arm), with blocks, repetitions,
    folds, draws, attack units per target model and the formal fits it plans (attack units count as fits). The planner
    (experiment_plan.check_design) must reproduce this enumeration."""
    reps = len(LR_REPS) if dataset in LR_DATASETS else 1
    rows = []
    for item in CAMPAIGN_KINDS:
        spec = ITEMS[item]
        if dataset not in spec["datasets"]:
            continue
        blocks = item_blocks(item, dataset, design_file, reduction, b0_cap)
        for eps in spec["budgets"]:
            for scenario in (SCENARIOS if spec["scenarios"] else ("B0",)):
                for arm in item_arms(item, dataset, eps):
                    k = draws(dataset, arm)
                    units = len(attack_units()) if spec["attack"] else 1
                    rows.append(dict(item=item, epsilon=eps, scenario=scenario, arm=arm, blocks=blocks, reps=reps,
                                     folds=len(OUTER_FOLDS), draws=k if not spec["attack"] else 1, units=units,
                                     formal_fits=blocks * reps * len(OUTER_FOLDS) * (1 if spec["attack"] else k)
                                     * units))
    return rows


def formal_fit_counts(dataset, design_file=None, reduction=None, b0_cap=None):
    """{item: planned formal fits} of one dataset."""
    out = {}
    for row in design_rows(dataset, design_file, reduction, b0_cap):
        out[row["item"]] = out.get(row["item"], 0) + row["formal_fits"]
    return out


# ---------------------------------------------------------------------------
# Server-learning-rate grids and the grid-edge rounds (Section 4.5)
# ---------------------------------------------------------------------------
# On Clinical/Survey the server learning rate of each candidate is chosen from a grid G without privacy cost. Before
# the private fits of an epsilon start, calibration rounds of FedSift and the four comparison methods check whether
# the chosen rate sits on an edge of G; an edge chosen by a voting arm is widened by one factor-2 step, within the
# limits below.

RATE_FAMILIES = ("fedadam", "fedavg")     # execution.rate_family: DP-FedAvg 'fedavg', every other arm 'fedadam'
# the (down, up) steps of the dataset's base grid from which extensions are counted
RATE_GRID_BASE_STEPS = {"clinical": {"fedadam": (3, 0), "fedavg": (3, 0)},
                      "survey": {"fedadam": (2, 1), "fedavg": (0, 0)}}
# Starting grids of every epsilon: Clinical FedAdam family {0.00625 .. 0.4}, DP-FedAvg {0.125 .. 8}; Survey FedAdam
# family {0.05 .. 6.4} and DP-FedAvg {1, 10, 30, 100}
RATE_GRID_START_STEPS = {"clinical": {"fedadam": (3, 0), "fedavg": (3, 0)},
                       "survey": {"fedadam": (2, 2), "fedavg": (0, 0)}}
# The top rate of each starting grid
RATE_GRID_TOP_AT_START = {"clinical": {"fedadam": 0.4, "fedavg": 8.0}, "survey": {"fedadam": 6.4, "fedavg": 100.0}}
# at most two factor-2 extensions per edge, counted from RATE_GRID_BASE_STEPS (100 -> 200 -> 400)
RATE_GRID_MAX_EXTENSIONS = 2
RATE_GRID_FACTOR = 2.0
# the FedAdam family's Survey top is capped at 12.8; DP-FedAvg's Survey top has no cap
RATE_GRID_TOP_CAP = {"survey": {"fedadam": 12.8, "fedavg": None}}
# calibration rounds of one epsilon: the first and at most two more, and none once a private node of that epsilon has
# started
RATE_GRID_MAX_ROUNDS_AFTER_FIRST = 2
# FedSift and the four comparison methods vote on the edges; the controls, the ablations and the consent scenarios use
# the grid that results for their epsilon
RATE_GRID_VOTING_ARMS = (CLAIMANT,) + NATIVE_ARMS


def rate_grid_extensions_left(dataset, family):
    """{edge: extensions left} at the start of the evaluation ('down', 'up'): two per edge counted from the base steps,
    the top edge further limited by RATE_GRID_TOP_CAP. Survey FedAdam top: 1 (6.4 -> 12.8); Survey DP-FedAvg top: 2
    (200, 400)."""
    base, start = RATE_GRID_BASE_STEPS[dataset][family], RATE_GRID_START_STEPS[dataset][family]
    left = {"down": RATE_GRID_MAX_EXTENSIONS - (start[0] - base[0]), "up": RATE_GRID_MAX_EXTENSIONS - (start[1] - base[1])}
    cap = RATE_GRID_TOP_CAP.get(dataset, {}).get(family)
    if cap is not None:
        top = RATE_GRID_TOP_AT_START[dataset][family]
        k = 0
        while k < left["up"] and top * RATE_GRID_FACTOR ** (k + 1) <= cap * (1 + 1e-12):
            k += 1
        left["up"] = k
    return left


# ---------------------------------------------------------------------------
# Constants of the decision rules (Section 5.2)
# ---------------------------------------------------------------------------
# Delta_m is twice the minimum lead of Section 5.2: a comparison passes when its mean lead is at least Delta_m / 2.

DELTA_M_KEPT = {"clinical": 0.2 * 0.00460, "survey": 0.2 * 0.00644}
# Delta_m on Clinical/Survey, unrounded, shown as 0.00092 and 0.00129; it was fixed at epsilon 8 before the evaluation
HALF_DELTA_M_KEPT = {d: v / 2 for d, v in DELTA_M_KEPT.items()}
# the unrounded minimum leads the analysis uses, 0.000460 and 0.000644. Pima/Debrecen Delta_m comes from the design
# file; the 2025 survey uses Survey's minimum lead
EXTERNAL_DELTA_M_FROM = "survey"
# Pima/Debrecen Delta_m is the mean over epsilon 4, 8 and 12 of 0.2 x (DP-FedAdam log loss - non-private centralized
# log loss), each on repetition 0 (the first partition); the per-budget values give a sensitivity row
DELTA_M_SHARE = 0.2
PER_BUDGET_SENSITIVITY_DATASETS = LR_DATASETS
# fourth pass condition: mean AUROC difference >= -0.002 and mean recall difference >= -0.01 against every comparison
# method; on Pima/Debrecen the design file lists the checks that remain in force
SECONDARY_AUROC_MIN_DIFF = -0.002
SECONDARY_RECALL_MIN_DIFF = -0.01
SECONDARY_FROM_DESIGN = LR_DATASETS
# third pass condition: a failed FedSift fit at any budget blocks every comparison of the dataset; divergent fits are
# compared per comparison, with the pooled count reported beside it
DIVERGENCE_SCOPE = "dataset_all_budgets"
FAILED_FIT_LOG_LOSS = 16.11809565095832               # -ln(1e-7), the log loss of a failed fit (the loss cap)
FAILED_FIT_BRIER = 1.0                               # Brier score of a failed fit: 1, every record misranked
BOOTSTRAP_RESAMPLES = 2000                           # bootstrap resamples of record groups
BOOTSTRAP_PURPOSES = ("record_group", "attack")      # seed strings fedsift-bootstrap|R|<dataset>|<purpose>
ALPHA = 0.05                                         # family-wise level per endpoint
BRIER_RULES = ("significant",)
LOG_LOSS_RULES = ("significant", "lead_reached", "no_excess_failures", "secondary_checks_pass")
THRESHOLD_SENSITIVITY_GRIDS = {"clinical": "grid101", "survey": "grid101", BRFSS2025: "grid101",
                               "pima": "grid17", "debrecen": "grid17"}   # threshold grids of the sensitivity rows
EXPLORATORY_MARGIN_SHARES = (0.10, 0.30)                # the lead condition at Delta_m shares 0.10 and 0.30
DECISION_CURVE_RANGE = (0.05, 0.50)                  # threshold range of the decision curves
# the scope statement of every Pima/Debrecen result (Section 5.2)
PARTITION_WORDING = "conditional on the three partitions"
PARTITION_WORDING_DATASETS = LR_DATASETS

# Labels written beside rows
LABEL_EXPLORATORY = "exploratory analysis"
LABEL_SUPPLEMENTARY = "supplementary control"
LABEL_DESCRIPTIVE_NOT_RUN = "descriptive UniformSift row not run"

# ---------------------------------------------------------------------------
# Holm families (Section 5.2). A comparison contrast is (dataset, epsilon, claimant arm, comparator arm),
# d = metric(claimant) - metric(comparator); the families hold no control, reference, curvature control, ablation or
# descriptive arm.
# ---------------------------------------------------------------------------

PRIMARY_JOINT_DATASETS = MLP_DATASETS     # one joint family of 24 on Clinical and Survey (4 methods x 2 x 3 budgets)
ATTACK_POSITIONS = (0, 1, 2, 3, 4)          # five client positions per (attack, dataset)
SCENARIO_BOUNDS_PER_CELL = 16                  # 4 scenarios x 4 comparison methods per (dataset, budget) cell


def contrasts(datasets, comparators=NATIVE_ARMS, budgets=BUDGETS):
    """(dataset, epsilon, claimant, comparator) for every dataset, budget and comparator, in that nesting order."""
    return tuple((d, float(e), CLAIMANT, c) for d in datasets for e in budgets for c in comparators)


def contrast_id(contrast):
    d, e, a, c = contrast
    return f"{d}|eps{float(e):g}|{a}|{c}"


def ablation_arm(module):
    """The arm that switches `module` off."""
    if module == GRADIENT_SCALING_MODULE:
        return GRADIENT_SCALING_ABLATION
    return ABLATION_BY_MODULE[module]


def ablation_failure_pairs():
    """The (mechanism, dataset) pairs of the failure sign test: all 20 active pairs, plus output-weight gradient
    scaling on Survey (21 pairs, Section 5.2)."""
    pairs = tuple((m, d) for d in ABLATION_DATASETS for m in ABLATION_MODULES)
    if INCLUDE_GRADIENT_SCALING_ABLATION:
        pairs += tuple((GRADIENT_SCALING_MODULE, d) for d in GRADIENT_SCALING_DATASETS)
    return pairs


def families():
    """Every Holm family of the evaluation as data (one analysis run over all budgets). Keys: name, endpoint, members,
    sided, correction, rules (the pass conditions that apply), nc (near-ceiling handling), success, rule (the paper
    passage that defines the family)."""
    out = []
    primary = (
        ("primary_cs", PRIMARY_JOINT_DATASETS, "stays",
         "all_24", "Section 5.2: Clinical and Survey together, 24 comparisons"),
        ("primary_pima", ("pima",), "leaves_cell", "all_members_per_cell", "Section 5.2: Pima, 12 comparisons"),
        ("primary_debrecen", ("debrecen",), "leaves_cell", "all_members_per_cell",
         "Section 5.2: Debrecen, 12 comparisons"),
        ("external", (BRFSS2025,), "leaves_cell", "per_contrast_with_scope_label",
         "Section 5.2: the 2025 survey, 12 comparisons; near-ceiling handling per cell from Survey"),
    )
    for name, datasets, nc, success, rule in primary:
        members = contrasts(datasets)
        out.append(dict(name=name, endpoint="log_loss", members=members, sided="one", correction="holm",
                        rules=LOG_LOSS_RULES, nc=nc, success=success, decides_cell=True, rule=rule))
    for name, datasets, nc, success, rule in primary:
        mirror = "brier_" + name.replace("primary_", "")
        out.append(dict(name=mirror, endpoint="brier", members=contrasts(datasets), sided="one", correction="holm",
                        rules=BRIER_RULES, nc=nc, success="named_disagreement", decides_cell=False,
                        rule=f"Brier-score mirror of {name}"))
    out.append(dict(name="ablation_loss", endpoint="log_loss",
                    members=tuple((m, d, float(e)) for d in ABLATION_DATASETS for e in BUDGETS for m in ABLATION_MODULES),
                    sided="two", correction="holm", rules=("contributes_or_harms",), nc=None,
                    success="module_labels", decides_cell=False,
                    rule="Section 5.2: 60 ablation differences; effect size Delta_m(D)/2"))
    out.append(dict(name="ablation_failure", endpoint="failed_or_divergent_units", members=ablation_failure_pairs(),
                    sided="one", correction="holm", rules=("sign_test_with_loss_ni",), nc=None,
                    success="module_labels", decides_cell=False,
                    rule="Section 5.2: failure sign test over 21 mechanism-dataset pairs"))
    for attack in MALICIOUS_ATTACKS:
        for d in DATASETS:
            out.append(dict(name=f"attack_{attack}_{d}", endpoint="log_loss_increase",
                            members=tuple((p, float(e)) for e in BUDGETS for p in ATTACK_POSITIONS),
                            contrast=(d, CLAIMANT, NATIVE_DP_FEDAVG), control_contrast=(d, CLAIMANT, FULL_STEP_CONTROL),
                            sided="two", correction="holm", rules=("attack_size",), nc=None,
                            success="named_positions", decides_cell=False,
                            rule="Section 5.3: 15 comparisons per dataset and attack"))
    return tuple(out)


def family(name):
    out = [f for f in families() if f["name"] == name]
    if len(out) != 1:
        raise ValueError(f"no family {name}")
    return out[0]


def comparison_families():
    """The log-loss and Brier comparison families (members are contrasts)."""
    return tuple(f for f in families() if f["endpoint"] in ("log_loss", "brier") and f["name"] != "ablation_loss")


def simultaneous_interval_sets():
    """The contrasts of each record-group simultaneous interval (max-|t|): per dataset over its 12 contrasts, and the
    12 of the 2025 survey."""
    return {d: contrasts((d,)) for d in DATASETS + (BRFSS2025,)}


def consent_scenario_cells():
    """The consent-scenario statement of Section 5.2: one per (dataset, budget) cell, needing all 16 of its bounds
    (scenario, comparator), unadjusted, each a one-sided 95% upper block bound of the log-loss difference at or below
    the minimum lead Delta_m/2; every failed bound is named; no dataset-wide conjunction."""
    return {(d, float(e)): tuple((s, c) for s in SCENARIOS for c in NATIVE_ARMS) for d in DATASETS for e in BUDGETS}


def cells():
    """Every (dataset, epsilon) claim cell, in presentation order per dataset."""
    return tuple((d, float(e)) for d in DATASETS for e in PRESENTATION_ORDER)


# Statements inside the families (no family of their own), per cell
SUPERIOR_TO = NATIVE_DP_ARMS                     # superior to the three DP comparison methods ...
NONINFERIOR_TO = (NATIVE_UNIFORMSIFT,)           # ... and non-inferior to Uniform Sift within Delta_m/2
# outside every family, reported per cell: FedSift against the full-step control and minimum-public-loss selection,
# and on Pima/Debrecen the curvature control beside FedSift - full-step control
MECHANISM_CONTRASTS = ((CLAIMANT, FULL_STEP_CONTROL), (CLAIMANT, MIN_PUBLIC_LOSS_CONTROL), (CLAIMANT, CURVATURE_FULL))


def module_label(contribution_cells, harm_cells):
    """The label of one mechanism from its contribution and harm cell counts (Section 5.2: supported when it
    contributes in at least one setting and harms in fewer settings than it contributes)."""
    if contribution_cells < 1:
        return "not supported"
    return "supported" if harm_cells < contribution_cells else "trade-off"


# ---------------------------------------------------------------------------
# Attacks (Section 5.3)
# ---------------------------------------------------------------------------

# attacked arms FedAvg, DP-FedAvg and FedSift, with the full-step control attacked as a control; the target models are
# the main-comparison models of every budget (FedAvg's once per block), each malicious unit at its target's epsilon
ATTACKED_ARMS = (FEDAVG, NATIVE_DP_FEDAVG, CLAIMANT)
ATTACKED_PRIVATE_ARMS = (NATIVE_DP_FEDAVG, CLAIMANT)
ATTACK_CONTROL_ARMS = (FULL_STEP_CONTROL,)
MALICIOUS_ATTACKS = ("label_flip", "sign_flip")        # label flipping and the sign attack
MALICIOUS_POSITIONS = ATTACK_POSITIONS                   # ten units per target model
RECONSTRUCTION_DATASETS = LR_DATASETS                  # attribute reconstruction on Pima/Debrecen only
ATTACK_CONTRAST = (CLAIMANT, NATIVE_DP_FEDAVG)           # FedSift against DP-FedAvg
ATTACK_SUPPLEMENT_CONTRAST = (CLAIMANT, FULL_STEP_CONTROL)          # control contrast, in the supplement
ATTACK_SIZE_SHARE = 0.5                                  # a position counts at |d| >= Delta_m/2 (the minimum lead)


def attack_units():
    """The task 'attack' values of one target model: '<attack>/<position>'."""
    return tuple(f"{a}/{p}" for a in MALICIOUS_ATTACKS for p in MALICIOUS_POSITIONS)


def attacked_arms_all():
    return ATTACKED_ARMS + ATTACK_CONTROL_ARMS


# ---------------------------------------------------------------------------
# Privacy units: zCDP rho per search and formal fit on Clinical/Survey, PRV mu on Pima/Debrecen
# ---------------------------------------------------------------------------

RHO_SEARCH = 0.148826                                # one in-budget search per fold and arm
RHO_FORMAL = {4.0: 0.148826, 8.0: 0.900310, 12.0: 1.970943}   # one formal fit
PRV_MU = {4.0: 0.923, 8.0: 1.664, 12.0: 2.315}       # Pima/Debrecen PRV run, the largest over the noise tables

# ---------------------------------------------------------------------------
# The evaluation design file (block counts and margins per dataset)
# ---------------------------------------------------------------------------

DESIGN_SCHEMA = "fedsift-evaluation-design"   # the design file's schema (resources/design.json)
DESIGN_BLOCK_GRID = (10, 15, 20, 25, 30, 40, 60, 90, 120, 150)   # the block counts a reduced design may cap at
# Indicative design values, for planning estimates and count tests only; the design file governs every run
INDICATIVE_DESIGN = dict(n={"pima": 90, "debrecen": 15}, scenario_n={"clinical": 10},
                     delta_m={"pima": 0.002809, "debrecen": 0.021836})

# ---------------------------------------------------------------------------
# Campaign tags. The seed root is seeds.root_tag(seed_root) = constants.SEED_ROOT_PREFIX + hash.
# ---------------------------------------------------------------------------


def campaign_tag(root, dataset, kind, epsilon=None, scenario=None):
    """The run tag of one evaluation campaign. '<e>' is written with ':g':
      b0, controls, curvfull, ablations, attack   '<root>-<dataset>-<kind>-eps<e>'
      reference, attack_reference           '<root>-<dataset>-<kind>'
      scenario                              '<root>-<dataset>-scenario-<s>-eps<e>'
      scenario_reference                    '<root>-<dataset>-scenario-<s>-reference'
    The root is the seed tag of every evaluation campaign."""
    _check_item(kind, dataset, epsilon, strict_dataset=True)
    spec = ITEMS[kind]
    if spec["scenarios"] != (scenario is not None) or (scenario is not None and scenario not in SCENARIOS):
        raise ValueError(f"campaign kind {kind} with scenario {scenario}")
    if kind == "scenario":
        return f"{root}-{dataset}-scenario-{SCENARIO_TAG_NAMES[scenario]}-eps{float(epsilon):g}"
    if kind == "scenario_reference":
        return f"{root}-{dataset}-scenario-{SCENARIO_TAG_NAMES[scenario]}-reference"
    if epsilon is None:
        return f"{root}-{dataset}-{kind}"
    return f"{root}-{dataset}-{kind}-eps{float(epsilon):g}"


def campaign_tags(root, dataset):
    """Every evaluation campaign tag of one dataset (items that do not run on the dataset are left out)."""
    out = []
    for kind in CAMPAIGN_KINDS:
        spec = ITEMS[kind]
        if dataset not in spec["datasets"]:
            continue
        for eps in spec["budgets"]:
            for scenario in (SCENARIOS if spec["scenarios"] else (None,)):
                out.append(campaign_tag(root, dataset, kind, eps, scenario))
    return tuple(out)


def _check_item(item, dataset, epsilon, strict_dataset=False):
    if item not in ITEMS:
        raise ValueError(f"unknown campaign kind {item}")
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset}")
    budgets = ITEMS[item]["budgets"]
    if epsilon is None:
        if None not in budgets:
            raise ValueError(f"{item} runs at a budget; epsilon is missing")
    elif None in budgets or float(epsilon) not in budgets:
        raise ValueError(f"{item} does not run at epsilon {epsilon}")
    if strict_dataset and dataset not in ITEMS[item]["datasets"]:
        raise ValueError(f"{item} does not run on {dataset}")
