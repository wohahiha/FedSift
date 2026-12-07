"""Fixed values of the evaluation.

EVALUATION_SEED_ROOT is the evaluation's only seed: every initialization, search, bootstrap and attack seed, every
client partition and consent draw and every keyed noise stream is derived from it. The first part of this module holds
the exact labels that enter those derivations; the second part holds the SHA-256 digests of the inputs the evaluation
checks before it reads them.
"""

# ---------------------------------------------------------------------------------------------------------------------
# Fixed labels of the random streams. The published results were drawn with these exact bytes; changing any of them
# changes the random draws.
# ---------------------------------------------------------------------------------------------------------------------

EVALUATION_SEED_ROOT = "8544f6c1fc0f8f389b79225fa69dfa519198b56a92dd5454dca6c7cc58a29aa1"
SEED_ROOT_PREFIX = "s4-"
SEED_ROOT = SEED_ROOT_PREFIX + EVALUATION_SEED_ROOT

# seed strings; runner.seed_from_string turns each into a 64-bit seed
INIT_SEED_FORMAT = "fedsift-init|{root}|{dataset}|fold{fold}|block{block}"
SEARCH_SEED_FORMAT_REPEATED = "fedsift-search|{root}|{dataset}|rep{rep}|fold{fold}|block{block}"   # Pima, Debrecen
SEARCH_SEED_FORMAT = "fedsift-search|{root}|{dataset}|fold{fold}"                                  # Clinical, Survey
BOOTSTRAP_SEED_FORMAT = "fedsift-bootstrap|{root}|{dataset}|{purpose}"
ATTACK_STUDY_FORMAT = "fedsift-attack|{root}"
BOOTSTRAP_PURPOSE_RECORD_GROUP = "record_group"
BOOTSTRAP_PURPOSE_ATTACK = "attack"
EXTERNAL_DATASET = "brfss2025"

# task fields and their values as the keyed noise streams hash them
FORMAL_STAGE = "formal"
SEARCH_STAGE = "search"
CALIBRATION_STAGE = "pilot"
STAGES = (FORMAL_STAGE, SEARCH_STAGE, CALIBRATION_STAGE)
SCENARIOS = ("B0", "B1+", "B1-", "B2", "B3")

# keyed Gaussian noise of the neural-network clients and of the server-learning-rate calibration runs
CLIENT_NOISE_DOMAIN = "fedsift_merged_keyed_noise_v1"
CALIBRATION_NOISE_DOMAIN = "fedsift_merged_pilot_noise_v1"

# Owner of each arm's keyed noise streams on Clinical and Survey: public arm name -> the label hashed into every client
# and calibration noise key of that arm. The logistic-regression client noise key holds no arm.
NOISE_OWNER = {
    "fedsift": "fedsift_u-dev-F2_CONST",
    "fedsift-no-public-init": "fedsift_u-dev-F2_CONST_NOINIT",
    "fedsift-no-short-memory": "fedsift_u-dev-F2_CONST_NOM5B",
    "fedsift-no-curvature": "fedsift_u-dev-F2_CONST_NOCURV",
    "fedsift-no-screening": "fedsift_u-dev-F2_CONST_NOSCREEN",
    "fedsift-no-output-selection": "fedsift_u-dev-F2_CONST_EMA",
    "fedsift-no-gradient-scaling": "fedsift_u-dev-F2_CONST_NOM1B",
    "fedsift-no-init-no-curvature": "fedsift_u-dev-F2_CONST_BASE",
    "dp-fedavg": "native_dp_fedavg",
    "dp-fedadam": "native_dp_fedadam",
    "dp-fedyogi": "native_dp_fedyogi",
    "uniform-sift": "native_uniformsift",
    "full-step-control": "full",
    "min-public-loss-control": "argmin",
    "fedavg": "fedavg",
    "full-step-curvature": "full_curvature",
}

# keyed Gaussian noise of the logistic-regression clients
LR_NOISE_TAG = "gaussian_noise_v1"            # scoped key [study, dataset, repeat, fold, inner, seed, k, t, tag]
UNSCOPED_LR_NOISE_TAG = "gaussian_noise"      # unscoped key [dataset, fold, inner, seed, k, t, tag]
FORMAL_INNER_FOLD = -1                        # the inner-fold value of a fit on the whole development part

# record groups, consent draws and client partitions
FEATURE_GROUP_DOMAIN = "FedSift-N1\x00exact-feature-group-v1\x00"
CONSENT_NAMESPACE = "fedsift_p4_consent_v1"
CONSENT_SPLIT_NAMESPACE = "fedsift_p4_consent_split_v1"
OUTER_FOLD_DOMAIN = "fedsift_merged_p4_s4_outer_v1"
INNER_FOLD_DOMAIN = "fedsift_merged_p4_s4_inner_v1"
CLIENT_ROLE_NAMESPACE = "fedsift_merged_p4_s4_roles_v1"
ROLE_CLIENT = "client"
ROLE_INNER = "inner"
CLIENT_SPLIT_STUDY_PREFIX = "fedsift_merged_p4_s4_v1"
LABEL_SKEW_DOMAIN = "FedSift-N1/registered-client-label-skew/v1"
CLIENT_SPLIT_SCOPE = "p4_development_clients_fixed_label_skew"
CLIENT_SPLIT_ROLE = "development"
GROUP_MANIFEST_DOMAIN = "fedsift_merged_p4_group_manifest_v1"
OUTER_SPLIT_DOMAIN = "fedsift_merged_p4_outer_split_v1"
OUTER_SPLIT_SOURCE = "s4_fresh"
OUTER_SPLIT_ROOT_FIELD = "freeze_record_sha256"   # the field of the parent-split record that holds the seed root
CLIENT_NAMES = ("client_0", "client_1", "client_2", "client_3", "client_4")
FOLD_ORDER_TAG = "|order|"
FOLD_PART_TAG = "|part|"
GROUP_ORDER_TAG = "|group-order|"
CLIENT_CHOICE_TAG = "|client-choice|"
CLIENT_RANK_TAG = "|client-rank|"
ATTEMPT_TAG = "|attempt|"

# attack samples
ATTACK_PURPOSE_MEMBERSHIP = "membership"
ATTACK_PURPOSE_RECORDS = "reconstruction_records"
ATTACK_PURPOSE_INIT = "reconstruction_initialization"

# ---------------------------------------------------------------------------------------------------------------------
# Checked inputs. Every file below is compared with its SHA-256 before it is read.
# ---------------------------------------------------------------------------------------------------------------------

# the six dataset files, by file name (packaged under resources/data; data.common.data_dir resolves the folder)
INPUT_SHA256 = {
    "uci296_diabetes130.zip": "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a",
    "clinical_cohort.json.gz": "08b32fe3cdaf80031c83582109b129b67e79c7b00784b25efcb106bb5b168f7b",
    "uci891_cdc_health_indicators.zip": "5aa16ee30878e0161f3c62d67d2f9ca4f9f99f97b7d518c45b884f49488bdfe7",
    "survey_membership.json.gz": "c73424664762169b96c8bd45aabcfc7c46e9249b0b45160d9623a9b80ddb73db",
    "pima.csv": "b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac",
    "debrecen.arff": "b83485dd519127ac1ba06a95da5f1d12d4bde2a362eb32d7d353bdcabfa08a93",
}

# the consent table of each dataset: SHA-256 of the CSV text that data.consent.table_csv builds from the consent draw
CONSENT_TABLE_SHA256 = {
    "pima": "d7e1e7740150bdb57f7660f5cd21679a964db9854cea646af0920238cadaf18c",
    "debrecen": "70a48af3460f80a617b4d5c868f15a0c2fa0cb352b7f670583496cbe27c5727f",
    "clinical": "2142b65775f7a3db1a61130a600c47e413b6ddb7b9bfdf549f3898e19741356f",
    "survey": "77d8b4567102f3bb652ae3f00c0f38ca43f62ce2be87dd402fe25de2cb83bade",
}

# the evaluation design (block counts per dataset and the analysis margins), resources/design.json
DESIGN_SHA256 = "5099963179effa21bdd44c535188e26fc3f3c9006071a07b53db2ac1bfee7934"

# every packaged resource file, by its path under resources/
RESOURCE_SHA256 = {
    "data/raw/uci296_diabetes130.zip": INPUT_SHA256["uci296_diabetes130.zip"],
    "data/raw/uci891_cdc_health_indicators.zip": INPUT_SHA256["uci891_cdc_health_indicators.zip"],
    "data/splits/clinical_cohort.json.gz": INPUT_SHA256["clinical_cohort.json.gz"],
    "data/splits/survey_membership.json.gz": INPUT_SHA256["survey_membership.json.gz"],
    "data/pima.csv": INPUT_SHA256["pima.csv"],
    "data/debrecen.arff": INPUT_SHA256["debrecen.arff"],
    "design.json": DESIGN_SHA256,
    "schedules/rosters_pima_debrecen.json": "d781644186ad013f1bf5a5f4c3eb2a5f82d5f3a84ec9853f7cb67946db59397a",
    "schedules/initial_parameters_pima_debrecen.json":
        "d2a100a53afc6027ce3bce9d229ee390377eddcf381314852bfa3d6540aebb49",
    "schedules/prv_pima.json": "32c0c0c23aeee324b0ead2b7960f2aa87e145ac3c11377db7e5b2eb408ca2702",
    "schedules/prv_debrecen.json": "3e896f5875225d6602edd8f3916cfb88142b83452ddf34383eb5006e6c82c974",
}

# BRFSS 2025 (CDC), downloaded by the user: the zip archive and its XPT member
BRFSS2025_ZIP_SHA256 = "d26a8b391aa2966b58dc2a3ffddf8da050e9f38eb143d0f5ca7b3d21ece08f98"
BRFSS2025_XPT_MEMBER = "LLCP2025.XPT"
BRFSS2025_XPT_SHA256 = "d99262f8854f018a600c3538ee78e4308569af700abe6b92b36180336c24dec2"
