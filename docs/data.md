# Data

## Packaged files

The package ships every input the evaluation reads under `src/fedsift/resources/`. Each reader compares its file with
the SHA-256 recorded in `src/fedsift/constants.py` before it parses it, and `fedsift check-data` checks them all.

| File | Contents | Bytes | SHA-256 |
|---|---|---:|---|
| `data/pima.csv` | Pima Indians Diabetes Database, OpenML dataset 37: 768 records, 8 predictors and the label | 23,105 | `b78029447fae2743b3218bb2b76ef0d04afe8d7e55ce2faf4d1ec82d8f8ae8ac` |
| `data/debrecen.arff` | Diabetic Retinopathy Debrecen, UCI dataset 329: 1,151 records, 19 features and the label | 117,224 | `b83485dd519127ac1ba06a95da5f1d12d4bde2a362eb32d7d353bdcabfa08a93` |
| `data/raw/uci296_diabetes130.zip` | Diabetes 130-US Hospitals, UCI dataset 296: 101,766 encounters | 3,170,254 | `f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a` |
| `data/splits/clinical_cohort.json.gz` | the Clinical cohort: one encounter per patient, 69,980 patients with their 30-day readmission labels | 1,794,092 | `08b32fe3cdaf80031c83582109b129b67e79c7b00784b25efcb106bb5b168f7b` |
| `data/raw/uci891_cdc_health_indicators.zip` | CDC Diabetes Health Indicators, UCI dataset 891: 253,680 respondents of the 2015 BRFSS | 2,548,426 | `5aa16ee30878e0161f3c62d67d2f9ca4f9f99f97b7d518c45b884f49488bdfe7` |
| `data/splits/survey_membership.json.gz` | the identical-feature record group of every Survey respondent | 13,036,898 | `c73424664762169b96c8bd45aabcfc7c46e9249b0b45160d9623a9b80ddb73db` |
| `schedules/rosters_pima_debrecen.json` | the 48 search candidates of every arm on Pima and Debrecen, in search order (a scrambled Sobol design over each arm's hyperparameter ranges) | 643,122 | `d781644186ad013f1bf5a5f4c3eb2a5f82d5f3a84ec9853f7cb67946db59397a` |
| `schedules/initial_parameters_pima_debrecen.json` | the common random initial parameters of the comparison methods' logistic-regression models per dataset, outer repetition and outer fold, each drawn from Uniform(-1/sqrt(fan_in), 1/sqrt(fan_in)) | 12,335 | `d2a100a53afc6027ce3bce9d229ee390377eddcf381314852bfa3d6540aebb49` |
| `schedules/prv_pima.json`, `schedules/prv_debrecen.json` | the PRV-calibrated noise multipliers of every noise schedule at ε = 4, 8 and 12, δ = 10⁻⁵, 50 rounds, sampling rate 1, computed with the Opacus 1.5.4 PRV accountant (upper bound) and checked against RDP | 475,906 and 476,956 | `32c0c0c23aeee324b0ead2b7960f2aa87e145ac3c11377db7e5b2eb408ca2702`, `3e896f5875225d6602edd8f3916cfb88142b83452ddf34383eb5006e6c82c974` |
| `design.json` | the evaluation design: blocks per dataset (40 Clinical, 20 Survey, 90 Pima, 15 Debrecen), blocks of the consent scenarios, and the minimum leads of the decision rule | 12,716 | `5099963179effa21bdd44c535188e26fc3f3c9006071a07b53db2ac1bfee7934` |

The schedule files also carry a hash of their own payload (`rosters_sha256`, `vectors_sha256`, `content_sha256`),
which their readers check. The dataset folder can be replaced with `--data-dir DIR` or the environment variable
`FEDSIFT_DATA_DIR`; the folder then holds the same layout (`pima.csv`, `debrecen.arff`, `raw/`, `splits/`), and every
file is checked against the same hashes.

## The 2025 BRFSS file

The external check reads `LLCP2025XPT.zip` from the CDC's 2025 BRFSS page. The archive has SHA-256
`d26a8b391aa2966b58dc2a3ffddf8da050e9f38eb143d0f5ca7b3d21ece08f98`, and its member `LLCP2025.XPT` has SHA-256
`d99262f8854f018a600c3538ee78e4308569af700abe6b92b36180336c24dec2`. `fedsift brfss2025 score` checks both before it
reads any record, reads the SAS transport file with `fedsift/data/xport.py`, and recodes the 21 Survey predictors with
`fedsift/data/brfss2025.py`.

## Record groups

Records with identical feature values form one record group (`data.common.feature_group_id`, a SHA-256 over the
canonical feature values). Pima has 768 groups, Debrecen 1,146 and Survey 227,908; each Clinical patient is one group.
Folds, client partitions, public records and bootstrap resamples keep every group whole and are stratified by whether
a group holds a positive record.

## Public records and consent tables

The public records are drawn once per dataset from the records alone, without any fold or seed (`data/consent.py`,
paper Section 5.1):

1. Each group g receives two 64-bit keys: u_g, the first 8 bytes of the SHA-256 of a fixed label, the dataset name and
   g, and s_g, the same with a second label.
2. Random consent (scenario `B0`): within each stratum, the 20% of groups with the smallest (u_g, g), the count
   rounded half up.
3. Label-dependent consent (`B1+`, `B1-`): the shares of positive-containing and other groups solve
   p₊π + p₋(1 - π) = 0.2 with an odds ratio of 2 or 0.5, and each stratum contributes its groups in the same key order.
4. Covariate-dependent consent (`B2`): the 20% of groups with the smallest logit(u_g) + ln 2 · z_g, where z_g is the
   standardized covariate (inpatient visits on Clinical, body mass index on Survey and Pima, the microaneurysm count
   at confidence 0.5 on Debrecen).
5. Within each stratum, the consenting groups are ordered by (s_g, g); the first half (rounded up) forms the control
   set V_ctrl and the rest the selection set V_sel. All other development records are private and belong to the five
   clients.
6. One client's consent removed (`B3`) starts from `B0` and returns that client's public records to it; it is applied
   when the client partition is known (`data/assemble.py`).

`data.consent.table_csv` writes the result as a CSV table, one line per record: row id, group id, label, stratum, the
two keys and the status (`ctrl`, `sel` or `private`) under each scenario. The table is rebuilt every time a dataset is
loaded, and the SHA-256 of its text is compared with `constants.CONSENT_TABLE_SHA256` before the evaluation uses it:

| Dataset | SHA-256 of the consent table | Time on a desktop PC |
|---|---|---|
| Pima | `d7e1e7740150bdb57f7660f5cd21679a964db9854cea646af0920238cadaf18c` | 0.0 s |
| Debrecen | `70a48af3460f80a617b4d5c868f15a0c2fa0cb352b7f670583496cbe27c5727f` | 0.1 s |
| Clinical | `2142b65775f7a3db1a61130a600c47e413b6ddb7b9bfdf549f3898e19741356f` | 32 s |
| Survey | `77d8b4567102f3bb652ae3f00c0f38ca43f62ce2be87dd402fe25de2cb83bade` | 94 s |

## Client partitions and folds

Outer five-fold cross-validation splits the record groups by stratum (`data/partitions.py`): three independent
partitions on Pima and Debrecen, each with three inner folds for the search, and one partition on Clinical and Survey. On Pima and Debrecen the five clients receive 10%, 15%, 20%, 25% and 30% of the positive
records and the reverse shares of the negative records; on Clinical and Survey each group goes to one of the five
clients by a hash of its identifier. The Pima and Debrecen client partitions are seeded from the seed root and the
SHA-256 of the dataset file, so the packaged bytes determine them.
