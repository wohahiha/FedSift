# Reproducing the evaluation

The paper's results come from one seed root (`constants.EVALUATION_SEED_ROOT`), the packaged dataset files and the
packaged evaluation design (`resources/design.json`). Every block, fold, public-record draw, client partition, noise
stream and bootstrap is derived from these inputs, so the commands below recompute the published numbers.

## Setup

```
git clone https://github.com/wohahiha/FedSift.git
cd FedSift
python -m pip install -e ".[test]"
fedsift check-data
```

Tested configuration: Python 3.13, numpy 2.2.6, scipy 1.15.2, one BLAS thread per process (the `fedsift` command
sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` and `NUMEXPR_NUM_THREADS` to 1 for every command it
runs). Every command reads the dataset files from `--data-dir`, else from the folder named by `FEDSIFT_DATA_DIR`, else
from the packaged files.

## Campaigns and run tags

The evaluation is divided into campaigns. A campaign covers one dataset, one experiment and one budget, and its run tag
names all three. Run tags begin with the fixed label of the evaluation's random streams (`constants.SEED_ROOT`).
`fedsift tags --dataset D` prints the run tags of dataset D in the order they are run:

| Campaign kind | What it trains |
|---|---|
| `b0` | FedSift and the four comparison methods with public records drawn at random, at ε = 4, 8 and 12 |
| `controls` | the full-step control and minimum-public-loss selection |
| `reference` | non-private FedAvg, once per block |
| `curvfull` | the full step with curvature transformation (Pima, Debrecen) |
| `ablations` | FedSift with one mechanism switched off, and the further ablations of Survey, Pima and Debrecen |
| `scenario`, `scenario_reference` | the four consent scenarios: label-dependent consent with odds ratio 2 (`b1p`) or 0.5 (`b1m`), covariate-dependent consent (`b2`), one client's consent removed (`b3`) |
| `attack`, `attack_reference` | label flipping and sign attacks at each of the five client positions |

All campaigns of a run live under one folder, `--root`, one subfolder per run tag. A campaign that builds on another
one (for example the attack campaigns on the `b0` target models) is planned after that campaign has finished; the
order of `fedsift tags` meets every such need, and `fedsift plan` names the missing campaign when one is planned early.

## Step 1: server learning rates on Clinical and Survey

On Clinical and Survey each method chooses its server learning rate from a grid by calibration runs on the control set
(paper Section 4.5). When at least half of a method's calibration runs choose a rate at the edge of the grid and that rate
scores clearly better than its neighbour, the next round extends the grid beyond that edge; a budget has at most two
such further rounds. For each dataset in {clinical, survey} and each ε in {4, 8, 12}:

```
fedsift rate-grid --root runs --dataset clinical --epsilon 8 --rate-grid-report reports/*.json
#   prints the state of the budget; while it is open, next_round.run_tag names the next round's campaign
fedsift plan --root runs --run-tag ROUND_TAG --rate-grid-report reports/*.json
fedsift calibrations --root runs --run-tag ROUND_TAG --rate-grid-report reports/*.json \
    --fit fedsift.fits:fit --calibration fedsift.fits:calibration --workers 8
fedsift rate-report --campaign runs/ROUND_TAG --out reports/ROUND_TAG.json
```

In the first round no report exists yet, so the `--rate-grid-report` option is left out. Repeat until
`fedsift rate-grid` reports the budget as final. Each report file is the canonical JSON of its report, so
its SHA-256 identifies it; pass every report with `--rate-grid-report` to every later command.

## Step 2: plan, run and collect every campaign

```
for TAG in $(fedsift tags --dataset pima); do
    fedsift plan    --root runs --run-tag "$TAG" --rate-grid-report reports/*.json
    fedsift run     --root runs --run-tag "$TAG" --rate-grid-report reports/*.json \
        --fit fedsift.fits:fit --calibration fedsift.fits:calibration --workers 8
    fedsift collect --root runs --run-tag "$TAG" --rate-grid-report reports/*.json
done
```

and the same for `debrecen`, `clinical` and `survey`. Run Step 1 first when the loop covers Clinical or Survey; for
Pima and Debrecen alone, leave out `--rate-grid-report`.

- `plan` writes `runs/TAG/CAMPAIGN_MANIFEST.json`: every task of the campaign with its seeds and candidate settings.
- `run` executes the tasks with `--workers` processes. Each task writes its record and arrays under `runs/TAG/run/`
  (`results/`, `failures/`, `task_status/`); a task that has started is never repeated, and a task that fails is
  recorded and scored as a failed run (paper Section 5.2). Admission of new tasks pauses while free memory is below
  `--memory-pause-gib` (3 GiB).
- `collect` writes `runs/TAG/COMPLETION_REPORT.json` with the state of every task.

## Step 3: extraction and analysis

```
CAMPAIGNS=$(for d in clinical survey pima debrecen; do fedsift tags --dataset $d; done | sed 's|^|runs/|')
fedsift extract --campaign $CAMPAIGNS --out-rows rows.csv --dataset-dir datasets
fedsift analyze --rows rows.csv --dataset-dir datasets --out analysis
```

`extract` writes one row per final model (`rows.csv`) and, per dataset, the labels, record groups and outer folds the
analysis resamples (`datasets/`). It checks every record's array hashes and recomputes each fold's log loss from the
stored predictions. `analyze` writes `results.json`, `contrasts.csv`, `failures.csv` and `blocks.csv`: the block means
of every metric, the paired tests with Holm correction, the record-group bootstrap intervals, the ablation and control
comparisons and the consent-scenario bounds. Two runs on the same inputs write identical bytes.

## Step 4: attacks

```
TARGETS=$(echo "$CAMPAIGNS" | grep -v scenario | grep -E -- '-(b0|controls)-eps[0-9]+$|-[a-z]+-reference$')
ATTACKS=$(echo "$CAMPAIGNS" | grep -E -- '-attack-eps[0-9]+$|-attack_reference$')
fedsift attack-reads --targets $TARGETS --attacks $ATTACKS --out attack_reads
fedsift analyze-attacks --reads attack_reads --targets $TARGETS --attacks $ATTACKS --out attack_analysis
```

The target models are the final models of the `b0`, `controls` and `reference` campaigns. `attack-reads` runs both membership inference attacks on every target model and, on Pima and Debrecen, the attribute
reconstruction; it trains no model. `analyze-attacks` pools the scores per method and budget with bootstrap intervals
and compares the loss increases under label flipping and sign attacks (paper Sections 5.3, 6.3 and 6.4).

## Step 5: the 2025 BRFSS check

Download `LLCP2025XPT.zip` from the CDC's 2025 BRFSS page
(<https://www.cdc.gov/brfss/annual_data/annual_2025.html>), then:

```
fedsift check-data --brfss2025 LLCP2025XPT.zip
fedsift brfss2025 score   --rows rows.csv --zip LLCP2025XPT.zip --out brfss2025_scored
fedsift brfss2025 analyze --rows rows.csv --scored brfss2025_scored --out brfss2025_analysis
```

`score` checks the archive and its `LLCP2025.XPT` member against their recorded SHA-256, rebuilds the 21 predictors
of the 201,093 complete-case respondents and scores every Survey model with its own preprocessing and threshold.
`analyze` applies the paper's decision rule to the 12 comparisons on the 2025 survey.

## Run times

Measured with one BLAS thread per process:

| Unit | Time |
|---|---|
| Consent table built from the draw at load time (desktop PC) | Pima 0.0 s, Debrecen 0.1 s, Clinical 32 s, Survey 94 s |
| One Pima or Debrecen final model, including its 48-candidate search over 3 inner folds (desktop PC) | about 2 minutes |
| One non-private FedAvg model on Pima, including its search (desktop PC) | about 11 s |
| One malicious-client fit of a logistic-regression model (desktop PC) | about 1 s |
| One Clinical task (workstation that ran the evaluation) | about 13 s per learning-rate calibration run, about 5 s per search or final fit |
| One Survey task (same workstation) | about 16 s per learning-rate calibration run, about 6 s per search or final fit |

The inner search dominates the Pima and Debrecen campaigns, so their run time grows with the number of blocks
(90 on Pima and 15 on Debrecen, with 15 outer splits each) and falls in proportion to `--workers`.
