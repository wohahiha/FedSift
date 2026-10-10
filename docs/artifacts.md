# Experiment artifacts

The repository groups saved results, experiment identities, and the numerical runtime by purpose. The package resources provide the corresponding algorithm configurations and data registry.

| Location | Contents |
| --- | --- |
| `artifacts/reference/final_models.json.gz` | Saved final-model states, configurations, data memberships, accounting records, and prediction outputs |
| `artifacts/reference/protocol.json` | Settings for the three-repetition, five-fold final-model evaluation |
| `artifacts/reference/benchmark/main/` | Trained models for the registered seven-method benchmark comparison |
| `artifacts/reference/benchmark/main_summary/` | Benchmark metric tables, paired comparisons, and outer predictions |
| `artifacts/reference/benchmark/selection/` | Parameter-selection decisions and execution records |
| `artifacts/reference/benchmark/followup/` | Recorded privacy, reconstruction, resource, and client attack evaluations |
| `artifacts/records/benchmark/` | Experiment identities, source manifests, path mappings, and acceptance records for that benchmark |
| `artifacts/records/environment/runtime_contract.json` | Recorded numerical process and environment settings |
| `artifacts/runtime/` | Four runtime parts, their checksums, package builds, and dependency lock |

The final-model bundle is stored directly in Git. The runtime parts, selection evidence archives, and large execution receipts use Git LFS. Fetch the full artifact set with:

```bash
git lfs install
git lfs pull
python scripts/verify_artifacts.py
```

`verify_artifacts.py` checks file sizes and SHA-256 values against `artifacts/manifest.json`. The package command `fedsift verify-source` independently checks installed source and resource files. These checks bind calculated results to their input files and implementation.

## Final model evaluation

Run the command in the [usage guide](usage.md#final-model-reconstruction) from the repository root. Its output records the rebuilt data, the evaluated model states, metric comparisons, and the coverage of each calculation. The final-model input checksums are also recorded in `src/fedsift/resources/contracts/reference_models.json`.

## Benchmark comparison

The seven-method benchmark records identify 70 model units across two datasets and five outer folds. Its configuration and its parameter-selection records belong to that comparison. The final-model evaluation uses the separately recorded protocol listed above. Each result table retains its experiment identity.

Select the included benchmark records before running its reproduction commands:

```bash
export FEDSIFT_REFERENCE_ROOT="$PWD/artifacts/reference/benchmark"
export FEDSIFT_RECORDS_ROOT="$PWD/artifacts/records"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
fedsift reproduce verify --models-only
```

The additional `reproduce` commands use the recorded runtime contract. The [reproducibility guide](reproducibility.md) explains the environment used for exact training comparisons.

## Offline numerical runtime

The runtime contains CPython 3.10.19 and the declared numerical dependencies. To install it in a chosen Linux directory:

```bash
(cd artifacts/runtime && sha256sum --check runtime_parts.sha256)
runtime_dir="$PWD/.runtime"
mkdir -p "$runtime_dir"
cat artifacts/runtime/runtime.part* | tar -xz -C "$runtime_dir"
"$runtime_dir/bin/python" -B "$runtime_dir/bin/conda-unpack"
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
"$runtime_dir/bin/python" -m fedsift check-data
```

The dependency lock and package-build records accompany the runtime parts. For an experiment replay, select its saved runtime contract and use the corresponding execution environment.
