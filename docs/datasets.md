# Benchmark datasets

| Dataset | Task | Records | Predictors | Source |
| --- | --- | ---: | ---: | --- |
| Pima | Diabetes classification | 768 | 8 | [OpenML 37](https://www.openml.org/d/37) |
| Debrecen | Retinopathy classification | 1151 | 19 | [UCI 329](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen) |

The package includes `resources/datasets/pima.csv` and `resources/datasets/debrecen.arff`. The registry records source identities, checksums, targets and predictors. Loading checks file bytes, record counts, label counts and feature order. The Pima CSV matches the ordered numeric rows and labels of its OpenML source. The Debrecen ARFF matches the registered UCI archive member.

OpenML dataset 37 declares its license as Public in its [source metadata](https://www.openml.org/api/v1/json/data/37). UCI dataset 329 uses [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); its dataset citation is Antal, B. and Hajdu, A. (2014), *Diabetic Retinopathy Debrecen*, UCI Machine Learning Repository, [doi:10.24432/C5XP4P](https://doi.org/10.24432/C5XP4P). The packaged files preserve their registered numeric values and labels. Source metadata URLs and archive checksums are retained in `dataset_registry.py`. These data licenses accompany the code's separate MIT license.
