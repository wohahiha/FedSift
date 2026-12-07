# Notice: data sources, licences and attribution

The code in this repository is released under the MIT License (see `LICENSE`). The dataset files in
`src/fedsift/resources/data/` are redistributed byte for byte under their own terms, listed below with what each
source page states. The SHA-256 of every file is in `src/fedsift/constants.py` and in `docs/data.md`.

## Pima Indians Diabetes Database

- File: `resources/data/pima.csv` (768 records, 8 attributes and the class).
- Source: OpenML dataset 37, "diabetes", version 1, <https://www.openml.org/d/37>. The variables, record order and
  labels follow this dataset.
- Licence: the OpenML record of dataset 37 gives the licence as "Public".
- Origin: the Pima Indians Diabetes Database of the UCI Machine Learning Repository; reference: J. W. Smith,
  J. E. Everhart, W. C. Dickson, W. C. Knowler and R. S. Johannes, "Using the ADAP learning algorithm to forecast the
  onset of diabetes mellitus", The Annual Symposium on Computer Application in Medical Care, p. 261, 1988.

## Diabetic Retinopathy Debrecen

- File: `resources/data/debrecen.arff` (1,151 records, 19 features and the class).
- Source: UCI Machine Learning Repository, dataset 329, <https://doi.org/10.24432/C5XP4P>.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Citation: Antal, B. & Hajdu, A. (2014). Diabetic Retinopathy Debrecen [Dataset]. UCI Machine Learning Repository.
  <https://doi.org/10.24432/C5XP4P>.

## Diabetes 130-US Hospitals for Years 1999-2008 (Clinical)

- File: `resources/data/raw/uci296_diabetes130.zip` (the UCI download; 101,766 encounters).
- Source: UCI Machine Learning Repository, dataset 296, <https://doi.org/10.24432/C5230J>.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0).
- Citation: Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). Diabetes 130-US Hospitals for Years 1999-2008
  [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5230J>. Study: B. Strack et al., "Impact of
  HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records", BioMed
  Research International, 2014.

## CDC Diabetes Health Indicators (Survey)

- File: `resources/data/raw/uci891_cdc_health_indicators.zip` (the UCI download; 253,680 respondents of the 2015
  Behavioral Risk Factor Surveillance System).
- Source: UCI Machine Learning Repository, dataset 891, <https://doi.org/10.24432/C53919>; funded by the CDC.
- Licence: the UCI page refers to the linked Kaggle dataset "Diabetes Health Indicators Dataset" (Alex Teboul,
  <https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset>), whose licence is CC0: Public
  Domain. The underlying survey data are published by the CDC.
- Citation: CDC Diabetes Health Indicators [Dataset]. (2017). UCI Machine Learning Repository.
  <https://doi.org/10.24432/C53919>.

## Derived split files (Clinical and Survey)

- Files: `resources/data/splits/clinical_cohort.json.gz` (the Clinical cohort: one encounter per patient, 69,980
  records with their labels) and `resources/data/splits/survey_membership.json.gz` (the identical-feature record
  groups of the 253,680 Survey respondents).
- Origin: derived from the two UCI files above by the code of the Uniform Sift study (MIT License). They
  carry the attribution of the dataset they are derived from.

## 2025 Behavioral Risk Factor Surveillance System

- File: `LLCP2025XPT.zip` from the CDC page "2025 BRFSS Survey Data and Documentation",
  <https://www.cdc.gov/brfss/annual_data/annual_2025.html>. The repository holds the SHA-256 of the zip archive and of
  its `LLCP2025.XPT` member; you download the file yourself and pass its path to `fedsift brfss2025 score`.
- Terms: the CDC page publishes the file as a public dataset and states no use restrictions; it is a work of the
  Centers for Disease Control and Prevention.

## Uniform Sift code

- Folder: `src/uniformsift/` (the network model, the clients, secure aggregation, the privacy helpers and the
  Clinical and Survey input readers that FedSift builds on).
- Origin: the code of Uniform Sift, released under the MIT License. Paper: C. Xu, W. Gan, C. Xu
  and Z. Qi, "Uniform Sift: Federated Diabetes Prediction with Paired-Loss Step Selection", CBP-AI Workshop at the
  IEEE International Conference on Bioinformatics and Biomedicine (BIBM), 2026.
