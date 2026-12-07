"""Datasets, consent, partitions and the 2025 survey (paper Section 5.1).

Modules:
  common      data folder (data_dir), input hash checks, the record container, hashing helpers, keys and the
              exact-feature group id
  consent     which record groups consent to public use under each consent scenario (random consent B0,
              label-dependent consent B1+ and B1-, covariate-dependent consent B2, one client's consent removed B3),
              the V_ctrl / V_sel split and the consent table
  clinical    Clinical records (UCI 296): UniformSift's bounded encoding, one group per patient
  survey      Survey records (UCI 891): UniformSift's bounded encoding, identical-feature groups;
              the 21-feature encoder that the 2025 survey scorer reuses
  pima        Pima records (pima.csv), exact-feature groups
  debrecen    Debrecen records (debrecen.arff), exact-feature groups
  partitions  the evaluation partitions seeded from the seed root (5 folds on Clinical and Survey, 3 x 5 with the
              label-skew client split on Pima and Debrecen)
  assemble    client arrays (private records), V_ctrl, V_sel and test arrays for one partition and consent scenario
  xport       SAS XPORT version 5 reader and writer
  brfss2025   2025 BRFSS table builder and model scoring
"""

__all__ = ["common", "consent", "clinical", "survey", "pima", "debrecen", "partitions", "assemble", "xport",
           "brfss2025"]
