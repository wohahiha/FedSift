"""test_resources: the packaged resources and the data-folder resolution.

Pass conditions:
  hashes     every file under src/fedsift/resources has the SHA-256 recorded in constants.RESOURCE_SHA256, and every
             recorded file exists (the six dataset files, the design file, the rosters, the common initial
             parameters and the two PRV noise tables); the dataset files' entries equal constants.INPUT_SHA256
  payloads   the rosters, the common initial parameters and the PRV tables load through their own readers (each checks
             its payload SHA-256), and the design file loads through seeds.design_checked
  folder     package_files.data_dir gives the --data-dir value first, then $FEDSIFT_DATA_DIR, then the packaged
             resources/data; every loader reads its files from the resolved folder
Only file bytes are hashed; no record is parsed.
"""


import hashlib
import os
import unittest
from pathlib import Path


from fedsift import constants as K
from fedsift.data import common


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class PackagedFiles(unittest.TestCase):
    def test_every_resource_matches_its_hash(self):
        found = {p.relative_to(common.RESOURCES).as_posix(): p for p in common.RESOURCES.rglob("*")
                 if p.is_file() and "__pycache__" not in p.parts}
        self.assertEqual(sorted(found), sorted(K.RESOURCE_SHA256))
        for name, path in sorted(found.items()):
            with self.subTest(file=name):
                self.assertEqual(sha256_file(path), K.RESOURCE_SHA256[name])

    def test_dataset_files(self):
        data = {Path(name).name: digest for name, digest in K.RESOURCE_SHA256.items() if name.startswith("data/")}
        self.assertEqual(data, K.INPUT_SHA256)
        folder = common.RESOURCES / "data"
        for name in ("raw/uci296_diabetes130.zip", "raw/uci891_cdc_health_indicators.zip",
                     "splits/clinical_cohort.json.gz", "splits/survey_membership.json.gz", "pima.csv",
                     "debrecen.arff"):
            with self.subTest(file=name):
                self.assertEqual(common.require_sha256(folder / name, K.INPUT_SHA256[Path(name).name]),
                                 K.INPUT_SHA256[Path(name).name])

    def test_payloads(self):
        from fedsift import public_reference as R, search as SE, seeds as SS
        from fedsift.accounting import prv_tables as PT
        rosters = SE.load_rosters()
        self.assertEqual(sorted(rosters["rosters"]), ["debrecen", "pima"])
        self.assertEqual(sorted(R.load_common_initial()["vectors"]), ["debrecen", "pima"])
        for ds in PT.DATASETS:
            self.assertEqual(PT.load_table(ds)["dataset"], ds)
        design = SS.design_checked()
        self.assertEqual(sorted(design["datasets"]), sorted(common.DATASETS))
        self.assertEqual(hashlib.sha256(SS.DESIGN_FILE.read_bytes()).hexdigest(), K.DESIGN_SHA256)

    def test_altered_file_refused(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pima.csv"
            path.write_bytes((common.RESOURCES / "data" / "pima.csv").read_bytes() + b"\n")
            with self.assertRaises(common.DataIdentityError):
                common.require_sha256(path, K.INPUT_SHA256["pima.csv"])


class DataFolder(unittest.TestCase):
    def setUp(self):
        self.saved = os.environ.pop(common.DATA_DIR_ENV, None)

    def tearDown(self):
        os.environ.pop(common.DATA_DIR_ENV, None)
        if self.saved is not None:
            os.environ[common.DATA_DIR_ENV] = self.saved

    def test_order(self):
        self.assertEqual(common.data_dir(), common.RESOURCES / "data")
        os.environ[common.DATA_DIR_ENV] = "from-environment"
        self.assertEqual(common.data_dir(), Path("from-environment"))
        self.assertEqual(common.data_dir("from-option"), Path("from-option"))

    def test_loaders_read_the_resolved_folder(self):
        from fedsift.data import clinical, debrecen, pima, survey
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            os.environ[common.DATA_DIR_ENV] = tmp
            for module in (pima, debrecen, clinical, survey):
                with self.subTest(module=module.__name__):
                    with self.assertRaises(FileNotFoundError):
                        module.load()

