"""test_configuration: the configuration schema, the sixteen arms and the validator.

Pass conditions:
  * every configuration has the schema 'fedsift-config', the descriptive sections and no other top-level field;
  * every arm builds and validates on each dataset it runs on and is refused on every other dataset; the protocol's
    arms are exactly the configuration's arms, and each arm has a keyed-noise owner;
  * the curvature transformation uses eigenvectors up to dimension 512 and the diagonal above it (Clinical);
  * each single-section ablation of FedSift differs from FedSift only in that section, and the comparators run with
    every FedSift server mechanism off;
  * the search view of every arm validates, with the noise schedule and the screen off;
  * each validator check rejects a configuration that breaks it, and ConfigError lists every problem;
  * resolved=True rejects a configuration whose searched values are still open;
  * the configuration hash does not depend on int-versus-float spelling and changes with any value.
"""


import copy
import unittest


from fedsift import config as C, constants as K, protocol as P

DATASETS = tuple(C.DATASETS)


def problems(config, resolved=False):
    try:
        C.validate(config, resolved=resolved)
    except C.ConfigError as error:
        return error.problems
    return []


def changed_sections(a, b):
    return {s for s in C.SECTIONS if a[s] != b[s]} | {k for k in C.FIELDS["_top"] if a[k] != b[k]}


class Configuration(unittest.TestCase):
    def test_structure(self):
        config = C.arm_config("clinical", "fedsift")
        self.assertEqual(config["schema"], "fedsift-config")
        self.assertEqual(set(config), set(C.FIELDS["_top"]) | set(C.SECTIONS))
        for section in ("preprocessing", "record_clipping", "noise_schedule", "accounting", "public_initialization",
                        "server_moments", "short_memory_direction", "curvature_transformation",
                        "loss_difference_screening", "uniformsift_step_rule", "configuration_search",
                        "threshold_selection", "output_selection", "consent", "calibration"):
            self.assertIn(section, C.SECTIONS)
        broken = copy.deepcopy(config)
        broken["unknown_section"] = {}
        self.assertIn("unknown top-level field 'unknown_section'", problems(broken))

    def test_every_arm_on_its_datasets(self):
        self.assertEqual(set(C.ARMS), set(K.NOISE_OWNER))
        protocol_arms = {a for d in P.DATASETS for a in P.evaluation_arms(d)}
        self.assertEqual(protocol_arms, set(C.ARMS))
        for arm in C.ARMS:
            for dataset in DATASETS:
                if dataset in C.arm_datasets(arm):
                    config = C.arm_config(dataset, arm)
                    self.assertEqual(config["arm"], arm)
                    self.assertEqual(config["dataset"], dataset)
                    self.assertIn(arm, P.evaluation_arms(dataset))
                else:
                    with self.assertRaises(C.ConfigError):
                        C.arm_config(dataset, arm)

    def test_curvature_mode(self):
        self.assertEqual(C.curvature_mode(C.EIGEN_CURVATURE_MAX_DIMENSION), "eigen")
        self.assertEqual(C.curvature_mode(C.EIGEN_CURVATURE_MAX_DIMENSION + 1), "diag")
        modes = {d: C.arm_config(d, "fedsift")["curvature_transformation"]["mode"] for d in DATASETS}
        self.assertEqual(modes, {"clinical": "diag", "survey": "eigen", "pima": "eigen", "debrecen": "eigen"})

    def test_ablations_change_one_section(self):
        for section, arm in C.ABLATION_BY_SECTION.items():
            for dataset in C.arm_datasets(arm):
                full, ablated = C.arm_config(dataset, "fedsift"), C.arm_config(dataset, arm)
                changed = changed_sections(full, ablated) - {"arm"}
                if arm == "fedsift-no-gradient-scaling":
                    # two of the four Survey search settings switch the scaling on; the ablation holds it off with clip norm 8
                    self.assertLessEqual(changed, {section, "record_clipping"})
                    self.assertFalse(ablated[section]["on"])
                    self.assertEqual(ablated["record_clipping"]["clip_norm"], C.GRADIENT_SCALING_CLIP_NORM)
                else:
                    self.assertEqual(changed, {section}, f"{arm} on {dataset}")
        for dataset in C.arm_datasets("fedsift-no-init-no-curvature"):
            changed = changed_sections(C.arm_config(dataset, "fedsift"),
                                       C.arm_config(dataset, "fedsift-no-init-no-curvature")) - {"arm"}
            self.assertEqual(changed, {"public_initialization", "curvature_transformation"})
        self.assertEqual(C.output_rule(C.arm_config("survey", "fedsift")), "ctrl_min")
        self.assertEqual(C.output_rule(C.arm_config("survey", "fedsift-no-output-selection")), "ema")

    def test_comparators_hold_no_fedsift_mechanism(self):
        for arm in C.COMPARATOR_ARMS:
            for dataset in C.arm_datasets(arm):
                config = C.arm_config(dataset, arm)
                for section in C.FEDSIFT_SERVER_SECTIONS:
                    if arm == "full-step-curvature" and section == "curvature_transformation":
                        self.assertTrue(config[section]["on"])
                        continue
                    self.assertFalse(config[section]["on"], f"{arm} {dataset} {section}")
                self.assertEqual(config["loss_difference_screening"]["on"], arm == "min-public-loss-control")
                if arm in C.NATIVE_ARMS:
                    self.assertFalse(config["public_initialization"]["on"])
                    self.assertFalse(config["noise_schedule"]["on"])
        fedavg = C.arm_config("pima", "fedavg")
        self.assertFalse(fedavg["record_clipping"]["private"])
        self.assertIsNone(fedavg["accounting"]["epsilon"])

    def test_search_view_every_arm(self):
        for arm in C.ARMS:
            for dataset in C.arm_datasets(arm):
                view = C.for_stage(C.arm_config(dataset, arm), K.SEARCH_STAGE)
                self.assertEqual(view["stage"], "search")
                self.assertFalse(view["noise_schedule"]["on"])
                self.assertFalse(view["loss_difference_screening"]["on"])
                self.assertEqual(view["rounds"], view["configuration_search"]["search_rounds"])

    def test_validator_rejections(self):
        base = C.arm_config("clinical", "fedsift")
        lr = C.arm_config("pima", "fedsift")
        cases = [("record_clipping", "noise_source", "scoped", base),
                 ("server_moments", "arithmetic", "proposal", base),
                 ("uniformsift_step_rule", "on", True, base),
                 ("server_moments", "arithmetic", "direct", lr),
                 ("model", "kind", "lr", base)]
        for section, field, value, start in cases:
            broken = copy.deepcopy(start)
            broken[section][field] = value
            self.assertTrue(problems(broken), f"{section}.{field} = {value!r}")
        both = copy.deepcopy(base)
        both["record_clipping"]["noise_source"] = "scoped"
        both["server_moments"]["arithmetic"] = "proposal"
        self.assertGreaterEqual(len(problems(both)), 2)

    def test_resolved(self):
        config = C.arm_config("pima", "fedsift")
        self.assertEqual(problems(config), [])
        open_values = problems(config, resolved=True)
        self.assertTrue(any("record_clipping.clip_norm is unresolved" in p for p in open_values))

    def test_config_hash(self):
        config = C.arm_config("survey", "fedsift")
        h = C.config_sha256(config)
        spelled = copy.deepcopy(config)
        spelled["accounting"]["epsilon"] = 8
        self.assertEqual(C.config_sha256(spelled), h)
        other = copy.deepcopy(config)
        other["output_selection"]["coefficient"] = 0.91
        self.assertNotEqual(C.config_sha256(other), h)

