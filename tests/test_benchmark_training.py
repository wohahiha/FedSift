"""Check the shared reference kernel, public controls and binary evaluation."""
import copy
import json
import math
import unittest
import numpy as np
import torch
from numpy.testing import assert_allclose
from scipy.special import expit
from sklearn import metrics as sk
from fedsift.paths import RESOURCE_ROOT
from fedsift.baseline_math import fedadam_init_like, fedadam_server_step, fedyogi_init_like, fedyogi_server_step
from fedsift.control_rule import ControlDecisionScope, ControlEvidenceBinding, decide_fedsift, decide_public_argmin
from fedsift.dp_kernel import privatize_per_record_gradients
from fedsift.benchmark_metrics import binary_inputs, metrics, sensitivity_threshold
from fedsift.reference_training import online_step, per_record_gradient, private_client_update, server_update
from fedsift.candidate_space import DEFAULT_DESIGN_SEED, _build_method_roster

PROTOCOL = json.loads((RESOURCE_ROOT / 'configs/training.json').read_text())
REFERENCE_METHOD_ID = 'fedsift'
ROSTERS = {method:_build_method_roster(method, 24, DEFAULT_DESIGN_SEED)['candidates']
           for method in ('dp_fedadam','dp_fedyogi','fedsift','public_argmin_time_dpfedadam')}
ROSTERS['scheduled_loss_selection'] = ROSTERS['public_argmin_time_dpfedadam']
ROSTERS['uniform_loss_selection'] = copy.deepcopy(ROSTERS['public_argmin_time_dpfedadam'])
for candidate in ROSTERS['uniform_loss_selection']:
    candidate['parameters']['privacy_schedule'] = {'kind':'uniform'}

class NumericalTests(unittest.TestCase):
    def test_metrics_against_sklearn_with_ties(self):
        rng = np.random.default_rng(19)
        for count in (20, 101, 768):
            y = rng.integers(0, 2, count)
            for p in (rng.uniform(.01, .99, count), rng.integers(0, 11, count) / 10):
                result = metrics(y, p, .35)
                assert_allclose(result['log_loss'], sk.log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), atol=1e-14)
                assert_allclose(result['average_precision'], sk.average_precision_score(y, p), atol=1e-14)
                assert_allclose(result['auroc'], sk.roc_auc_score(y, p), atol=1e-14)
                assert_allclose(result['f1'], sk.f1_score(y, p >= .35), atol=1e-14)

    def test_binary_boundary_rejects_nonbinary_labels(self):
        for labels in ([0, .9, 1], [0, 2, 1], [0, 0, 0]):
            with self.assertRaises(ValueError):
                binary_inputs(labels, [.2, .4, .8])

    def test_gradient_against_finite_difference_and_autograd(self):
        rng = np.random.default_rng(7)
        x = np.column_stack((rng.normal(size=(20, 4)), np.ones(20)))
        y, w = rng.integers(0, 2, 20), rng.normal(size=5)
        analytic = per_record_gradient(x, y, w)
        wt = torch.tensor(w, requires_grad=True)
        for row in range(20):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                torch.tensor(x[row]) @ wt, torch.tensor(float(y[row])))
            assert_allclose(torch.autograd.grad(loss, wt)[0].numpy(), analytic[row], atol=1e-14)
        def objective(parameters):
            z = x @ parameters
            return np.mean(np.logaddexp(0, z) - y * z)
        for index in range(5):
            step = np.eye(5)[index] * 1e-6
            derivative = (objective(w + step) - objective(w - step)) / 2e-6
            assert_allclose(derivative, analytic[:, index].mean(), atol=1e-9)

    def test_private_kernel_matches_core(self):
        rng = np.random.default_rng(23)
        x, y, w, noise = rng.normal(size=(40, 7)), rng.integers(0, 2, 40), rng.normal(size=7), rng.normal(size=7)
        gradients = per_record_gradient(x, y, w)
        expected = privatize_per_record_gradients(
            {'weight': torch.tensor(gradients)}, {'weight': torch.tensor(noise)},
            clip_norm=1.0, fixed_normalization=40)['weight'].numpy()
        actual, _ = private_client_update(x, y, w, 40, .03, 1.0, noise)
        assert_allclose(actual, -.03 * expected, atol=1e-14)

    def test_adaptive_servers_match_core_over_multiple_steps(self):
        rng = np.random.default_rng(33)
        for family, initialize, update in (
                ('dp_fedadam', fedadam_init_like, fedadam_server_step),
                ('dp_fedyogi', fedyogi_init_like, fedyogi_server_step)):
            w = rng.normal(size=8)
            core_w = {'w': torch.tensor(w)}
            state = initialize(core_w, .001)
            first, second = np.zeros_like(w), np.full_like(w, 1e-6)
            for _ in range(50):
                delta = rng.normal(size=8) * .01
                backend = {**ROSTERS[family][0]['parameters']['backend'], 'server_learning_rate': .03}
                w, first, second = server_update(w, delta, first, second, backend)
                core_w, state = update(core_w, {'w': torch.tensor(delta)}, state,
                                       beta1=.9, beta2=.99, server_learning_rate=.03, tau=.001)
                assert_allclose(w, core_w['w'].numpy(), atol=1e-13)
                assert_allclose(second, state.v['w'].numpy(), atol=1e-15)

    def test_online_controls_follow_supported_and_mean_definitions(self):
        rng = np.random.default_rng(99)
        scope = ControlDecisionScope('conference', 'synthetic', 0, 0, 1, 'registered', 5, 1)
        binding = ControlEvidenceBinding(*[str(index) * 64 for index in range(1, 7)])
        for _ in range(40):
            x, y, w, proposed = rng.normal(size=(40, 4)), rng.integers(0, 2, 40), rng.normal(size=5), rng.normal(size=5)
            augmented = np.column_stack((x, np.ones(len(x))))
            control = {'features': x.tolist(), 'labels': y.tolist(), 'row_ids': list(range(len(y)))}
            losses = []
            for alpha in PROTOCOL['step_candidates']:
                p = np.clip(expit(augmented @ (w + alpha * (proposed - w))), 1e-7, 1 - 1e-7)
                losses.append(np.array([-math.log(v) if label else -math.log1p(-v) for v, label in zip(p, y)]))
            for method in (REFERENCE_METHOD_ID, 'scheduled_loss_selection'):
                config = copy.deepcopy(ROSTERS[method][0]['parameters'])
                if 'sift' in config:
                    config['sift']['minimum_control_improvement'] = .005
                alpha, receipt = online_step(w, proposed, control, config, scope, binding)
                table = []
                for step, values in zip(PROTOCOL['step_candidates'], losses):
                    difference = losses[-1] - values
                    gain = math.fsum(difference) / len(y)
                    se = math.sqrt(math.fsum((difference - gain)**2) / (len(y) * (len(y) - 1)))
                    if method == 'scheduled_loss_selection' or (step != 1 and gain > .005 and gain - config['sift']['safety_margin_z'] * se > 0):
                        table.append((math.fsum(values) / len(y), -step))
                expected = -min(table)[1] if table else 1.0
                self.assertEqual(alpha, expected)
                self.assertFalse(receipt['outer_test_consumed'])
        config = ROSTERS['uniform_loss_selection'][0]['parameters']
        alpha, _ = online_step(w, w, control, config, scope, binding)
        self.assertEqual(alpha, 1.0)

    def test_threshold_boundary_and_fallback(self):
        y = np.r_[np.ones(20), np.zeros(20)]
        p = np.r_[np.full(17, .6), np.full(3, .15), np.full(20, .4)]
        chosen = sensitivity_threshold(y, p)
        self.assertEqual(chosen['threshold'], .6)
        self.assertTrue(chosen['feasible'])
        fallback = sensitivity_threshold(y, np.full(40, .01))
        self.assertFalse(fallback['feasible'])
        self.assertEqual(fallback['threshold'], .9)

if __name__ == "__main__":
    unittest.main()
