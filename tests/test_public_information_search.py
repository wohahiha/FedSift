"""Verify configured public step search and saved runner identities."""
import unittest
import numpy as np

from fedsift.commands.search import _registered_runner_identity
from fedsift.experiment_io import registered_study
from fedsift.experiments.public_information_study.analysis import mechanism_signature
from fedsift.experiments.public_information_study.mechanisms import line_search


class PublicStepSearchTests(unittest.TestCase):
    def test_configured_search_changes_evaluation_points(self):
        features = np.array([[1.], [1.], [-1.], [-1.]])
        labels = np.array([1, 1, 0, 1])
        results = {}
        for search in ('grid', 'bisect'):
            config = {'psg': {'line': {'search': search, 'upper': 2., 'budget': 7, 'selector': 'argmin'}}}
            alpha, receipt = line_search(np.array([0.]), np.array([2.]), features, labels, config)
            results[search] = (alpha, [point['alpha'] for point in receipt['points']])
        self.assertAlmostEqual(results['grid'][0], 2. / 3.)
        self.assertAlmostEqual(results['bisect'][0], .5625)
        self.assertNotEqual(results['grid'][1], results['bisect'][1])

    def test_analysis_preserves_search_identity(self):
        for search in ('grid', 'bisect'):
            config = {'psg': {'line': {'search': search, 'upper': 2.}}}
            self.assertEqual(mechanism_signature('L', config), (search, 1, 1, True))

    def test_saved_runner_record_is_resolved(self):
        self.assertEqual(_registered_runner_identity(), registered_study()['runner_sha256']['search'])


if __name__ == '__main__':
    unittest.main()
