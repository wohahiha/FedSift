"""The attack stage must see a closed, successful main experiment."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fedsift.commands import reproduce as experiment


class ExperimentRunnerTests(unittest.TestCase):
    def test_saved_model_verification_preserves_values_across_host_environments(self):
        expected = {"models": 70, "maximum_absolute_difference": 0.0}
        with patch.object(experiment, "runtime_check", side_effect=RuntimeError("host changed")) as runtime, \
             patch.object(experiment, "source_check", side_effect=RuntimeError("host changed")) as authorization, \
             patch.object(experiment, "verify_release_sources", return_value={"status": "PASS"}) as source, \
             patch.object(experiment, "models_check", return_value=expected) as models, \
             patch.object(experiment, "report") as report:
            experiment.verify(SimpleNamespace(models_only=True))
        runtime.assert_not_called()
        authorization.assert_not_called()
        source.assert_called_once()
        models.assert_called_once()
        self.assertEqual(report.call_args.args[1]["models"], expected)
        self.assertEqual(report.call_args.args[1]["runtime"]["mode"], "saved_model_evaluation")

    def test_full_verification_checks_runtime_before_evaluating_models(self):
        with patch.object(experiment, "runtime_check", side_effect=RuntimeError("host changed")), \
             patch.object(experiment, "source_check") as source, \
             patch.object(experiment, "models_check") as models, patch.object(experiment, "report") as report:
            with self.assertRaisesRegex(RuntimeError, "host changed"):
                experiment.verify(SimpleNamespace(models_only=False))
        source.assert_not_called()
        models.assert_not_called()
        report.assert_not_called()

    def test_replay_closes_both_main_shards_before_any_poisoning_worker(self):
        completed = set()
        closed = False
        attacked = []

        def execute(directory, script, *arguments):
            nonlocal closed
            if script == "fedsift.commands.run_experiment":
                completed.add(arguments[-1])
            elif script == "fedsift.commands.summarize_results":
                self.assertEqual(completed, {"0", "1"})
                closed = True
            elif script == "fedsift.commands.evaluate_poisoning":
                self.assertTrue(closed, "attack requires the main experiment closure")
                attacked.append(arguments[-1])

        with patch.object(experiment, "runtime_check"), patch.object(experiment, "source_check"), \
             patch.object(experiment, "new_run", return_value=Path("unused")), \
             patch.object(experiment, "execute", side_effect=execute), \
             patch.object(experiment, "summarize"), patch.object(experiment, "compare_tables", return_value=[]), \
             patch.object(experiment, "report"):
            experiment.rebuild(SimpleNamespace(command="replay"))
        self.assertEqual(attacked, ["pima", "retinopathy"])

    def test_main_training_failure_prevents_attack_and_success_report(self):
        with patch.object(experiment, "runtime_check"), patch.object(experiment, "source_check"), \
             patch.object(experiment, "new_run", return_value=Path("unused")), \
             patch.object(experiment, "execute", side_effect=RuntimeError("training failed")) as execute, \
             patch.object(experiment, "summarize") as summarize, \
             patch.object(experiment, "report") as report:
            with self.assertRaisesRegex(RuntimeError, "training failed"):
                experiment.rebuild(SimpleNamespace(command="replay"))
        self.assertEqual(execute.call_count, 1)
        summarize.assert_not_called()
        report.assert_not_called()


if __name__ == "__main__":
    unittest.main()
