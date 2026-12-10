import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from filibuster.followup_runner import FollowupRunner, analysis_ready, recoverable


class FollowupLifecycleTests(unittest.TestCase):
    def test_waits_for_coordinator_and_uses_complete_analysis(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            runner = FollowupRunner(root, root, "pilot", {}, 1, root / "coordinator.pid")
            jobs = [{"status": "complete"}]
            with (patch("filibuster.followup_runner.queue_snapshot", return_value=(jobs, False)),
                  patch("filibuster.followup_runner.coordinator_alive", side_effect=[True, False]),
                  patch("filibuster.followup_runner.analysis_ready", return_value=True),
                  patch("filibuster.followup_runner.time.sleep") as sleep,
                  patch.object(runner, "command") as command):
                self.assertTrue(runner.stage("pilot", existing=True))
                sleep.assert_called_once_with(1)
                command.assert_not_called()

    def test_restarts_an_unowned_queue_once_and_stops_on_no_progress(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            runner = FollowupRunner(root, root, "pilot", {}, 1, None)
            jobs = [{"id": "job", "status": "running", "attempts": 1, "error": None}]
            with (patch("filibuster.followup_runner.queue_snapshot", return_value=(jobs, False)),
                  patch.object(runner, "command", return_value=1) as command):
                self.assertFalse(runner.stage("pilot"))
                command.assert_called_once_with("gpu", "run", "--experiment", "pilot", "--gpus", "2,3")
            state = json.loads((runner.folder / "status.json").read_text())
            self.assertEqual(state["state"], "run_blocked")

    def test_requires_final_analysis_and_bounds_retries(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "analysis").mkdir()
            (root / "review.md").touch()
            summary = root / "analysis" / "manifest.json"
            summary.write_text(json.dumps({"status": "ready", "coverage": {
                "scope": "interim", "jobs": {"complete": 1, "running": 1},
            }}))
            self.assertFalse(analysis_ready(root, 2))
            summary.write_text(json.dumps({"status": "ready", "coverage": {
                "scope": "complete", "jobs": {"complete": 2},
            }}))
            self.assertTrue(analysis_ready(root, 2))
        transient = {"status": "failed", "attempts": 1, "error": "CUDA out of memory"}
        self.assertTrue(recoverable([transient, {"status": "blocked"}]))
        self.assertFalse(recoverable([{**transient, "attempts": 2}]))
        self.assertFalse(recoverable([transient, {**transient, "error": "data checksum changed"}]))
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "logs").mkdir()
            (root / "logs" / "gpu-2-job.error.log").write_text("torch.OutOfMemoryError: CUDA out of memory")
            failed = {**transient, "id": "job", "error": "Model worker exited with status 1"}
            self.assertTrue(recoverable([failed], root))
