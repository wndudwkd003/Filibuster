import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from filibuster import gpu_idle


IDLE = {gpu: {"utilization_pct": 0, "compute_processes": 0, "memory_mib": 24} for gpu in (0, 1)}
BUSY = {**IDLE, 1: {"utilization_pct": 0, "compute_processes": 1, "memory_mib": 2000}}


class SpareGPUIdleTests(unittest.TestCase):
    def test_other_job_or_missing_sample_resets_joint_idle_time(self):
        window = gpu_idle.IdleWindow()
        self.assertEqual(window.observe(0, IDLE), 0)
        self.assertEqual(window.observe(60, IDLE), 60)
        self.assertEqual(window.observe(120, BUSY), 0)
        self.assertEqual(window.observe(180, IDLE), 0)
        self.assertEqual(window.observe(240, IDLE), 60)
        self.assertEqual(window.observe(300, None), 0)
        self.assertEqual(window.observe(360, IDLE), 0)
        self.assertEqual(window.observe(420, IDLE), 60)
        self.assertEqual(window.observe(660, IDLE), 0)

    def test_reports_every_six_hours_and_waits_for_configured_idle_period(self):
        clock = 0
        required = 24 * 3600
        end = required + gpu_idle.SAMPLE_SECONDS
        launches = []
        running = [{"status": "running"}, {"status": "pending"}]

        def advance(seconds):
            nonlocal clock
            clock += seconds

        def launch(*args):
            launches.append(clock)
            return SimpleNamespace(pid=123, poll=lambda: None)

        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            with (patch.object(gpu_idle, "queue_snapshot", side_effect=lambda *_: (running if clock < end else [], False)),
                  patch.object(gpu_idle, "launch_spares", side_effect=launch),
                  patch.object(gpu_idle, "gpu_usage", return_value=IDLE),
                  patch.object(gpu_idle, "worker_owns_gpu", return_value=False),
                  patch.object(gpu_idle, "monotonic", side_effect=lambda: clock),
                  patch.object(gpu_idle, "sleep", side_effect=advance)):
                gpu_idle.monitor(folder, folder, "r16", {}, folder, required)
            events = [json.loads(line) for line in (folder / "gpu_idle_usage.jsonl").read_text().splitlines()]
        self.assertEqual(launches, [required])
        self.assertEqual([(event["state"], event["joint_idle_seconds"]) for event in events[:5]], [
            *(("watching", index * gpu_idle.REPORT_SECONDS) for index in range(4)), ("spares_launched", required),
        ])

    def test_spare_launcher_leaves_reports_to_the_primary_launcher(self):
        with TemporaryDirectory() as temporary, patch.object(gpu_idle.subprocess, "Popen") as spawn:
            folder = Path(temporary)
            gpu_idle.launch_spares(folder, folder, "r16", {"python": "python", "env": {}}, folder / "log")
            self.assertEqual(spawn.call_args.args[0][-3:], ["--gpus", "0,1", "--no-report"])


if __name__ == "__main__":
    unittest.main()
