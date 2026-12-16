"""Dashboard BetterBench admission and results without running an engine or measurement."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from benchmark_runner import engine_port
from benchmarks import Benchmarks, scheduler_script
from dashboard import Dashboard
from user_data import load_json, store_json

JOB = "1208-191700-1234-dashboard-betterbench"
SCHEDULER = """from pathlib import Path
import json
import sys

operation, *args = sys.argv[1:]
directory = Path.cwd()
if operation == "submit":
    opts = args[:args.index("--")]
    if opts[opts.index("--cls") + 1] != "M" or "--hold" not in opts:
        raise SystemExit("measurement must be held")
    directory.joinpath("submitted.json").write_text(json.dumps(args), encoding="utf-8")
    directory.joinpath("job-state").write_text("held", encoding="utf-8")
    print("1208-191700-1234-dashboard-betterbench (held until the manager approves)")
elif operation == "show":
    print(json.dumps({"id": args[0], "state": directory.joinpath("job-state").read_text(encoding="utf-8")}))
    print("--- log tail ---")
elif operation == "cancel":
    directory.joinpath("job-state").write_text("cancelled", encoding="utf-8")
else:
    raise SystemExit(f"unexpected scheduler operation: {operation}")
"""


class BenchmarksTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="dashboard betterbench é ")
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.win = Path(__file__).resolve().parents[1]
        self.model = self.root / "owned model.rad"
        self.model.write_bytes(b"fixture only")
        self.scheduler = self.root / "redsched.py"
        self.scheduler.write_text(SCHEDULER, encoding="utf-8")
        options = SimpleNamespace(user_dir=self.root / "user", state_dir=self.root / "state", port=8322,
                                  engine_port=8300, model_dir=[], observe=None, exe=None, goose=None)
        self.app = Dashboard(options)
        self.addCleanup(patch.stopall)
        patch.dict(os.environ, {"BRILLIANCE_DASHBOARD_SCHEDULER": str(self.scheduler),
                                "BRILLIANCE_DASHBOARD_RED_SCHEDULER": "",
                                "BRILLIANCE_BETTERBENCH_PYTHON": sys.executable}).start()
        self.body = {"profile": "minicpm5-2b-1card", "model_path": str(self.model), "buses": "6",
                     "quick": True, "phases": ["decode"], "ram": 8, "estimate": 4.5}

    def test_submit_held_restore_and_cancel(self):
        response = self.app.queue_benchmark(self.body)
        self.assertEqual((response["job"], response["phase"]), (JOB, "held"))
        folder = self.app.benchmarks.directory(response["id"])
        args = json.loads((folder / "submitted.json").read_bytes())
        self.assertEqual(args[args.index("--buses") + 1], "6")
        self.assertEqual(args[args.index("--ram") + 1], "8")
        self.assertEqual(args[args.index("--est") + 1], "4.5")
        self.assertTrue(args[-2].endswith("benchmark_runner.py"))
        self.assertNotIn("approve", args)
        with self.assertRaisesRegex(ValueError, "current BetterBench"):
            self.app.queue_benchmark(self.body)
        restored = Benchmarks(self.app, self.win)
        waiting = restored.listing()["runs"][0]
        self.assertEqual(waiting["message"], "Waiting for manager approval.")
        self.assertTrue(waiting["can_cancel"])
        self.assertNotIn("betterbench_python", waiting)
        restored.cancel(response["id"])
        self.assertEqual(restored.listing()["runs"][0]["phase"], "cancelled")
        self.assertFalse(restored.active())

    def test_configured_scheduler_is_required_and_job_needs_its_assignment(self):
        os.environ["BRILLIANCE_DASHBOARD_SCHEDULER"] = str(self.root / "missing.py")
        with self.assertRaisesRegex(ValueError, "local scheduler is unavailable"):
            scheduler_script()
        os.environ["BRILLIANCE_DASHBOARD_SCHEDULER"] = str(self.scheduler)
        with self.assertRaisesRegex(ValueError, "runs on 1 GPU"):
            self.app.queue_benchmark({**self.body, "buses": "6,32"})
        result = self.app.queue_benchmark(self.body)
        folder = self.app.benchmarks.directory(result["id"])
        config = load_json(folder / "run.json", {})
        with patch.dict(os.environ, {"RED_SCHED_JOB": "other-job", "RED_SCHED_BUSES": "6"}):
            with self.assertRaisesRegex(ValueError, "admitted"):
                engine_port(config, folder)
        with patch.dict(os.environ, {"RED_SCHED_JOB": JOB, "RED_SCHED_BUSES": "6", "RED_SCHED_PORT": "8011"}):
            self.assertEqual(engine_port(config, folder), 8011)

    def test_unconfigured_scheduler_uses_direct_path_and_ignores_legacy_setting(self):
        os.environ.pop("BRILLIANCE_DASHBOARD_SCHEDULER")
        self.assertIsNone(scheduler_script())
        self.assertGreater(engine_port({"scheduler": None}, self.root), 0)
        os.environ["BRILLIANCE_DASHBOARD_RED_SCHEDULER"] = str(self.scheduler)
        self.assertIsNone(scheduler_script())

    def test_waiting_model_guard_and_completed_results(self):
        response = self.app.queue_benchmark(self.body)
        run_id = response["id"]
        folder = self.app.benchmarks.directory(run_id)
        with self.assertRaisesRegex(ValueError, "before loading a model"):
            self.app.start(self.body)
        store_json(folder / "status.json", {"schema": 1, "phase": "done", "model": "exact-id"})
        store_json(folder / "summary.json", {"schema": 1, "decode": [{"category": "fixture", "decode_med": 23}]})
        self.assertEqual(self.app.benchmarks.result(run_id)["decode"][0]["decode_med"], 23)
        self.assertFalse(self.app.benchmarks.active())
        with self.assertRaisesRegex(ValueError, "Choose a BetterBench run"):
            self.app.benchmarks.directory("../outside")


FAKE_CLI = """import json, sys
from pathlib import Path

def main(argv):
    out = Path(argv[argv.index("--out") + 1])
    out.write_text(json.dumps({"betterbench_version": "fixture", "env": {"cpu": {"model": "Fixture CPU", "logical_cpus": 8},
                                                                       "memory_bytes": 2 ** 34}}), encoding="utf-8")
"""
FAKE_REPORT = """def single_rows(results):
    return [{"category": "fixture", "runs": 1, "decode_med": 23.0}]

def prefill_rows(results):
    return []

def concurrency_rows(results):
    return []

def combined_score(results, single):
    return {"decode": 23.0, "ttft_p50": float("nan")}
"""
FAKE_HARDWARE = """
def hardware_summary(env):
    cpu = env.get("cpu") or {}
    return {"CPU": cpu.get("model", ""), "GPU": "", "Memory": "%d GiB" % (env["memory_bytes"] // 2 ** 30)}
"""


class BenchmarkSummaryTests(unittest.TestCase):
    """benchmark_cli.py's summary.json against the installed BetterBench's report API."""

    def summary(self, report):
        with tempfile.TemporaryDirectory(prefix="betterbench summary é ") as scratch:
            root = Path(scratch)
            package = root / "site" / "betterbench"
            package.mkdir(parents=True)
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "cli.py").write_text(FAKE_CLI, encoding="utf-8")
            (package / "report.py").write_text(report, encoding="utf-8")
            out = root / "results.json"
            cli = Path(__file__).resolve().parents[1] / "dashboard" / "benchmark_cli.py"
            subprocess.run([sys.executable, "-B", str(cli), str(out), "run", "--out", str(out)], check=True,
                           env={**os.environ, "PYTHONPATH": str(root / "site")}, stdin=subprocess.DEVNULL,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return json.loads((root / "summary.json").read_text(encoding="utf-8"))

    def test_hardware_line_from_betterbench_26_12(self):
        summary = self.summary(FAKE_REPORT + FAKE_HARDWARE)
        self.assertEqual(summary["schema"], 1)
        self.assertEqual(summary["hardware"], {"CPU": "Fixture CPU", "GPU": "", "Memory": "16 GiB"})
        self.assertIsNone(summary["combined"]["ttft_p50"])

    def test_older_betterbench_without_hardware_summary(self):
        summary = self.summary(FAKE_REPORT)
        self.assertNotIn("hardware", summary)
        self.assertEqual(summary["decode"][0]["decode_med"], 23.0)


if __name__ == "__main__":
    unittest.main()
