"""Keep the Desktop's switch estimate in sync with host and process-per-card admission."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "win/dashboard"))
import catalog
from discover import GIB, describe, normalize, profile_fit

HOST = "core/place/host_admit.h"
PPC = "core/ppc/job.h"
CARDS = [{"bytes": 32 * GIB}] * 4
SOURCE = ("server:\n  process-per-card: false\nmodels:\n  sample:\n    model: sample.rad\n"
          "    tp: 2\n    placement: expert_tiered\n    host-pool-mib: 4096\n    expert-ram-mib: 1024\n")


def block():
    return {"floor": 7 * GIB, "ppc_floor": 10 * GIB, "misc": 9 * GIB, "leader_misc": 11 * GIB,
            "follower_misc": 3 * GIB, "staging_reserve": GIB, "fleet_reserve": 12 * GIB,
            "caps": [{"visible": 2, "proc_pin_cap": 5 * GIB, "pin_room": 4 * GIB},
                     {"visible": 1, "proc_pin_cap": 12 * GIB, "pin_room": 11 * GIB},
                     {"visible": 4, "proc_pin_cap": 0, "pin_room": 0}]}


def engine_bytes(header, name):
    source = (ROOT / header).read_text(encoding="utf-8")
    definitions = re.findall(rf"^\s*constexpr\s+int64_t\s+{name}\s*=\s*([^;]+);", source, re.M)
    if len(definitions) != 1:
        raise AssertionError(f"{header}: expected one definition of {name}, found {len(definitions)}")
    expression = definitions[0].strip()
    if expression == "hb::kDefaultHostFloor":
        return engine_bytes("core/device/host_policy.h", "kDefaultHostFloor")
    shift = re.fullmatch(r"\(int64_t\)\s*(\d+)\s*<<\s*(\d+)", expression)
    if shift:
        return int(shift[1]) << int(shift[2])
    multiple = re.fullmatch(r"(\d+)\s*\*\s*kGiB", expression)
    if multiple and name != "kGiB":
        return int(multiple[1]) * engine_bytes(header, "kGiB")
    raise AssertionError(f"{header}: cannot parse {name} = {expression}; update the drift test")


class HostMemoryTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.win = Path(scratch.name)
        (self.win / "profiles").mkdir()
        self.path = self.win / "profiles/sample.yaml"
        self.path.write_text(SOURCE, encoding="utf-8")

    def profile(self, budget):
        engine = Path(sys.executable)
        store = catalog.Catalog(self.win, self.win, exe=engine)
        with patch("catalog.subprocess.run") as run:
            run.return_value.stdout = json.dumps({"budget": budget}).encode()
            profile = store.profiles({})["sample"]
            store.profiles({})
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0], [str(engine.resolve()), "--machine-report", "--json"])
        return profile

    def test_report_bytes_and_explicit_headroom(self):
        profile = self.profile(block())
        self.assertEqual(profile.switch_host_bytes(SOURCE), 21 * GIB)
        self.assertEqual(profile.switch_host_bytes(SOURCE + "    host-headroom-mib: 12288\n"), 26 * GIB)
        self.assertEqual(profile.switch_host_bytes(SOURCE.replace("false", "true")), 29 * GIB)
        item = profile.info([], self.win)
        self.assertEqual(item["host_bytes"], 21 * GIB)
        self.assertEqual(profile_fit(item, CARDS, 20 * GIB)["state"], "short")
        self.assertEqual(profile_fit(item, CARDS, 21 * GIB)["state"], "fits")

    def test_pool_uses_post_staging_room_at_process_visibility(self):
        profile = self.profile(block())
        def fit(source):
            return profile_fit(profile.info([], self.win, source), CARDS)
        self.assertEqual(fit(SOURCE)["state"], "fits")
        self.assertIn("pin cap", fit(SOURCE.replace("4096", "4097"))["reason"])
        four = SOURCE.replace("tp: 2", "tp: 4")
        self.assertEqual(fit(four)["state"], "short")
        self.assertEqual(fit(four.replace("4096", "0"))["state"], "fits")
        ppc = four.replace("false", "true")
        self.assertEqual(fit(ppc.replace("4096", "45056"))["state"], "fits")
        self.assertIn("per rank", fit(ppc.replace("4096", "45060"))["reason"])

    def test_unknown_cap_stays_unknown_even_in_discover(self):
        budget = block()
        budget["caps"][0].update(proc_pin_cap=None, pin_room=None)
        item = self.profile(budget).info([], self.win)
        item.update(profile="sample", recommended=True,
                    downloads=[{"kind": "model", "repo": "sample/test", "file": "sample.rad"}])
        repo = normalize({"id": "sample/test", "sha": "a" * 40, "downloads": 5, "likes": 3, "tags": [],
                          "siblings": [{"rfilename": "sample.rad", "size": GIB}]})
        row = describe(repo, [item], set(), CARDS)
        self.assertEqual(row["fit"]["state"], "unknown")
        self.assertIn("Pin cap unknown", row["fit"]["reason"])
        self.assertFalse(item["host_estimated"])
        item["entries"][0]["placement"] = None
        self.assertIn("Pin cap unknown", describe(repo, [item], set(), CARDS)["fit"]["reason"])
        item["download_gib"] = 120
        self.assertEqual(profile_fit(item, CARDS)["state"], "short")

    def test_missing_old_or_bad_report_uses_estimates(self):
        for budget in (None, {}, {**block(), "floor": False}, {**block(), "caps": [{"visible": 1}]}):
            with self.subTest(budget=budget):
                profile = self.profile(budget)
                self.assertEqual(profile.switch_host_bytes(SOURCE.replace("false", "true")), 21 * GIB)
                item = profile.info([], self.win)
                self.assertTrue(item["host_estimated"])
                self.assertIn("estimated", profile_fit(item, CARDS)["reason"])
        with patch("catalog.subprocess.run", side_effect=subprocess.TimeoutExpired("report", 10)):
            self.assertIsNone(catalog.machine_budget(Path(sys.executable)))
        self.assertIsNone(catalog.machine_budget(self.win / "missing.exe"))

    def test_switch_host_allowances(self):
        for desktop, header, name in (
            ("HOST_RAM_FLOOR_MIB", HOST, "kHostRamFloor"),
            ("HOST_RAM_FLOOR_MIB", PPC, "kDefaultFloor"),
            ("HOST_MISC_MIB", "core/device/host_policy.h", "kHostMiscAllowance"),
            ("HOST_MISC_MIB", PPC, "kLeaderMisc"),
            ("PPC_FOLLOWER_MISC_MIB", PPC, "kFollowerMisc"),
        ):
            with self.subTest(engine=name):
                mib = getattr(catalog, desktop)
                expected = engine_bytes(header, name)
                self.assertEqual(mib << 20, expected,
                                 f"win/dashboard/catalog.py {desktop} = {mib} MiB; "
                                 f"{header} {name} = {expected / (1 << 20):g} MiB")


if __name__ == "__main__":
    unittest.main()
