"""Opt-in live check of Discover against the real Hugging Face Hub (anonymous, read-only).

Set BRILLIANCE_DISCOVER_LIVE=1 to run it; otherwise it skips. It makes one refresh (at most
discover.MAX_CALLS requests) into a temporary folder, downloads nothing, and prints both lists
with their hints for a 4 x 32 GiB machine against the shipped profiles and the plugins of this tree.
"""

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

WIN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WIN / "dashboard"))
import discover  # noqa: E402
from catalog import Catalog  # noqa: E402

CARDS = [{"bus": bus, "name": "R9700", "bytes": 32 << 30, "integrated": False} for bus in (3, 6, 9, 32)]


@unittest.skipUnless(os.getenv("BRILLIANCE_DISCOVER_LIVE") == "1", "set BRILLIANCE_DISCOVER_LIVE=1 for the live Hub check")
class DiscoverLiveSmoke(unittest.TestCase):
    def test_one_live_refresh(self):
        urls = []

        def fetch(url):
            urls.append(url)
            return discover.hub_get(url)

        with tempfile.TemporaryDirectory() as scratch:
            started = time.monotonic()
            discovery = discover.Discovery(Path(scratch), fetch=fetch)
            snapshot = discovery.snapshot(force=True)
            seconds = time.monotonic() - started
            catalog = Catalog(WIN, Path(scratch) / "user")
            view = discovery.view(snapshot, catalog.list()["profiles"], discover.shipped_plugins(WIN), CARDS)
        self.assertIsNone(snapshot["error"], snapshot["error"])
        self.assertLessEqual(len(urls), discover.MAX_CALLS)
        self.assertTrue(all(url.startswith("https://huggingface.co/api/models") for url in urls))
        print(f"live refresh: {len(urls)} requests in {seconds:.1f} s; partial={snapshot['partial']}")
        for key in ("downloads", "likes"):
            rows = view["lists"][key]
            self.assertEqual(len(rows), discover.TOP, key)
            self.assertTrue(all(row["file"].lower().endswith(".rad") for row in rows))
            print(f"\n{key}:")
            for row in rows:
                size = "?" if row["bytes"] is None else f"{row['bytes'] / 2**30:.1f} GiB"
                print(f"  {row['id']} | {row['file']} {size} | {row['downloads']} dl {row['likes']} likes | "
                      f"{row['family'] or 'unknown'} {row['architecture']} | {row['badge']} | "
                      f"{row['action']['mode'] or 'none'} {row['action'].get('profile') or row['action'].get('reason', '')}")
        print("\n" + json.dumps({"requests": len(urls), "seconds": round(seconds, 1)}))


if __name__ == "__main__":
    unittest.main()
