"""Regression self-tests for kernel-iter screening semantics (stdlib only, no GPU needed)."""
import json
import os
import sys
import tempfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import loop  # noqa: E402
import measure  # noqa: E402
import screen  # noqa: E402


def test_slow_missing_pair_is_leaning():
    base = dict(exact_all=True, n_stable=3, n_robust_wins=3, median_ratio=0.98)
    for rate, expected in ((None, "leaning"), (0.50, "leaning"), (0.55, "passed")):
        agg = {"test": dict(base, sign_frac=rate)}
        passed, failed, leaning = screen.slow_verdict(agg)
        got = [name for name, bucket in
               (("passed", passed), ("failed", failed), ("leaning", leaning)) if bucket]
        assert got == [expected], (rate, got, expected, passed, leaning)
    agg = {"test": dict(base, sign_frac=None)}
    _, _, leaning = screen.slow_verdict(agg)
    assert "no_pair_data" in leaning[0]["why"], leaning


def test_slow_insufficient_robust_wins_is_leaning():
    agg = {"test": dict(exact_all=True, n_stable=3, n_robust_wins=2,
                        median_ratio=0.98, sign_frac=0.8)}
    passed, failed, leaning = screen.slow_verdict(agg)
    assert not passed and not failed and leaning, (passed, failed, leaning)
    assert "robust_wins" in leaning[0]["why"]


def test_fast_sort_with_only_p10_ratio():
    base = dict(exact_all=True, n_stable=3, median_ratio=None, median_us=10.0)
    agg = {
        "a": dict(base, median_ratio_p10=0.99, proj="down"),
        "b": dict(base, median_ratio_p10=0.98, proj="down"),
    }
    keep, drop = screen.fast_screen(agg)
    assert [x["arm"] for x in keep] == ["b", "a"], keep
    assert not drop


def test_aggregate_uses_stable_visits_only():
    rows = [
        dict(visit=0, layer=0, proj="down", arm="base", us=100.0, lo=94, hi=106,
             p10=95, p90=105, gbs=None, exact=1, role="base1", st=None, stn=None),
        dict(visit=0, layer=0, proj="down", arm="base", us=101.0, lo=95, hi=107,
             p10=96, p90=106, gbs=None, exact=1, role="base2", st=None, stn=None),
        dict(visit=0, layer=0, proj="down", arm="cand", us=95.0, lo=91, hi=99,
             p10=91, p90=99, gbs=None, exact=1, role="cand", st=None, stn=None),
        # visit 1: unstable baseline (p10 drift > 2%) and much better candidate
        dict(visit=1, layer=0, proj="down", arm="base", us=100.0, lo=94, hi=106,
             p10=95, p90=105, gbs=None, exact=1, role="base1", st=None, stn=None),
        dict(visit=1, layer=0, proj="down", arm="base", us=101.0, lo=95, hi=107,
             p10=110, p90=112, gbs=None, exact=1, role="base2", st=None, stn=None),
        dict(visit=1, layer=0, proj="down", arm="cand", us=80.0, lo=76, hi=84,
             p10=76, p90=84, gbs=None, exact=1, role="cand", st=None, stn=None),
    ]
    pairs = [
        dict(visit=0, layer=0, proj="down", arm="cand", b=100.5, c=95.0),
        dict(visit=1, layer=0, proj="down", arm="cand", b=100.5, c=80.0),
    ]
    agg, unstable = measure.aggregate(rows, 0.02, pairs)
    cand = agg["cand"]
    assert cand["n"] == 2 and cand["n_stable"] == 1, cand
    assert abs(cand["median_ratio"] - 0.9453) < 1e-4, cand
    assert cand["sign_frac"] == 1.0, cand
    assert len(unstable) == 1 and unstable[0]["visit"] == 1, unstable


def test_loop_slow_pause_blocks_promotion():
    row = dict(exact_all=True, n_stable=3, n_robust_wins=3, median_ratio=0.98,
               median_ratio_p10=0.98, sign_frac=0.80)
    fast = {"noise": None, "agg": {"test": row}}
    slow = {"noise": "PAUSE", "agg": {"test": row}}
    with tempfile.TemporaryDirectory() as tmp:
        cfg = Path(tmp) / "config.json"
        cfg.write_text("{}", encoding="utf-8")
        args = ["loop.py", "--config", str(cfg), "--batch", "demo",
                "--visit-fast", "f", "--visit-slow", "s", "--proj", "down",
                "--round", "1", "--out-dir", tmp]
        buf = StringIO()
        with patch("sys.argv", args), \
                patch.object(loop, "run_measure", side_effect=[fast, slow]), \
                redirect_stdout(buf):
            rc = loop.main()
        assert rc == 2, (rc, buf.getvalue())
        entry = json.loads((Path(tmp) / "ledger.jsonl").read_text(encoding="utf-8").splitlines()[0])
        assert entry.get("paused") is True and entry.get("stage") == "slow", entry
        assert entry["slow"]["noise"] == "PAUSE" and entry["slow"]["passed"] == [], entry


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print("all %d self-tests passed" % len(tests))
