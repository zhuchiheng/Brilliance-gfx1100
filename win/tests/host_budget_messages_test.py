import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
from load_failures import explain

messages = subprocess.check_output([sys.argv[1], "--refusals"], text=True).splitlines()
if len(messages) != 10:
    raise SystemExit(f"expected ten refusal messages: {messages}")
for message in messages:
    result = explain("E host admission (before the pools): refused: " + message)
    if not result or result["cause"] != "host-ram":
        raise SystemExit(f"misclassified: {message}: {result}")
