"""Scan downloaded READMEs, print compact per-repo digest of key facts."""
import os, re, sys

KEY = re.compile(r"""(tok/s|token/s|t/s\b|tps|GB/s|IQ4|IQ3|IQ2|MXFP|FP8|INT8|int8|Int8|WMMA|wmma|wave32|Wave32|
mad_f|MFMA|trellis|megakernel|mega-kernel|fused|DFlash|dflash|MTP|mtp|drafter|draft|speculative|spec-dep|
context|ctx|KV|quant|Radiance|radiance|Brilliance|Strata|strata|llama\.cpp|vLLM|SGLang|sglang|ExLlama|exl3|EXL3|
gufo|Gufo|LookAtMyQuant|FitQ|fitq|BCQ|LOOM|Loom|seppia|Citri|citri| gfx1[012]\d\d|gfx\d{3,4}|RDNA|Vega|CDNA|MI50|MI60|
7900|9070|9060|R9700|6900|6800|5700|7800|BC-250|Strix|APU|V100|P100|PCIe|NVMe|SSD|VRAM|power|watt|\d+\s*W\b|
prefill|decode|batch|throughput|latency|TTFT|accept|hashless|lossless|0-ULP|0ULP)""", re.I)

NUM = re.compile(r"\d")

def digest(path, name, maxlines=14):
    txt = open(path, encoding="utf-8", errors="replace").read()
    lines = txt.splitlines()
    out, seen = [], set()
    for ln in lines:
        s = ln.strip()
        if len(s) < 12 or s.startswith("![") or s.startswith("[!["):
            continue
        # strip markdown link targets
        clean = re.sub(r"\]\([^)]*\)", "]", s)
        clean = re.sub(r"<[^>]+>", "", clean)
        if not KEY.search(clean):
            continue
        # must contain a digit (a number) to be a fact
        if not NUM.search(clean):
            continue
        h = clean[:80]
        if h in seen:
            continue
        seen.add(h)
        out.append(clean[:200])
        if len(out) >= maxlines:
            break
    print(f"\n### {name}  ({len(txt)} ch)")
    for o in out:
        print("  |", o)

d = sys.argv[1] if len(sys.argv) > 1 else "readme"
files = sorted(os.listdir(d))
for f in files:
    if not f.endswith(".md"):
        continue
    name = f[:-3].replace("__", "/")
    digest(os.path.join(d, f), name)
