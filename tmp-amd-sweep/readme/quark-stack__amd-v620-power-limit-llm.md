# Power-capping the AMD Radeon PRO V620 for LLM inference

The Radeon PRO V620 ships with its power limit locked at 250 W: the card's PowerPlay table sets the minimum
and the maximum to the same value, so `power1_cap` can't be lowered. This repository documents:

- a 17-line patch to AMD's ROCm kernel driver (amdgpu-dkms 7.2.3) that lets the limit go down to 120 W on
  this card only;
- how it was installed, and the boot service that applies the daily cap;
- power sweeps from 250 W down to 120 W with two models, Qwen4-35B-A3B and Gemma 4 26B-A4B, measuring
  prompt processing, generation speed, power, energy per token and temperatures;
- why the daily cap is 180 W rather than 150 W.

All numbers below come from the raw files in [`data/raw/`](data/raw). [`tools/summarize.py`](tools/summarize.py)
regenerates the per-cap tables from them, along with [`data/summary.csv`](data/summary.csv); the comparison
and decision tables are worked out from those.

## Results in brief

- **Generation (decode) is limited by memory bandwidth, not power.** Qwen4 draws only about 195–203 W while
  generating, so caps down to 200 W don't slow it at all. At 180 W it loses 1.3%.
- **Prompt processing (prefill) uses the full 250 W** and slows with the cap: about −12% at 180 W and −19% at
  150 W, with the same pattern for both models.
- **Gemma 4 generates at 229–247 W,** so every cap below 250 W slows it, by about 2–3 times as much as
  Qwen4: −3.6% at 180 W and −7.5% at 150 W.
- **Energy per generated token** drops by 7% (Qwen4) and 19% (Gemma 4) at 180 W, and by 20% and 29% at 150 W.
- **The cap is accurate:** whenever the card was at its limit, its measured power stayed within 1 W of the cap,
  at every setting from 120 to 220 W.
- **Daily cap: 180 W.**

## Test system

| | |
|---|---|
| GPU | AMD Radeon PRO V620, 32 GB (PCI 1002:73a1, subsystem 1002:0e34, gfx1030 / Navi 21), VBIOS 113-D6030500-100 |
| CPU / RAM | AMD Ryzen 7 5800X (8 cores / 16 threads), 46 GiB DDR4 |
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic |
| Kernel driver | AMD amdgpu-dkms 1:7.2.3.31700000-2428518.26.04 (the ROCm driver, not Ubuntu's in-tree amdgpu), firmware package amdgpu-dkms-firmware 1:31.70.0.0.31700000 |
| ROCm | 10.2.0 (amdrocm*10.2 packages, gfx1030 builds) |
| Inference engine | [Radiance](https://github.com/opengfx1030/radiance), the gfx1030 fork (builds named below) |

## Part 1: the driver patch

### Why a patch was needed

On a stock install, `power1_cap_min` and `power1_cap_max` both read 250000000 (250 W), and the kernel driver
rejects any other value. The clock can't be capped instead either: the card exposes only two core clock
states (500 and 2,570 MHz), and the driver's fine-grained clock control (OverDrive) is not enabled.

The community [v620_toolbox](https://github.com/opengfx1030/v620_toolbox/tree/master/ubuntu_powertuning)
has a patch for this, written for Ubuntu's in-tree amdgpu driver. This machine runs AMD's **amdgpu-dkms**
driver from the ROCm repository instead, and the code the toolbox patch anchors to doesn't exist in that
source. The patch here applies the same idea to amdgpu-dkms 7.2.3.

### What it changes

[`driver-patch/v620-min-powercap.patch`](driver-patch/v620-min-powercap.patch) adds one block to
`sienna_cichlid_init_ppt_limits()` in `amd/pm/swsmu/smu11/sienna_cichlid_ppt.c`:

- It applies only to the exact card: vendor 0x1002, device 0x73a1, subsystem vendor 0x1002, subsystem device
  0x0e34. Every other GPU is untouched.
- It lowers the PPT0 limit's `min` and `od_min` to 120 W. The maximum and the default stay at 250 W.
- It logs `V620 local powercap: PPT limit allowed down to 120 W` at boot.

The driver's existing range check, `smu_set_ppt_limit()`, then accepts caps from 120 to 250 W, and
`power1_cap_min` reads 120000000. The card's firmware enforces the cap: in the sweeps below, whenever the card
was at its limit, the measured power stayed within 1 W of the cap, at every setting from 120 to 220 W.

### How it was installed

[`driver-patch/install.sh`](driver-patch/install.sh), run as root, does the following:

1. It checks that the amdgpu-dkms 7.2.3-2428518.26.04 source exists and is installed for the running kernel.
2. It saves a copy of the original `sienna_cichlid_ppt.c`.
3. It applies the patch, with a dry run first.
4. It rebuilds amdgpu through DKMS **for the running kernel only**. Older kernels keep the stock driver, so
   they remain a fallback in GRUB.
5. It checks that the installed module is the DKMS one (`updates/dkms/amdgpu.ko.zst`) and contains the patch.
6. It rebuilds the initramfs.

Then reboot (with the GPU's services stopped first) and check:

```bash
sudo dmesg | grep 'V620 local powercap'
cat /sys/class/drm/card*/device/hwmon/hwmon*/power1_cap_min     # 120000000 on the V620
```

To undo it, run [`driver-patch/undo.sh`](driver-patch/undo.sh) and reboot (or `sudo apt reinstall amdgpu-dkms`).

**Important:** an amdgpu-dkms upgrade or a new kernel rebuilds the driver from the package's original source
and silently drops the patch. Re-run `install.sh` after either. The scripts are pinned to version
7.2.3-2428518.26.04 and refuse to run on any other.

## Part 2: the daily cap at boot

A cap written to `power1_cap` is lost at every reboot. The boot service in [`boot-service/`](boot-service)
sets it again:

- `v620-setcap` (installed to `/usr/local/sbin/`) reads `WATTS=` from `/etc/v620-powercap.conf`. It finds
  the V620 by PCI ID (not by card number, which can change between boots), waits up to 60 s for the driver,
  and writes the cap.
- `v620-powercap.service` runs it once at boot.
- If the patch has gone missing after an update, the configured cap falls outside the card's range. The
  service then fails with a message pointing to the patch, and the card runs at the default 250 W.

```bash
sudo install -m 755 boot-service/v620-setcap /usr/local/sbin/
sudo install -m 644 boot-service/v620-powercap.conf /etc/
sudo install -m 644 boot-service/v620-powercap.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now v620-powercap.service
```

To change the cap later: `echo WATTS=150 | sudo tee /etc/v620-powercap.conf && sudo systemctl restart v620-powercap`.
It takes effect immediately, with no reboot or server restart.

## Part 3: the power sweeps

### Method

[`sweep/v620-power-sweep.sh`](sweep/v620-power-sweep.sh), run as root, starts one Radiance server and then,
for each cap in turn, sets the cap, waits 20 s, and runs [`sweep/v620bench.py`](sweep/v620bench.py):

- **Prefill:** three ~16K-token prompts, each unique so nothing comes from the prefix cache. They are
  measured as one window.
- **Decode:** 1,024 tokens, greedy (temperature 0), at ~0 and ~16K context, twice each. Greedy decoding gives
  the same output text at every cap, so every cap does exactly the same work.
- **Power, clock and temperatures:** read from the card's own sensors (`power1_average`, `freq1_input`, edge,
  junction and memory temperatures) every 0.25 s. Only samples inside each measured window count; the decode
  window runs from the first streamed token to the last.
- Each sweep ends with a second 250 W step, to check that heat or drift didn't change the results.

Server settings, the same for both models: 32K context, one user, MTP speculative decoding with 2 draft
tokens, i8 KV cache, a 512 MB prefix cache.

| | Qwen4 | Gemma 4 |
|---|---|---|
| Model | Qwen4-35B-A3B, Radiance IQ4R-V4 quantization with the new MTP head (`qwen4-35b-a3b-iq4r-v4-newmtp.rad`) | Gemma 4 26B-A4B, Radiance IQR4 quantization with MTP (`g4pub-iqr4-t4h8q2-d8.rad`) |
| Radiance build | gfx1030 branch at 67de7c5e (2026-12-13) | a local build with unmerged speed changes, 13253d4c68 (2026-12-15) |
| Request type | completions, Qwen chat format | chat completions (the server applies Gemma's template) |
| Runs | 3 sweeps (run 1 without junction and memory temperatures; run 2 adds 150 W; run 3 repeats run 2) | 1 sweep |

All runs were on 2026-12-19, and took about 1.5 minutes per cap.

### Qwen4-35B-A3B (run 2)

| cap | prefill tok/s | prefill W | decode tok/s short / 16K | decode speed vs 250 W (short / 16K) | decode W short / 16K | decode J/token short | energy vs 250 W | core clock (prefill / decode) | max edge / junction / memory |
|---|---|---|---|---|---|---|---|---|---|
| 250 W | 3,254 | 249 | 128.2 / 122.8 | — | 194 / 203 | 1.516 | — | 2390 / 2519 MHz | 65 / 74 / 50 C |
| 220 W | 3,103 (−4.6%) | 220 | 128.0 / 122.7 | −0.2% / −0.2% | 203 / 206 | 1.587 | +4.7% | 2222 / 2508 MHz | 66 / 80 / 56 C |
| 200 W | 3,008 (−7.6%) | 200 | 128.1 / 122.3 | −0.1% / −0.4% | 199 / 199 | 1.555 | +2.6% | 2142 / 2509 MHz | 62 / 71 / 58 C |
| **180 W** | 2,876 (−11.6%) | 180 | 126.5 / 121.2 | **−1.3% / −1.3%** | 179 / 179 | 1.417 | **−6.5%** | 2048 / 2430 MHz | 58 / 66 / 56 C |
| 160 W | 2,725 (−16.3%) | 159 | 124.5 / 119.1 | −2.9% / −3.1% | 159 / 159 | 1.280 | −15.6% | 1909 / 2316 MHz | 55 / 64 / 56 C |
| **150 W** | 2,632 (−19.1%) | 150 | 123.2 / 117.8 | **−3.9% / −4.2%** | 149 / 149 | 1.213 | **−20.0%** | 1822 / 2248 MHz | 53 / 59 / 54 C |
| 140 W | 2,501 (−23.1%) | 139 | 121.6 / 116.5 | −5.1% / −5.2% | 139 / 139 | 1.147 | −24.3% | 1717 / 2154 MHz | 52 / 56 / 54 C |
| 120 W | 2,078 (−36.1%) | 119 | 115.5 / 110.8 | −9.9% / −9.8% | 120 / 119 | 1.034 | −31.8% | 1424 / 1904 MHz | 48 / 53 / 52 C |
| 250 W (repeat) | 3,250 (−0.1%) | 249 | 128.1 / 122.8 | −0.1% / −0.1% | 198 / 201 | 1.543 | +1.8% | 2366 / 2518 MHz | 62 / 72 / 56 C |

Runs 1 and 3 agree with run 2 within 0.5% on every speed. Their tables are in [Appendix A](#appendix-a-qwen4-runs-1-and-3).

### Gemma 4 26B-A4B

| cap | prefill tok/s | prefill W | decode tok/s short / 16K | decode speed vs 250 W (short / 16K) | decode W short / 16K | decode J/token short | energy vs 250 W | core clock (prefill / decode) | max edge / junction / memory |
|---|---|---|---|---|---|---|---|---|---|
| 250 W | 2,919 | 243 | 161.9 / 140.4 | — | 229 / 247 | 1.413 | — | 2401 / 2505 MHz | 72 / 85 / 52 C |
| 220 W | 2,743 (−6.0%) | 219 | 159.9 / 137.7 | −1.2% / −2.0% | 219 / 219 | 1.371 | −3.0% | 2232 / 2404 MHz | 68 / 82 / 58 C |
| 200 W | 2,670 (−8.5%) | 199 | 158.6 / 136.2 | −2.1% / −3.1% | 199 / 199 | 1.257 | −11.0% | 2172 / 2347 MHz | 62 / 73 / 60 C |
| **180 W** | 2,563 (−12.2%) | 180 | 156.2 / 134.1 | **−3.6% / −4.6%** | 179 / 179 | 1.148 | **−18.8%** | 2076 / 2248 MHz | 58 / 69 / 58 C |
| 160 W | 2,415 (−17.3%) | 159 | 152.4 / 129.9 | −5.9% / −7.5% | 159 / 159 | 1.046 | −26.0% | 1968 / 2110 MHz | 55 / 65 / 56 C |
| **150 W** | 2,320 (−20.5%) | 150 | 149.8 / 127.4 | **−7.5% / −9.3%** | 149 / 150 | 0.998 | **−29.4%** | 1872 / 2019 MHz | 53 / 63 / 54 C |
| 140 W | 2,177 (−25.4%) | 139 | 146.2 / 123.9 | −9.7% / −11.8% | 140 / 139 | 0.954 | −32.5% | 1764 / 1910 MHz | 52 / 59 / 54 C |
| 120 W | 1,813 (−37.9%) | 120 | 130.6 / 110.0 | −19.4% / −21.7% | 120 / 120 | 0.915 | −35.2% | 1395 / 1527 MHz | 49 / 55 / 52 C |
| 250 W (repeat) | 2,905 (−0.5%) | 245 | 162.0 / 140.3 | 0.0% / −0.1% | 232 / 243 | 1.430 | +1.2% | 2377 / 2508 MHz | 66 / 78 / 58 C |

### Comparing the two models

| | Qwen4 | Gemma 4 |
|---|---|---|
| Power while generating, uncapped (short / 16K context) | 194 / 203 W | 229 / 247 W |
| Highest cap that slows generation by under 0.5% | 200 W | none below 250 W |
| Generation speed lost at 180 W (short / 16K) | 1.3% / 1.3% | 3.6% / 4.6% |
| Generation speed lost at 150 W (short / 16K) | 3.9% / 4.2% | 7.5% / 9.3% |
| Generation speed lost at 120 W (short) | 9.9% | 19.4% |
| Energy per generated token saved at 180 W / 150 W | 6.5% / 20.0% | 18.8% / 29.4% |
| Prefill speed lost at 180 W / 150 W | 11.6% / 19.1% | 12.2% / 20.5% |
| Peak junction temperature at 250 W / 180 W / 150 W | 74 / 66 / 59 C | 85 / 69 / 63 C |

**Why they differ:** Qwen4 generates well below 250 W, so a cap only bites once it falls below its natural
~200 W draw. Gemma 4 draws 229 W while generating at short context and 247 W (the limit, in practice) at
16K, so any cap lowers its core clock straight away, and it loses speed faster. The likely reason is that
Gemma does more compute per generated token (about 4B active parameters against Qwen4's 3B), while
generation for both is mostly waiting on memory reads. Memory clocks weren't recorded in these sweeps.
Below 140 W Gemma drops off sharply (−19% at 120 W).

**Prefill behaves the same for both:** it is compute-bound and runs at full power, so its speed follows the
core clock. The clock falls much less than the power does: at 150 W the card has 40% less power but keeps
about 76% of its prefill clock, because the last few hundred MHz need the most voltage. Prefill energy per
token falls from 0.077 J at 250 W to about 0.057 J at 150 W, and stops improving below that.

**220 W is no better than 250 W for Qwen4:** generation was the same speed, energy per token rose 2–5%,
and prefill was 5% slower.

## Part 4: choosing 180 W over 150 W

150 W was the first candidate: another V620 owner reported running it with no issues, and for Qwen4 alone it
is a good trade (−3.9% generation speed for 20% less energy per token and a junction 15 C cooler).

The Gemma 4 sweep changed the picture. This card serves both models, and the choice came down to this:

| Daily cap | Qwen4 generation | Gemma 4 generation | Prefill (both) | Energy per token saved (Qwen4 / Gemma 4) | Peak junction (Qwen4 / Gemma 4) |
|---|---|---|---|---|---|
| 250 W (stock) | 128 tok/s | 162 tok/s | 3,254 / 2,919 tok/s | — | 74 / 85 C |
| **180 W (chosen)** | −1.3% | −3.6% | −12% | 7% / 19% | 66 / 69 C |
| 150 W | −3.9% | −7.5% (−9.3% at 16K) | −19 to −21% | 20% / 29% | 59 / 63 C |

**180 W was chosen** because it keeps both models within about 4% of full generation speed while still
taking 70 W off the peak draw and 8–16 C off the peak junction temperature. 150 W saves more energy, but
Gemma 4 would generate about 6 tok/s slower than at 180 W (12 tok/s below full power), and prompts would
read another 8–10% slower than at 180 W.

What 180 W means in practice for Qwen4, worked out from the measured rates (the 100K row is extrapolated
from the 16K measurement):

| Task | 250 W | 180 W | 150 W |
|---|---|---|---|
| A 1,000-token reply | 7.8 s | 7.9 s | 8.1 s |
| Reading a 16K-token prompt | 4.9 s | 5.6 s | 6.1 s |
| Reading a 100K-token prompt (estimate) | ~31 s | ~35 s | ~38 s |
| Energy per million generated tokens | 0.42 kWh | 0.39 kWh | 0.34 kWh |

The cap is a single number in `/etc/v620-powercap.conf` and changes instantly, so it can be revisited at any
time, for example a lower cap while only Qwen4 is serving.

## Caveats

- **One machine, one card.** Other V620s may differ slightly, and so will cooling.
- **Card power only,** as reported by the card's own sensor, not power at the wall.
- **Short windows.** About 1.5 minutes per cap. Temperatures are maxima over those windows; hours of
  sustained load run hotter.
- **The benchmark is not the daily setup.** The sweeps used MTP 2 and a 32K context so that every cap did
  identical work. A daily server with a different MTP depth or sampling will see different absolute tok/s.
  The percentages between caps should carry over, and prefill numbers carry over directly.
- **Single user only.** Batched serving does more compute per weight read and would likely behave more like
  Gemma 4 here, drawing more power and losing more speed to a cap.
- **Gemma 4 had one sweep;** Qwen4 had three, which agree within 0.5%.
- **The patch is version-pinned** and has to be re-applied after every amdgpu-dkms or kernel update.

## Appendix A: Qwen4 runs 1 and 3

Run 1 (no junction or memory sensors yet, no 150 W step):

| cap | prefill tok/s | prefill W | decode tok/s short / 16K | decode speed vs 250 W (short / 16K) | decode W short / 16K | decode J/token short | energy vs 250 W | core clock (prefill / decode) | max edge C |
|---|---|---|---|---|---|---|---|---|---|
| 250 W | 3,250 | 249 | 128.2 / 122.9 | — | 194 / 202 | 1.517 | — | 2378 / 2520 MHz | 64 |
| 220 W | 3,112 (−4.2%) | 220 | 128.2 / 122.7 | 0.0% / −0.2% | 202 / 204 | 1.574 | +3.8% | 2229 / 2514 MHz | 65 |
| 200 W | 3,016 (−7.2%) | 199 | 128.1 / 122.3 | −0.1% / −0.4% | 199 / 199 | 1.552 | +2.3% | 2139 / 2514 MHz | 61 |
| 180 W | 2,876 (−11.5%) | 180 | 126.5 / 121.3 | −1.3% / −1.3% | 179 / 179 | 1.418 | −6.5% | 2051 / 2433 MHz | 58 |
| 160 W | 2,724 (−16.2%) | 160 | 124.7 / 119.2 | −2.8% / −3.0% | 159 / 159 | 1.278 | −15.8% | 1909 / 2317 MHz | 55 |
| 140 W | 2,497 (−23.2%) | 140 | 121.4 / 116.3 | −5.3% / −5.3% | 139 / 139 | 1.149 | −24.3% | 1676 / 2155 MHz | 52 |
| 120 W | 2,071 (−36.3%) | 120 | 115.7 / 110.8 | −9.8% / −9.9% | 119 / 119 | 1.032 | −32.0% | 1412 / 1904 MHz | 49 |
| 250 W (repeat) | 3,246 (−0.1%) | 249 | 128.1 / 122.8 | −0.1% / −0.1% | 197 / 201 | 1.542 | +1.6% | 2353 / 2518 MHz | 62 |

Run 3's first 250 W step is excluded: another benchmark used the card during that step (its prefill read
1,465 tok/s). The percentages below compare with run 3's closing 250 W step instead.

| cap | prefill tok/s | prefill W | decode tok/s short / 16K | decode speed vs 250 W (short / 16K) | decode W short / 16K | decode J/token short | energy vs 250 W | core clock (prefill / decode) | max edge / junction / memory |
|---|---|---|---|---|---|---|---|---|---|
| 220 W | 3,104 (−4.5%) | 219 | 128.0 / 123.0 | −0.1% / +0.3% | 202 / 204 | 1.579 | +2.3% | 2221 / 2514 MHz | 64 / 78 / 60 C |
| 200 W | 3,018 (−7.1%) | 199 | 128.0 / 122.8 | −0.1% / +0.2% | 198 / 199 | 1.548 | +0.3% | 2152 / 2516 MHz | 60 / 69 / 58 C |
| 180 W | 2,880 (−11.4%) | 180 | 126.7 / 121.5 | −1.1% / −0.8% | 179 / 179 | 1.416 | −8.3% | 2051 / 2434 MHz | 57 / 65 / 56 C |
| 160 W | 2,727 (−16.1%) | 160 | 124.6 / 119.6 | −2.7% / −2.4% | 159 / 159 | 1.280 | −17.1% | 1911 / 2319 MHz | 54 / 62 / 56 C |
| 150 W | 2,633 (−19.0%) | 150 | 123.0 / 118.0 | −4.0% / −3.7% | 149 / 149 | 1.216 | −21.2% | 1826 / 2252 MHz | 53 / 58 / 54 C |
| 140 W | 2,503 (−23.0%) | 139 | 121.8 / 116.5 | −5.0% / −5.0% | 139 / 139 | 1.145 | −25.8% | 1722 / 2155 MHz | 51 / 56 / 54 C |
| 120 W | 2,075 (−36.2%) | 120 | 115.7 / 110.6 | −9.7% / −9.8% | 119 / 119 | 1.032 | −33.2% | 1416 / 1902 MHz | 48 / 53 / 52 C |
| 250 W (closing) | 3,249 | 249 | 128.1 / 122.5 | — | 198 / 201 | 1.544 | — | 2361 / 2518 MHz | 62 / 71 / 56 C |

## Appendix B: files

| Path | What it is |
|---|---|
| `driver-patch/v620-min-powercap.patch` | the driver change |
| `driver-patch/install.sh`, `undo.sh` | apply or remove it through DKMS (amdgpu-dkms 7.2.3-2428518.26.04 only) |
| `boot-service/` | the boot-time cap: script, systemd unit, config with `WATTS=180` |
| `sweep/v620-power-sweep.sh`, `sweep/v620bench.py` | the sweep and benchmark exactly as run. They contain this machine's paths (model files, Radiance builds, a GPU lock helper, a source file used as prompt text); adjust them before reusing. |
| `data/raw/*.jsonl` | every measurement: one prefill row and four decode rows per cap step |
| `data/summary.csv` | one row per cap step, produced by `tools/summarize.py` |
| `tools/summarize.py` | rebuilds `summary.csv` and prints the tables in this README |

Raw row fields: `phase` (prefill or decode), `ctx` (context length), `rep`, `tokens`, `tok_s`,
`first_token_s`, `avg_w` (mean card power), `sclk_mhz` (mean core clock), `max_temp_c` (edge),
`max_junction_c`, `max_mem_c`, `power_samples`, `cap_w`, `time` (UTC, start of the cap step), `j_per_tok`.
