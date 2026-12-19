# Windows process-per-card memory profiler

Use [ppc_profile.py](ppc_profile.py) beside a scheduled Windows PPC launch. It reads the supervisor log and Windows process counters. It never opens a GPU, sends a request, changes a memory limit or stops the server. Start it before the launch and keep the runner alive through shutdown.

```text
python -I -B ppc_profile.py LOG RANK_EXE OUT/memory.json OUT/done RUNNER_PID
```

Use a new output folder per run. LOG is the supervisor log, including the line with each rank PID and PCI bus. RANK_EXE is the expected absolute path to the rank executable. The sampler checks the image path and holds a handle to each process, so a recycled PID cannot change its target. The runner creates the done file only after shutdown and waits for the sampler to exit. An exited runner also ends sampling.

The JSONL trace has a sample approximately every 200 ms. Values are in bytes. The JSON summary records minimum available physical RAM, the largest simultaneous sum of rank private bytes and per-rank private and working set peaks. Private bytes include committed allocations that Windows charges for GPU memory. Do not treat that number as host RAM in use. Working sets include shared pages. Adding the four independent peaks can overstate simultaneous demand. The trace can miss brief spikes.

## Four-card scheduler report

[ppc_report.py](ppc_report.py) joins the traces with the scheduler jobs. Give it one or more completed job directories with the original job IDs as directory names.

```text
python -I -B ppc_report.py RED_SCHEDULER_STATE JOB_DIRECTORY [JOB_DIRECTORY ...] --out NEW_REPORT.json
```

The private launcher writes a local YAML copy, the matching `*-server.log` and `*-ramguard.json`, the memory files above, `identity.json` with job and ordered rank PIDs, and `reply.json` for the greedy capital-of-France prompt. The optional GPT-OSS plugin override records the plugin build job and SHA-256. The report reads the scheduler job and bus peaks, cross-checks the memory summaries against the traces, and retains failed jobs. A verified result needs all four rank identities in the expected order (default 3, 9, 6, 32), matching PCI bus readings from the rank logs, a matching completion, normal exits, clean scheduler status, at least 6 GiB of available RAM and a bus 32 peak at or below 31.1 GiB. Bus peaks are scheduler samples for the entire card. They include any other applications using that card.

A pass shows a short live request at the configured context capacity. It does not establish that a full-length prompt fits, or measure sustained throughput.
