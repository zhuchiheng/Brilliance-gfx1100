Brilliance runs local AI models on Windows with AMD Radeon GPUs.

One package for Radeon AI PRO R9700 cards (gfx1201) and, as a preview the maintainers have not run, RX 9070
series (gfx1201) and RX 9060 series (gfx1200) cards. On a 16 GB card start with minicpm5-2b-1card, then
qwen4-35b-1card-16g; an 8 GB card runs minicpm5-2b-1card only. RX 9060 and RX 9070 owners:
docs\VALIDATE-RDNA4.md is a ten-minute check whose report you can file as a GitHub issue.

Double-click Brilliance Desktop.exe for the desktop sandbox. Load a model, chat with Goose agents, run benchmarks and monitor your system.
For the production API server, open Command Prompt here and run ".\Brilliance Server.cmd" <profile>.
In PowerShell, run & ".\Brilliance Server.cmd" <profile>. Double-click Brilliance Server.cmd for recommended profiles.
For multiple cards, add -Advise to compare memory plans. See docs\MEMORY.md for expert pinning and streaming.
Connect Open WebUI, OpenCode or your own client on this PC or the LAN. For PowerShell scripts, setup and updates, use serve.ps1.

Coming from LM Studio or llama.cpp? A .rad file is a Radiance container, not a GGUF. IQ4R and IQ8R are quant levels,
like Q4 and Q8. A profile is a model preset plus its launch settings. TP2 or TP4 splits a model across 2 or 4 GPUs.
Desktop's local API uses a bearer key at /v1. Brilliance Server.cmd uses the profile's key policy.
Shipped profiles default to keyless inference on loopback. Administration still requires credentials.

Read docs\PREVIEW.md for the quick start and docs\DASHBOARD.md for the desktop guide.
For local coding agents, read docs\AGENT-INSTRUCTIONS.md. For API commands, read docs\SERVER.md.
Extract to a writable folder whose full path is at most 146 characters. Leave room for \versions\<version> when updating.
Requires Windows 11 x64 and the AMD Radeon driver. Tested with Adrenalin 26.11.2 (32.0.32029.2010).
