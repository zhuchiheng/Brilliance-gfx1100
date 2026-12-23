# Draftfit

[English](README.md) | [한국어](README.ko.md)

**Train a draft model for speculative decoding on your own LLM workloads.**

**DSpark · DFlash · DFlash2 · EAGLE3 · EAGLE4 · PEagle · Domino**

[Quick start](#quick-start) · [Draft methods](#draft-methods) · [Paper experiments](#speculative-decoding-papers) · [Backends](#backends) · [Example models](#example-models) · [Documentation](docs/README.md)

Draftfit helps individual developers and agent builders train a smaller draft
for the tasks their LLM actually handles. Start with your conversations, choose
a target and draft method, then train, export and benchmark through one CLI.
Inference teams and researchers can use the same workflow to compare methods.

Your target stays frozen. The draft proposes tokens; the target verifies them.
We also review new speculative decoding papers daily and test selected ideas in [paper experiments](#speculative-decoding-papers).

Source version **0.3.0** · [Changelog](CHANGELOG.md) · [Upcoming work](plans/README.md)

https://github.com/user-attachments/assets/ba787371-e71f-4413-aa03-d697090ccbb1

[Watch the 29-second workflow overview](https://github.com/JayYun98/Draftfit/releases/download/v0.2.0/draftfit-system-demo-en.mp4) — an illustrated workflow, not a measured speedup demo.

## Why Draftfit?

- **Use your own data.** Prepare reviewed conversation exports with a separate holdout set.
- **Make the draft yours.** Configure the target, draft method, depth, feature layers and block size; fine-tune a compatible existing draft or train a new one.
- **Choose how to train.** Reuse offline target features or stream them to separate training workers. Recover interrupted runs and export the result.
- **Measure what matters.** Compare end-to-end throughput on your workload—not just training loss or token acceptance. Speedup is measured, not promised.

```text
Your conversations → Prepare → Capture → Train → Export → Benchmark
                              teacher    draft            vs target only
```

## Quick start

[Install the matching uv environment](docs/ENVIRONMENT.md) first. In a provisioned
runtime, prepare your reviewed conversations and a DSpark training project:

~~~sh
draftfit data prepare --input ./my-conversations.jsonl \
  --output ./data/train.jsonl --split-eval --eval-output ./data/holdout.jsonl

draftfit target prepare /path/to/target --local-only \
  --strategy dspark --train-data ./data/train.jsonl --output-dir ./my-draft

draftfit train -c ./my-draft/train.json --plan
draftfit train -c ./my-draft/train.json
~~~

This online example defaults to GPU 0 for the teacher and GPU 1 for training.
For saved-feature training, existing-draft fine-tuning, recovery and export,
follow the [complete workflow](docs/PUBLIC_WORKFLOW.md).

## Draft methods

All seven methods support online target capture.
Six methods also accept saved target features.
EAGLE4 has a registered online path; its current GPU validation uses saved features.

| Method | Saved features | Requirement |
| --- | --- | --- |
| DSpark | Yes | Auxiliary features and final target hidden states |
| DFlash | Yes | Compatible hidden features and a mask token |
| DFlash2 | Yes | Full vocabulary, convolution training, and selector training |
| EAGLE3 | Yes | One draft layer and vocabulary mapping for online training |
| [EAGLE4](docs/EAGLE4.md) | Yes | Official checkpoint loading, full-draft training, and candidate distillation; separate serving engine |
| PEagle | No | Flex attention and the required feature layout |
| Domino | Yes | A compatible draft configuration |

Select compatible target and draft configurations from the [model recipes](examples/configs/README.md).

## Official EAGLE4 checkpoints

Start from an official EAGLE4 checkpoint with its original configuration and learned candidate head.
Train the full draft with saved target features, including externally captured native logits for quantized targets.
Use [the EAGLE4 guide](docs/EAGLE4.md) for checkpoint loading, precision, WSD scheduling, export, and evaluation.

## Joint training and unattended runs

Joint training shares one backbone and target features across compatible DSpark, DFlash, and DFlash2 models.
The trainer exports each method separately.
Use the [family guide](docs/DFLASH_FAMILY.md) to configure the methods and their initial weights.
Use the [joint training guide](docs/JOINT_ONLINE.md) to run the manifest.

For automatic runs, configure the [unattended controller](docs/UNATTENDED_NATIVE.md).
Set run limits and training phases before the run.
The controller selects only from the phases that you define.

## Speculative decoding papers

Browse the [full index of speculative decoding paper experiments](draftfit/research/papers/README.md).
It groups methods by what you want to try: train a draft with Osprey, propose tokens from history with SpecMem,
score draft trees with DForkTree, or choose a draft length with TableTune.
We add each new paper experiment to the index when it lands in `dev`.

The [paper intake guide](docs/research/paper-intake.md) explains how we select methods.
To try one, choose a [research recipe](examples/configs/research/README.md).
Check the [verification index](draftfit/research/README.md) for what each experiment tested and what remains open.
[Experimental platform features](docs/research/experimental-platform.md) have their own guides.

## Backends

All teachers feed the same **PyTorch draft trainer**. These levels describe
implementation and retained evidence—not universal production certification.

| Component | Role | Support level | Validation scope |
| --- | --- | --- | --- |
| PyTorch | Draft trainer | Core | Training, same-world resume and export; FSDP1 default, FSDP2 opt-in |
| SGLang | Offline / online teacher | Maintained, validated configurations | Real Ling capture, training and bounded pinned serving/state checks |
| Hugging Face Transformers | Offline / online teacher | Native, bounded GPU validation | Qwen3-0.6B BF16 feature parity; DSpark/DFlash2 train/resume/export |
| vLLM | Offline / online teacher | Native, experimental | Qwen3-0.6B FP32 parity and train/resume/export; **BF16 parity failed** |
| TensorRT-LLM / TokenSpeed | Teacher | Not implemented | No integration in this release |

Teacher support does not imply exported-draft serving support;
DFlash2 has passed limited serving checks; full serving correctness remains open.
[Backend requirements and method limits →](docs/PUBLIC_SUPPORT.md)

## Example models

Examples are starting configurations—not a promise that every model × method
combination works. “Real-weight” below means bounded functional checks, not
production or speedup certification.

| Target type | Current example | Available evidence |
| --- | --- | --- |
| Dense + KV | [Qwen3-8B](configs/qwen3-8b-dspark.json), [Llama3-8B](configs/llama3-8B-eagle3.json) | Config recipes; separate Qwen3-0.6B real-weight DSpark/DFlash2 train/resume/export checks |
| MoE + KV | [Qwen3-30B-A3B](configs/qwen3-30B-A3B-eagle3.json) | Config recipe; prior TP2 MoE capture used dummy weights |
| MoE / conv hybrid | [Ling-3.0-tiny](configs/ling-3.0-tiny-dspark.json) | Real-weight DSpark capture/train/export and bounded pinned serving/replay |
| Linear + KV hybrid | [Qwen3.5-4B](configs/qwen3.5-4b-dflash.json) | Config recipe; full target workflow not certified |
| Conv + KV | [LFM2.5-1.2B-Instruct](configs/lfm2.5-1.2b-instruct-dflash.json) | Real-weight load/chat smoke only; draft workflow pending |
| Recurrent | [RWKV7-1.5B](configs/target_specs/rwkv7-1.5b.json) | Metadata/state fixture only; requires a compatible backend |

See [all recipes](examples/configs/README.md), [exact validation scope](docs/MODEL_VALIDATION.md),
and [planned recent-model experiments](plans/README.md).
Add models through [target configuration and adapters](docs/TARGET_EXTENSION.md);
configuration alone cannot add an unsupported capture or serving backend.

## Documentation

| Task | Guide |
| --- | --- |
| Install a runtime | [Environment](docs/ENVIRONMENT.md) |
| Prepare, train, resume, and export | [Complete workflow](docs/PUBLIC_WORKFLOW.md) |
| Adapt an official EAGLE4 checkpoint | [EAGLE4](docs/EAGLE4.md) |
| Adapt a draft for a quantized target | [Quantized targets](docs/QUANTIZED_TARGETS.md) |
| Add a target or runtime | [Target extension](docs/TARGET_EXTENSION.md) · [Runtime profiles](docs/RUNTIME_PROFILES.md) |
| Compare inference speed | [Workload evaluation](docs/PERFORMANCE_GATE.md) |
| Plan training experiments | [Calibration](docs/CALIBRATION.md) · [Training search](docs/TRAINING_SEARCH.md) |
| Inspect jobs and results | [Web workspace](docs/WEB_WORKSPACE.md) · [Monitoring](docs/JOINT_MONITORING.md) |
| Reproduce validation | [Source tools](tests/VALIDATION.md) |

See the [documentation index](docs/README.md) for all guides.

## Acknowledgments

Draftfit ships its own maintained training runtime derived from
[SpecForge](https://github.com/sgl-project/SpecForge), with attributed adaptations
and references from [TorchSpec](https://github.com/lightseekorg/TorchSpec),
[AngelSpec](https://github.com/Tencent/AngelSpec) and DSpark-related projects.
See [code ownership](docs/CODE_OWNERSHIP.md), [third-party notices](THIRDPARTY_NOTICES.md)
and [license](LICENSE).
