# loop_module_test's reference (Brilliance)

`loop_module_test` compares the loop kernels (`loopk`) and the adapter loader against golden vectors
written by a numpy reference of the Looped-Qwen3.8-Flash-Next loop math. Upstream Radiance-Looper ships
the test but neither the vectors nor the script that writes them: its first `docs/LOOP.md` says the
goldens "are written by the reference implementation (`loop_ref.py` of the porting notes)", and that
reference stayed in the owner's port plan folder (phase 1, 2026-12-02). Brilliance carries it here.

- `loop_ref.py`: the reference (fp32 numpy). Its source of truth is alesha-pro/Strata @ aebf1cfa, the
  vLLM plugin `vllm_looped_qwen38` (`layers.py`, `modeling_looped_qwen4_exp.py`,
  `modeling_looped_qwen3_5.py`, `loop_guards.py`). Where the port spec differed, the vLLM code was
  followed: the T >= 4 slot clamp is vLLM's (`max_slot=None`; `STRATA_MAX_SLOT = 1` gives Strata's),
  the projection LoRA goldens carry both an f32 delta and vLLM's bf16 one, T is never read from the
  adapter JSON, and LoopCD follows vLLM's default path. The docstring's `NOTES.md` and `SPIKE.md` are
  plan-folder notes that are not carried here.
  One line differs from the plan folder's copy: `DEFAULT_ADAPTER` comes from `LOOP_TEST_ADAPTER`
  instead of a machine path.
- `Strata.LICENSE`: Strata's MIT licence (Copyright (c) 2026 Niko1221 and the Strata contributors),
  copied from alesha-pro/Strata @ aebf1cfa. `loop_ref.py` transcribes that project's loop math, so its
  copyright and permission notice stay beside it.
- `make_golden.py`: unchanged from the plan folder. 72 cases (seed 20261202): entry, the cross-pass
  mixers of layers 0, 7 and 15, the projection LoRAs and the loop glue at T = 2 and 3.
- `golden.sha256`: the SHA-256 of each of the 288 `.npy` files the plan folder's run wrote. A run on
  Windows (numpy 2.5.5) reproduces all 288 byte for byte.
- `loop_golden.py`: Brilliance's wrapper. It writes the goldens to `--out` and checks every file
  against `golden.sha256`; a difference fails (the test's truth moved). With no adapter or no numpy it
  writes nothing and exits 0, and `loop_module_test` then skips as it did before.

The adapter is `alesha-pro/Looped-Qwen3.8-Flash-Next`, `ckpt_final.safetensors` (sha256
`021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602`, MIT). The goldens are 20.6 MiB, so
they are written into the build tree at test time (`<build>/tmp/loop_golden`, the CTest fixture
`loop_module_golden` in `../loop_tests.cmake`) and never committed. Configure with
`-DLOOP_TEST_ADAPTER=<path to ckpt_final.safetensors>`; `LOOP_TEST_GOLDEN` set to a folder of goldens
skips the fixture and uses that folder.

By hand:

    python -E loop_golden.py --adapter <ckpt_final.safetensors> --out <dir>

Use `-E`, not `-I`: isolated mode hides a numpy installed for the user only, and the
wrapper would then write nothing and the test would skip. The CTest fixture runs it the same way.
