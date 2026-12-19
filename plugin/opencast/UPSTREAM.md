# RadianceOpenCast

## Current Windows intake, 2026-12-16

Source revision `4e0b5bf08c81cb739bd2f2f41e8be98f5fac87e9`. Version 6.5.0 is source only. The Windows build and package omit this project. The updated source includes the telemetry and TTC gateway headers, gateway implementation and CLI tests. It has no Windows runtime qualification.

The current Windows SDK uses epoch 2 and Radiance ABI 51.

## Prior port notes

- Repository: https://github.com/Code000-211/RadianceOpenCast, `main`.
- Base: `ce0fb9c0e37c67378bfcb88e82a08be2e23bef59` (2026-12-11), plugin 4.1.0.
- Upstream targets Radiance 2.7.0 (ABI 49). Build here with Brilliance SDK ABI 2 and
  Radiance ABI 51. Never copy a stock plugin binary into this tree.
- Apache-2.0. `LICENSE` is carried as `win/licenses/RadianceOpenCast.LICENSE` and credited
  in the root `NOTICE`. There is no separate upstream NOTICE.

## File map

Paths below the upstream root map to the same paths under `plugin/opencast/`.

| Upstream path | Windows port |
|---|---|
| `src/exports.cpp` | Unchanged. `RAD_PLUGIN_ABI_LAYOUT_EXPORT` exports both layout and Windows SDK records with our headers. |
| `src/ocast_format.h`, `src/opencast_plugin.h`, `src/opencast_kernels.h` | Unchanged format, state and kernel declarations. |
| `src/opencast_host.cpp` | Unchanged host reference kernels. |
| `python/ocast_cli.py` | Unchanged bundle inspection, verification, profile selection and shim writer. |
| `src/opencast_hip.hip` | Use `int64_t` instead of 32-bit Windows `long` for kernel sizes and indices. Refuse more than 65,535 rows before a launch (the grid limit; `gpu_kernel_audit` rule 6). |
| `src/ocast_loader.cpp` | An unknown explicit profile no longer falls through to a different profile. |
| `src/opencast_plugin.cpp` | Reject a requested unreadable or incompatible bundle, bad profile, incompatible graph dimensions or incomplete GPU upload. |
| `tests/ocast_plugin_test.cpp` | Remove the ABI 49 test name; check bundle and profile refusals at the DLL boundary. |
| `CMakeLists.txt` | Use the tree or installed SDK's `rad_add_plugin`, a separate home, the configured GPU targets and a CTest host test. |

Not taken: upstream `.gitignore` (repository rules apply) and `README.md` (Linux setup and
stock SDK examples; see [Windows setup](../../win/PLUGINS.md#27-radianceopencast-code000)).
No upstream changes to merge into engine, architecture, ABI or `libr4d` files. The root build
adds the project on Windows. Integration points are `win/serve.ps1`, `win/package.ps1`,
`win/tools/{sandbox_profile,package_audit,docs_check}.py`, the launcher and licence fixtures,
`tests/CMakeLists.txt`, `tests/shipped_plugins_test.cpp` and `tests/oot_plugins.sh`.

## Contract and checks

The home is `radiance_home_opencast` in a build, `share/radiance-opencast` when installed.
It holds `kernels/opencast.dll` and the installation also supplies `python/ocast_cli.py`.
No stock home or shipped profile selects it. Five host reference rows, plus five HIP rows
in a GPU build, implement `hc_cast_route`, `hc_cast_add`, `hc_token_gate_eval`,
`hc_token_gate_add` and `hc_cast_tgate_add`. The model must already schedule these ops.

The matching GGUF/JSON shim supplies graph metadata. HIP binds the `.ocast` payload for
low-rank geodesic steering, multi-prototype token gates and v2 per-stream scaling. The
plugin derives layer order from the builder's per-op sequence of increasing M bands;
recheck that assumption when changing `core/build/rad_builder.cpp`. `OPENCAST_BUNDLE`
and optional `OPENCAST_PROFILE` are process settings read at plugin open. No new request
API, automatic per-request profile switching or engine-side policy controller is added.
Do not infer trained-policy quality or model compatibility from DLL discovery alone.

`ocast_plugin_test` covers the loader, host math and DLL exports. `shipped_plugins_test`
loads the separate home through the registry. `oot_plugins` compares the standalone and
tree schemas. The package audit checks the DLL, CLI and both GPU targets.
