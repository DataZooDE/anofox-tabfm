# Changelog

All notable changes to `anofox_tabfm` are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/); this project uses SemVer.

## [v2026.12.25] - 2026-12-25

### Added
- **Nori 1.5 62M** (`nori-1-5-62m`, Synthefy, Apache-2.0, regression only, 250 MB): Synthefy's larger successor to the 21M model.
  Mean R² 0.823 against 0.820 for `nori-1-5` over 14 OpenML tables, and predictions that follow a trend further beyond the
  training range, at about the same speed on the CPU and twice the memory. `nori-1-5` is unchanged and its predictions stay the same. Runs on CPU and ROCm; not yet run on CUDA or MLX.
- **Guide: features from free text** (`docs/guides/08-text-features-with-decide.md`): let `anofox_decide` turn a text column into
  numbers, with a local or a hosted model, and predict from them together with the other columns.

### Fixed
- A telemetry server that hung up during a request could end the whole process (Linux and macOS).
- `SET enable_external_access = false` now also stops telemetry, and nothing is sent from CI any more.

## [v2026.12.24] - 2026-12-24

### Added
- **SQL dialect for DuckDB 2.0+**: after `SET current_dialect = 'tabfm';` you can write `PREDICT CLASS|VALUE`,
  `IMPUTE`, `GENERATE n ROWS` and `CROSS VALIDATE` statements. Each calls the existing table function, so the
  results are those of the function form. Ordinary SQL keeps working and the keywords are not reserved. DuckDB
  1.5.6 builds are unaffected: the functions remain the interface there. Guide:
  `docs/guides/07-sql-dialect.md`; examples: `examples/dialect_*.sql`; the predict, generate and evaluate skills
  cover it.

### Changed
- `tabfm_cross_validate` always reads `row_key` as a column name (bare or `"quoted"`), no longer as an expression.

### Fixed
- On DuckDB 2.0, `avg :=` (`tabfm_precision`, `tabfm_recall`, `tabfm_f1`, `tabfm_roc_auc`) and `coverage :=`
  (`tabfm_interval_score`) failed to bind.
- `tabfm_cross_validate` failed on a source containing a single quote, such as a string filter in a subquery or a
  file name.
- On DuckDB 2.0, a model registered with an absolute weights path failed with "cannot join incompatible paths".

## [v2026.12.09] - 2026-12-09

### Added
- **Exact CPU context pairs** (#37) for `orion-bix`, `orion-msp` (classification),
  Kumo small/medium/large, `tabdpt` and `tabdpt-v1-3` (both tasks). Repeated scoring
  reuses prepared support state; query batching prepares once per call. Exporters
  accept `--split-context` and reuse existing mirrored weights. Kumo includes its
  categorical mask and real feature width in the cache key and derives train size.
  Per-shape timing, single-call RSS and parity results are in `docs/CONTEXT_CACHE_PLAN.md`.
- Validated q8_0 checkpoint loading on CPU, independent packed header identities,
  and local manifest registration with `tabfm_register_model(manifest := ...)`.
  Offline candidate packing and frozen held-out SQL gates are documented in
  `docs/Q8_VARIANTS.md`. All five candidates failed the shipping gates; no q8
  built-in is added. Model defaults are unchanged.

### Changed
- **Less CPU memory for large `mitra` / `mitra-v2` contexts** (#107). Row attention runs in 192-query tiles against all
  keys, in the original reduction order, so predictions are unchanged. `mitra` regression at 15 features peaks at
  1.07 GiB with 2,000 context rows (was 2.18 GiB) and 1.62 GiB with 4,000 (was 5.83 GiB); median time +3.7%.
  Fused CPU attention with a broadcast key mask uses 256-query tiles and no longer expands the mask to T × T.
- **Canonical support-row order for exact context-cache pairs** (#37). Models with exact pairs sort encoded
  features lexicographically, then target, before target encoding and caching, with the cache on
  or off. Shuffled identical encoded contexts now reuse the cache; fitted values return in caller
  order. The accepted one-time shift against previous caller-order execution is up to 1.6e-4 in
  log-probability / 5.2e-5 × std(y) for `tabicl-v2`. Orion MSP measured up to 5.716e-4
  log-probability with zero label flips; the other measured shifts are in the plan.
  Categorical first-appearance feature encoding is preserved.

### Fixed
- Re-registering a model id evicts its old sessions, so a replacement manifest
  cannot bypass weight-header validation through a cached session.

## [v2026.12.08] - 2026-12-08

### Changed
- **Permissively licensed models download from DataZoo's Hugging Face mirror** (#128). mitra, mitra-v2, tabdpt, tabdpt-v1-3, orion-bix,
  orion-msp, tabicl-v2, nori-30m, nori-1-5 and kumo-tabular small/medium/large come as compute-format safetensors from
  [`datazoo/anofox-tabfm-models`](https://huggingface.co/datazoo/anofox-tabfm-models) at a pinned commit. Orion needs no checkpoint
  conversion at first use any more and downloads about a third of the bytes (Orion-BiX 315 to 108 MB, Orion-MSP 336 to 112 MB); the others
  are the same bytes. A 404 or connection error falls back to the pinned upstream source; a size or SHA-256 mismatch never does. Existing
  caches are reused. The new setting `anofox_tabfm_model_base_url` points elsewhere (an `https://` resolve base or a `file://` staging
  directory). TabPFN, Google TabFM, Causilo, LimiX and EXAONE are not mirrored (licenses).

### Fixed
- **`INSTALL anofox_tabfm FROM community` serves a current build with the Kumo-Tabular models** (#114), and each release carries the
  CPU extension binaries for every platform.

## [v2026.12.05] - 2026-12-03

### Fixed
- **`tabfm_accelerate()` and `tabfm_download_runtime` now update an older GPU plugin** (#125). A plugin installed by an earlier version matched
  its own saved checksum and was kept for good. The status is then `updated`; a failed update leaves the installed plugin in place, and
  `tabfm_accelerate()` says when it could not check for a newer one.

## [v2026.12.04] - 2026-12-02

### Added
- **`limix-2`** (StableAI's LimiX-2, the 1016 checkpoint, 406 M parameters): classification and regression, one 1.6 GB checkpoint for
  both tasks. One forward is on our 13 test tables about as accurate as `kumo-tabular-large` and `causilo-1-5`, not better
  (docs/REAL_MODELS.md). Non-commercial weights (StableAI LimiX Non-Commercial License: no commercial use of the model or its outputs,
  internal business use included), gated by `anofox_tabfm_accept_hf_license`. Built with StableAI LimiX. Exporter: `tools/export_limix2`.

## [v2026.12.03] - 2026-12-02

### Added
- **`causilo-1-5`** (Nums AI, 275 M / 277 M parameters): classification and regression, next to `causilo` (1.0), which is unchanged. The best
  mean log loss of the models we compared on 7 classification tables (docs/REAL_MODELS.md). Non-commercial weights (Nums AI Model License),
  gated like `causilo`; about 1.1 GB per task. Exporter: `tools/export_causilo15`.
- **`inpriora`** (Ant Group, Apache-2.0 for code and weights, ungated): classification and regression, 118 M / 121 M parameters, on the CPU
  and through the GPU plugins. One forward is about as accurate as `kumo-tabular-medium` on our 13 test tables (docs/REAL_MODELS.md).
  Exporter: `tools/export_inpriora`.

### Changed
- **`nori-1-5` runs Synthefy's new weights** (v9.6.4, `Synthefy/Nori-1-5` @ `67cfc160`, published 2026-11-24 over the old file) and a new
  graph for them. Predictions change; mean R² over 8 tables 0.8426 -> 0.8454 (docs/REAL_MODELS.md). Download again with
  `CALL tabfm_download('regression', model := 'nori-1-5')`: the cache is per revision, so the old files stay until you delete them.

### Fixed
- `nori-1-5`: a query value more than 100 standard deviations from the context got the wrong decimal exponent in the number tokenizer.

## [v2026.12.02] - 2026-12-02

No change to the extension's code.

### Fixed
- **The DuckDB 2.0 build is in the anofox repository** (`SET custom_extension_repository = 'https://get.anofox.com'`, as the
  README and the getting-started guide already said): until now only the v1.5.6 build was deployed there, so `INSTALL
  anofox_tabfm` failed on DuckDB 2.0. The 2.0 line is built for v2.0.1 (was v2.0.0), the version community-extensions builds
  and the current DuckDB CLI, and the GitHub release assets are named `anofox_tabfm-v2.0.1-<platform>`.
- **DuckDB v1.5.6 binaries carry the release tag as their extension version** (they were stamped with the short commit SHA:
  DuckDB 1.5.6 passes the tag pattern to `git describe --match` with literal quotes, so no tag matched). Same fix as
  anofox-decide.
- A `main` build no longer writes the versioned paths of the anofox repository: only the tag run does, so a later `main`
  run cannot overwrite a release with a pre-tag build.

## [v2026.12.01] - 2026-12-01

### Fixed
- kumo-tabular failed on the CPU and the ggml GPU plugin for tables above ~5000 cells ("ConstantOfShape: op is not implemented"):
  an output too large to fold on the host is now filled on the device.

### Added
- **The CPU extension binaries are release assets** (#114): every GitHub release carries
  `anofox_tabfm-<duckdb version>-<platform>.duckdb_extension.gz` for DuckDB 1.5.6 and 2.0 on linux_amd64, linux_arm64, osx_arm64
  and windows_amd64, with `SHA256SUMS`. Unsigned (`duckdb -unsigned`, then `LOAD` the unpacked file); signed builds still come from
  `INSTALL anofox_tabfm FROM community`. The README says why an older DuckDB can get an old community build.

### Changed
- **Faster on the CPU, with less memory than the ONNX Runtime build** (anofox-ggml-adapter v2026.11.27 and later): the attention of
  exaone-tabular (rank 5) and tabfm-v1-1 (PyTorch's NaN guard, a host-known mask) fuses too, exported RMSNorm and kumo's GELU spelling
  lower to one op each, and a 2-D weight against a batched activation is one matmul. Per call, 1000 rows of 10 features on a 12-core
  CPU, against v2026.11.01 (ONNX Runtime): kumo-tabular-small 0.9-1.1 s (1.1-1.2), causilo 0.8-0.9 s (1.3-1.4), exaone-tabular
  3.9-4.2 s (4.4-4.7), limix-2m 0.8-0.9 s (1.3-1.4), tabfm-v1-1 4.6-4.7 s (4.5-4.7), at 0.3-2.7 GB instead of 1.0-4.8 GB; against
  v2026.11.23 every bundled model is faster (tabpfn-v2 1.1 s instead of 1.7 s, with ~80 MB more for the batch-invariant attention).
- **Attention is fused on the CPU**: the engine lowers the exported scaled-dot-product attention of most bundled graphs (TabPFN
  family, TabDPT, TabICL, LimiX, Nori, Orion-BiX, causilo, and part of TabFM/Kumo/Orion-MSP) to one flash-attention op instead of
  materialising the attention scores. Every graph still matches ONNX Runtime (`tools/ggml_parity/graphs_parity.py`); GPU plugins
  are unchanged.
- **The ggml engine is a shared component now**, `vendor/anofox-ggml-adapter` (github.com/DataZooDE/anofox-ggml-adapter), which
  anofox-decide uses too. Nothing changes for users: the same engine, the same answers. For builds: the submodules are fetched with
  `git submodule update --init --recursive` (ggml is the adapter's submodule), the CMake option is `ANOFOX_GGML_NATIVE` (the old
  `TABFM_GGML_NATIVE` still works) and the profiling switches are `ANOFOX_GGML_PROFILE*` / `ANOFOX_GGML_NO_POOL` (the `TABFM_GGML_*`
  names still work). New ONNX ops are added in the adapter.
- **The GPU plugins come from anofox-ggml-adapter**, on its generic plugin ABI v3 (named input tensors, host-supplied weights by name
  and shape, outputs by name, a layout fingerprint), shared with anofox-decide. The files are renamed: `libanofox_ggml-cuda_plugin.so`,
  `libanofox_ggml-rocm_plugin.so` and `libanofox_mlx_plugin.dylib` (were `libanofox_tabfm_ggml-cuda_plugin.so`,
  `libanofox_tabfm_ggml-rocm_plugin.so`, `libanofox_tabfm_mlx_plugin.dylib`; on Windows no `lib` prefix and `.dll`); the sha256
  sidecars keep their names. `tabfm_download_runtime` / `tabfm_accelerate` download them from the adapter's GitHub release
  (`github.com/DataZooDE/anofox-ggml-adapter/releases`, tag pinned by the adapter). The SQL surface is unchanged (`anofox_tabfm_device`,
  `anofox_tabfm_ep_path`, `tabfm_devices()`, `tabfm_backends()`). A plugin built against another ABI version, including the ABI v2
  plugins of v2026.11.23, is refused by the loader: run `CALL tabfm_accelerate()` again. Device discovery (NVML, KFD, Apple) is the
  adapter's too.
- **tabfm's own plugin sources and their CI are removed** (no user-visible effect): `src/tabfm_ggml_plugin.cpp`,
  `src/tabfm_mlx_plugin.cpp`, `src/tabfm_mlx_graph*`, `src/include/tabfm_plugin_abi.h`, `tools/ggml_plugin`, the
  `gpu_plugins.yml` workflow, `scripts/check_plugin_deps.sh`, `scripts/check_plugin_release_assets.py` and
  `tools/gpu_test/plugin_load_check.c`; the adapter builds, checks and publishes the plugins (docs/BUILDING.md).

## [v2026.11.23] - 2026-11-23

### Removed (breaking)
- **ONNX Runtime is gone from every build.** The `TABFM_FLAVOR=cpu|cuda|rocm|coreml` build switch, the `TABFM_ORT_*` make variables,
  `cmake/ort.cmake` and the `TABFM_WITH_ORT` option are removed; there is one build per platform. ONNX Runtime remains only as Python
  development tooling (the `tools/ggml_parity` goldens and the parity scripts).
- **The ONNX Runtime CUDA plugin** (`libanofoxort_gpu`, the onnxruntime-gpu wheel download, its SONAME patch) and **the MIGraphX ROCm plugin**
  (the `.mxr` compile cache, shape buckets, the ~27 minute first compiles, the per-model ROCm bucket ceilings, the masked graphs and their
  `n_rows` input) are deleted; the ggml GPU plugin replaces both. `tabfm_download_runtime('cuda')` now fetches only the plugin. A plugin file
  left over from an older release is not used: run `CALL tabfm_accelerate()` again.
- **All bundled `resources/graph_migraphx_*.onnx`** are deleted.
- **CoreML** (an in-process ONNX Runtime provider) is gone; MLX serves Apple Silicon.
- **Development tooling of the removed backends** (no user-visible effect): the `graph_invariants.yml` CI workflow and the
  shape-pin tools it guarded (an ONNX Runtime CUDA workaround), the masked MIGraphX export contract (`--contract mask`) in every
  exporter, `tools/gpu_test/equivalence.py`, and the `TABFM_DISABLE_EXTERNAL_DATA` environment variable.
- **`tabfm_devices()` `ep` values** are now `ggml` (cpu), `ggml-cuda`, `ggml-rocm` and `mlx` (were `CPUExecutionProvider`,
  `CUDAExecutionProvider`, `MIGraphXExecutionProvider`, `MlxBackend`).
- **`anofox_tabfm_gpu_precision = 'bf16' | 'fp16'` is refused on `cuda` and `rocm`** (it quantized the MIGraphX program before); those modes
  remain on `mlx`. `fp32` (default, strict: TF32 off and small matmuls padded past ggml's TF32 kernel) and `tf32` (CUDA) are the GPU modes.

### Deprecated
- `SET anofox_tabfm_device = 'coreml'` is accepted, but the first prediction errors, pointing to `CALL tabfm_download_runtime('mlx')` or
  `SET anofox_tabfm_device='cpu'`; `auto` never picks it. `'migraphx'` stays an alias for `'rocm'`.
- `anofox_tabfm_cpu_prepack` and `anofox_tabfm_mxr_source` have no effect (their descriptions start "Deprecated, no effect").
- `tabfm_register_model`'s `classification_migraphx_graph` / `regression_migraphx_graph` are accepted and ignored; GPUs read the
  `*_ext_graph`.
- `tabfm_gpu_precompile` is a warm-up that loads the session and reports `status = 'not needed'`: no backend compiles ahead of time.

### Changed
- **The CPU engine is now ggml, not ONNX Runtime.** The vendored ggml (`vendor/ggml`, a git submodule) runs all bundled graphs: every one of the 72 ops is lowered to a
  ggml graph and checked against ONNX Runtime (455 per-op goldens, all 45 bundled graphs, Nori 1.5 on its real weights). A default CPU build no longer links or downloads ONNX
  Runtime; the ONNX Runtime CPU engine is removed (and, below, every other ONNX Runtime build). Warm Nori 1.5 is within about
  1.2x of ONNX Runtime at 200 rows and faster at small sizes. The x86 build needs AVX2, FMA, F16C and BMI2 and refuses to run (naming the way out) on an older CPU.
  The vcpkg ONNX Runtime port (and its `ort-vcpkg` feature) and the `TABFM_CPU_ENGINE` option are removed. Differences you can see: out-of-range `Gather` indices give NaN where ONNX Runtime raised, and one loaded model runs one prediction at a time. See docs/GGML_PLAN.md.
- **Much less CPU memory for large contexts.** `mitra` (15 features) peaks at about 1.0 GB with 1,000 context rows, 2.0 GB with 2,000
  and 5.5 GB with 4,000, where ONNX Runtime needed 3.5 GB, 6.8 GB and over 15 GB (#107). The context cache's second session costs about
  +200 MB for `tabicl-v2` (was +300 MB). The docs carry the new figures.

### Added
- **The ggml GPU plugin serves CUDA and ROCm** (`src/tabfm_ggml_plugin.cpp`, built by `tools/ggml_plugin`): the CPU engine on a GPU, and the only
  lane for both devices. Release assets `libanofox_tabfm_ggml-cuda_plugin.so` and `libanofox_tabfm_ggml-rocm_plugin.so` with sha256 sidecars
  (`ggml-cuda_plugin.sha256`, `ggml-rocm_plugin.sha256`), fetched by `CALL tabfm_download_runtime('cuda'|'rocm')` or `CALL tabfm_accelerate()`
  (`.github/workflows/gpu_plugins.yml`). The CUDA plugin is built for sm_75..sm_120 with the CUDA runtime and cuBLAS linked statically, so it needs
  only the NVIDIA driver (`libcuda.so.1`); the ROCm plugin is built for gfx1030/1100/1101/1102/1150/1151/1200/1201, gfx90a and gfx942 and uses the
  system's ROCm 6.4+ HIP, hipBLAS and rocBLAS. It reads the plain ext graph, so one graph serves both vendors; BF16 checkpoints (`tabfm-v1-1`)
  are upcast to float32 on upload; it checks free VRAM before uploading and a model that does not fit fails at load naming `CALL tabfm_unload()`,
  `anofox_tabfm_max_sessions` and `SET anofox_tabfm_device='cpu'`. Verified on Nori 1.5 against ONNX Runtime on ROCm (Radeon 890M and RX 9070 XT)
  and CUDA (RTX 4090), end to end through SQL. An explicit `cuda`/`rocm` request without the plugin names the missing file and
  `tabfm_download_runtime`. See docs/api/04-gpu.md.
- **Ext graphs for `exaone-tabular` (both tasks) and `nori-30m`**, so every built-in model ships one.
- **`nori-1-5`** (Synthefy Nori 1.5, "Model v3", Apache-2.0 for code and weights, ungated): the second
  REGRESSION-ONLY built-in, ~20.8 M parameters, a two-phase encoder (9 cell layers at width 128, 12 row layers
  at width 256). The engine reads the released `nori.pt` natively (`{model_config, model_state_dict,
  inference_config}`, no EMA copy); the 999-quantile head is reduced in-graph to its mean and the engine runs
  one forward on the raw table. `tabfm_generate` refuses it and `tabfm_impute` fills numeric columns only.
  Verified on the real weights on the CPU, on CUDA and ROCm (the ggml GPU plugin, reading its ext graph
  `graph_ext_nori15_regression`) and on MLX (Apple M3). Its recommended limits are 2,000 rows
  and 100 features, one at a time (CPU memory grows with rows² x features, about twice Nori-30M's). See
  docs/REAL_MODELS.md.
- **`tools/export_nori` exports Nori 1.5**: patch 5 (drops `int(eval_pos)` from `PromptQuantilePLEEncoder`)
  and patch 6 (`nn.ReLU` becomes `clamp(x, min=0)`, keeping the graph inside MLX's op set), beside the four
  patches shared with `nori-30m`; an offline fixture and `tools/export_nori/tests/test_real_weights_v15.py`.

### Fixed
- **A CPU prediction no longer runs on one core on machines with more than 64 CPUs.** DuckDB pins its worker threads there, and the ggml
  thread pool inherited the calling thread's single-core affinity (a 0.4 s prediction took 19 minutes on a 96-core server); the pool now
  uses the process's CPU set.
- **ROCm devices are usable for every architecture the ggml ROCm plugin is built for** (gfx90a, gfx942, gfx1030, gfx1100-1102,
  gfx1150/1151, gfx1200/1201), no longer MIGraphX's allowlist (the gfx1150 iGPU, for one, was refused before). A card outside that list is
  `usable = false`, so `'auto'` picks the discrete card over an unsupported iGPU, and asking for it by name says what is supported.
- **`nori-30m` runs on MLX**: the MLX graph interpreter implements `Relu` (its ext graph, new in this release, uses it).
- **MLX names the way out like the other GPUs.** `anofox_tabfm_gpu_precision = 'tf32'` on `mlx` is refused before the plugin loads, naming
  `SET anofox_tabfm_gpu_precision='fp32'` (it failed inside the plugin with no fix); a registered model without an ext graph is told to
  register `<task>_ext_graph` instead of to make its weights directory writable.
- **A failed prediction no longer leaks the rows of the predictions beside it.** When one branch of a query failed while predicting (for
  example a `tabfm_cross_validate` fold whose target has more values than the model has classes), DuckDB dropped the other branches'
  aggregate states without their destructor: their row buffers leaked in every build, and a debug build aborted at exit. The buffers are
  now owned by the query that created them and freed with it.
- **CUDA devices need compute capability 7.5 or newer**; an older card is listed `usable = false` instead of failing
  in the plugin.
- **`tools/gpu_test/runpod_run.py` talks to RunPod REST v2** (#112): it moved from the dead
  `rest.runpod.io/v1` to `api.runpod.io/v2`.
- **`medae` and `f1` error paths no longer leak** (#111), and the `tabfm_accelerate` message for the CPU case
  is reworded (#111).

## [v2026.11.17] - 2026-11-17

### Added
- **`keep := [...]` on `tabfm_classify` / `tabfm_regress`** (#98): columns passed through to the result
  unchanged and never used as features, so a row key comes back without becoming a model input. A kept
  column may exist in the `test` relation only (it is exempt from the feature-column check), may have any
  type, and is not part of the context-cache key. A misspelled name, the target, or a name also in
  `features := [...]` is an error naming the fix.
- **`keep := [...]` on `tabfm_impute`**: the same pass-through for imputation. A kept column (a row key) is
  returned unchanged, a NULL in it stays NULL, and it neither conditions the fills nor is filled. A name that
  matches no column, or is also in `columns := [...]` or `features := [...]`, is an error. `tabfm_generate`
  has no `keep`: a synthetic row has no source row.
- **Claude Code plugin** (`plugins/anofox-tabfm`, marketplace `.claude-plugin/marketplace.json`): five skills,
  `anofox-tabfm-predict`, `-models`, `-evaluate`, `-generate` and `-gpu`, covering the full SQL surface.
  Install with `/plugin marketplace add DataZooDE/anofox-tabfm` and
  `/plugin install anofox-tabfm@anofox-tabfm`; docs/guides/06-claude-code.md.
- **`make check-docs`** (`scripts/check_doc_snippets.py`, ported from anofox-forecast): every ```` ```sql ````
  example in README.md, docs/api, docs/guides and the skills runs against the built extension, with the
  weight-free TabPFN fixture registered under each model id the example names; every `tabfm_*` /
  `anofox_tabfm_*` name must be a registered function or setting and every model id a built-in; the model
  tables in the README, docs/api/02 and the models skill must list every built-in model; the plugin version
  must agree across plugin.json and the skills and not lag the latest release tag. It runs on every pull
  request against the linux_amd64 artifact (`_docs_check.yml`, not a deploy prerequisite), and its no-build
  half in seconds (`docs_static.yml`, `make check-docs-static`). `scripts/bump_plugin_version.sh` sets the
  plugin version at a release.
- **Context cache for `tabicl-v2`, on by default (#37, docs/CONTEXT_CACHE_PLAN.md Phase 1).** The labelled
  context is encoded once and reused across calls: once a context is kept (on its second sighting), later
  calls against the same support rows run the query rows only. Through `tabfm_classify` / `tabfm_regress` on
  the CPU (H = 100, medians of 10, shared machine) a warm call costs 5.3-26x less CPU time than the combined
  graph, and a call against a new context costs about the same as before (0.79-1.15x). Exact: every output row, context rows included, equals the
  combined graph's (real weights: 0 label differences, |Δlogit| ≤ 1.9e-05; regression |Δ| ≤ 2.8e-06 x std(y)).
  - The key is the preprocessed support rows and labels themselves: a 64-bit hash finds a candidate, a full
    compare accepts it, so a changed table misses rather than answering stale.
  - `anofox_tabfm_context_cache_memory` (default `'256MB'`, instance-wide, read when a statement runs) bounds
    the cached contexts per loaded model, least recently used first; a context larger than the budget serves
    its own call and is dropped. 256 MB rather than 1 GB: a 500-group aggregate of single-use 64-row contexts
    left 1.0 GB of contexts resident at 1 GB (RSS 1.72 GB vs 0.58 GB with the cache off) and 0.25 GB at 256 MB
    (RSS 1.15 GB).
  - **A context is kept the second time it is seen** (`anofox_tabfm_context_cache_admit`, default `'second'`;
    docs/CONTEXT_CACHE_PLAN.md Phase 1b). The first sighting encodes it, answers identically, serves every
    `query_batch` pass of its call from that one encode, and drops it. Sightings are a bounded LRU of 4096 key
    hashes per loaded model, never the rows. A 500-group aggregate of single-use contexts now leaves none
    resident: RSS 0.97 GB, against 1.18 GB when every context is kept and 0.73 GB with the cache off; the rest
    is the second ORT session. The warm call is unchanged (10-32x less CPU than the combined graph) but now
    comes on the third call. `'first'` keeps every context at once, for a context you know you will reuse.
    The setting is instance-wide like the budget.
  - `tabfm_models()` gains `context_cache` (the cached session's row) and `context_bytes`, `context_entries`,
    `context_hits`, `context_misses` (lookups, one per call), and `context_first_seen` (misses whose key had
    not been seen recently; under `'second'` they were not kept).
  - The key stays the support rows *in order*: a reordered table misses. An order-independent key was built
    and measured, and not shipped. On the real weights the combined graph's own answers move by up to 1.6e-4
    in log-probability (5e-5 x std(y)) when the support rows are shuffled, which is above the cache's
    exactness bound, so a cross-order hit would not equal the kill switch's answer for the caller's order.
  - `opts := MAP{'query_batch': 'N'}` scores a call's test rows N at a time against one encoded context, looked
    up once per call, so bounding peak memory no longer costs a re-encode per chunk (for models without the
    cache each batch still re-runs the context). Keep N in the hundreds: each pass has a fixed cost.
  - The cached (split) session sits beside the combined one, so generation, imputation and connections with
    the kill switch on do not evict it. A model with the cache on holds both ORT sessions (about +300 MB for
    `tabicl-v2`).
  - `resources/` bundles the pair for both tasks (`graph_{prepare,query}_tabicl_<task>.onnx` + maps).
    `tools/export_tabicl --split-context` now writes this pair (`kv.py`): prepare emits each ICL layer's
    support keys/values and the context rows' own outputs, query takes no `y`; the regression pair carries the
    target scaler and returns the shipped graph's point estimate. `gate_context_cache` is the real-weight ship
    gate.

### Changed
- **Docs list all 23 built-in models.** The README and docs/api/02 tables, the README feature list and the
  "which one to start with" table in docs/guides/02 stopped at 13: mitra-v2, tabdpt-v1-3, tabpfn-v3-5,
  tabpfn-v3-5-fast, tabfm-v1-1, nori-30m, exaone-tabular and the three Kumo-Tabular sizes were missing.
- docs/api/01: `is_training` is in the train / test output too. docs/api/07: the summary row of
  `tabfm_cross_validate` is `fold_id = -1`.
- **A `test` relation may contain the target column.** Its values are ignored (they never reach the model and
  come back `NULL`), so a labelled holdout is passed as it is. Before, the call failed with a `UNION (ALL) BY
  NAME` duplicate-name binder error that named no fix.
- **`tabfm_cross_validate`: neither the fold id nor the row key is a feature any more.** Every fold's
  context and test rows carried the internal `_cv_fold_id` column as a feature, with the held-out fold's
  value in every test row and in no context row, and the `row_key` was a feature too. Both now pass through
  with `keep`, so each fold equals a hand-written `tabfm_fold_assign` loop that drops them: CV scores change.
  `task` is validated (`'classification'`, the default, or `'regression'`, any case); `'auto'` or a typo
  used to run a classification silently.
- **Docs: `tabpfn-v3-5` and `tabpfn-v3-5-fast` run on CUDA** (since #95); docs/api/02 and docs/api/04 still
  listed them as refused. Generation examples leave numeric keys out (a numeric id is generated like any
  number, so it duplicated real keys) and append with fresh keys; `column_order` applies to
  `tabfm_generate` only.
- **The class-ceiling error names the regression fix for a numeric target** (`'price' is DOUBLE: to predict
  a quantity use tabfm_regress (in tabfm_cross_validate: task := 'regression')`).
- **`anofox_tabfm_accept_hf_license`'s description lists the gated models from the registry**, so it no longer
  misses newer ones (it named only tabfm-v1, the tabpfn-* models, causilo and limix-2m).
- **`anofox_tabfm_context_cache` defaults to `true` and is now the kill switch.** A session `SET` applies to
  statements bound after it; `SET GLOBAL ... = false` also stops prepared statements. It serves exact pairs
  only: the prepare graph emits `context_logits` and every state tensor the query graph reads, and the combined
  graph takes nothing beyond `(x, y)`; any other pair is ignored and the combined graph answers. A first-generation pair from the old `--split-context` (no
  `context_logits`, context rows scored without their own labels) is no longer served: the combined graph
  answers instead. GPU sessions (CUDA, ROCm, MLX) bypass the cache and run as before; naming a GPU device with
  the cache on no longer refuses because of the cache.
- The `anofox_tabfm_max_memory` refusal names `query_batch` and `anofox_tabfm_context_cache_memory` as
  remedies.
- **Every built-in model's weights are pinned to a fixed Hugging Face commit instead of `main`** (and so are the
  file URLs): mitra, mitra-v2, tabpfn-v2, tabpfn-v2-5, tabpfn-v2-5-real, tabpfn-v3, tabpfn-v3-5,
  tabpfn-v3-5-fast, tabicl-v2, orion-msp, orion-bix, tabdpt, tabdpt-v1-3 and tabfm-v1, the way tabpfn-v2-6 was in
  v2026.11.01. Each pin is the commit whose LFS object hashes to the weights the graphs, tensor maps and GPU
  header shas were made from; every declared byte count matches what that commit serves (no other latent size
  bug like 2.6's turned up), and the entries that declared none now do (tabpfn-v2, tabpfn-v3's regressor,
  tabicl-v2, tabfm-v1's regressor). A registry test asserts that every built-in names a commit, fetches from
  it, and declares each file's size. An upstream re-upload can no longer be refused at download time or paired
  with graphs made for another upload.
- **Existing caches download once more**: the cache directory is `<repo>@<revision>`, so a directory written
  under `...@main` is no longer found. `python3 tools/migrate_cache_revisions.py` (dry run by default, `--apply`
  to rename, `--sha256` to also hash) renames each `@main` directory whose weights match the pinned sizes, which
  keeps converted files and compiled graphs; it never overwrites a pinned directory. The `convert_weights.py`
  scripts (tools/export_tabpfn, export_tabicl, export_orion_bix, export_orion_msp) download from the pinned
  commit and write into the pinned directory, and the tools/ tests and docs that read the developer cache name
  it too.
- **`tabpfn-v2`, `tabpfn-v2-5` and `tabpfn-v2-5-real` still need `tools/export_tabpfn/convert_weights.py`**, now
  stated precisely (docs/REAL_MODELS.md, RealTabPFN-2.5): besides renames, the released checkpoints store each
  attention block's q/k/v as one `_w_qkv` `[3, H, D, E]` and the output projection as `_w_out` `[H, D, E]`, which
  the graphs read as `[H*D, E]` slices and as the transpose of the reshaped `_w_out`. A transpose reorders values,
  which `"ckpt_aliases"` and `"complete"` cannot express. `test/sql/tabfm_fresh_download_convert.test` pins that
  they download at the declared size and then refuse with the conversion hint.
- Fresh-download coverage (`TABFM_REAL_WEIGHTS=1`, empty cache, CPU): `tabfm_fresh_download.test` adds tabicl-v2
  and tabpfn-v3; new `tabfm_fresh_download_safetensors.test` covers mitra, mitra-v2, tabdpt, tabdpt-v1-3,
  tabpfn-v3-5 and tabpfn-v3-5-fast; new `tabfm_fresh_download_convert.test` covers the three above.
- **`anofox_tabfm_context_cache`: a prepare graph may now emit `context_logits`**, the context rows' own
  logits computed as the combined graph computes them. When it does, the split path takes the fitted values
  from it instead of a second query pass over the support rows, so every output row equals the combined
  graph's and a cache miss no longer pays that pass. No shipped model has a pair yet; the setting stays off by
  default. Design and the tabicl-v2 spike behind it: docs/CONTEXT_CACHE_PLAN.md (#37).
- **`tabfm_gpu_precompile` says what it did.** Four columns join the original five: `model` (the model the
  call resolved), `bucket_rows` and `bucket_features` (the padded MIGraphX bucket the shape lands in; `NULL` on a
  device without buckets) and `seconds`. `status` is now `compiled` (a new `.mxr` was written), `cached` (the
  bucket was already built, in memory or on disk) or `not needed` (CPU, CUDA, MLX: nothing compiles per shape);
  it used to be `compiled` everywhere, including the CPU. `device` is the device that serves the model
  (`rocm:0`), not the setting (`auto`). `test/sql/tabfm_rocm_precompile.test` (`TABFM_ROCM=1`, weight-free)
  pins the ROCm side.

### Fixed
- **Mitra regression was shrunk toward the mean.** The engine z-scored the regression target, but Mitra's
  released regressor was trained on targets min-max scaled to [0, 1] (autogluon's `normalize_y`). On a
  noise-free linear target upstream's own forward gives R2 0.61 and slope 1.87 (truth on prediction) with a
  z-scored target and 0.999 / 1.005 with a min-max one; the engine now gives 0.999 / 1.007. The built-in `mitra`
  entry uses the new `mitra_v1_minmax` profile, so classify, regress, impute and every GPU backend get the fix.
  `mitra-v2` was not affected: its graph min-max scales the target itself.
  This also removes the +0.34 sd mean offset on noisy targets reported in #110 (now 0.000 sd, slope equal
  to mitra-v2's); a noisy-target bias and slope check joins the real-weights tests.
- **Docs: CPU memory of `mitra` and what `anofox_tabfm_max_memory` does** (#107). The README, the models and
  predict skills and docs/api/02 state that mitra's memory grows with the square of the context rows (about
  3 GB per 1,000 rows at 15 features), and that `max_memory` guards only shapes (rows x features) it has
  measured before, so the first call of a new size is unguarded.
- **Docs: order the context for the cache, and what `query_batch` costs.** Measured at `threads = 8`: a context
  filtered from a 2M-row table without `ORDER BY` never hit the `tabicl-v2` cache (0 of 5 calls), with `ORDER BY`
  it hit from the third call (1.8 s to 0.09 s). `query_batch` re-runs the context per batch for every other
  model: 2.4x the CPU time for `mitra` at 250, 4.1x at 100. The predict and models skills now say to always
  `ORDER BY` the context.
- **Fitted values (`is_training` rows) are fitted values for every model.** For tabfm-v1, tabfm-v1-1,
  tabicl-v2 and kumo-tabular-small/-medium/-large a context row's own output was not what the model answers
  for that row: their graphs mix a context row's label into its own representation and decode it with a head
  trained only on rows without one. On an 80-row noisy table the context rows' `yhat` correlated -0.58
  (tabicl-v2), -0.77 (kumo small) with the target, and classified 34-45% of them correctly (kumo, tabfm-v1-1).
  The engine now scores those models' context rows a second time as queries: +0.90 / +0.69 and 84-100%. Query
  rows are bit-identical either way. Only the single-relation form pays the extra pass (S more rows); the
  two-table form, window calls, `tabfm_impute` and `tabfm_generate` do not, and `opts := MAP{'context_values':
  'false'}` turns it off. A registered model declares the need with `fitted_second_pass` (manifest field and
  `tabfm_register_model` argument). `tabfm_compare_models` scores fitted rows, so its tabfm-v1 RMSE changes.
- **A cache holding an older conversion of a checkpoint is no longer refused on the GPU.** For a model that
  ships a `.ckpt`, the bundled GPU graphs read the `model.safetensors` converted beside it, and only
  `tabfm_download` ran that conversion. A predict, `tabfm_gpu_precompile` or `tabfm_backends()` compared the
  cached file's header with the graph's pinned one and refused a stale file with `it declares no
  migraphx_graph and the bundled GPU graph does not match its weights`, advice that could not help. Resolving
  the model now rewrites a missing or stale converted file from the checkpoint first (only when the result has
  exactly the pinned header; a failed attempt is remembered per file sizes, so the checkpoint is read once).
  When the checkpoint cannot produce it, the refusal names the stale file and says to re-run
  `tools/export_*/convert_weights.py`, or to delete the file and `CALL tabfm_download` when the checkpoint is
  gone. TabPFN v2 / 2.5, where a ROCm probe found this on 2026-11-12, are that case: their graphs want the
  Python script's split and transposed attention weights, so for them only the message changes. A cache that
  will not take the rewritten file (read-only, full) is reported as that, with the write error. Concurrent
  queries convert once (one at a time per process, a per-process temp name), so none can publish a truncated
  file.
- **`tabfm_generate` no longer mixes clusters across a gap in a continuous column.** A quantile bin could
  straddle an empty stretch (iris petal length: nothing between 1.9 and 3.0), and a value is drawn from all of
  the bin's observations, so a setosa row came out versicolor-sized or inside the gap: generated setosa petal
  length sd 0.51 vs a real 0.17, with every model. A gap wider than an average bin (never wider than a tenth of
  the range) is now always a bin edge when both sides hold a cluster, and no draw interpolates across one. Iris
  setosa now 1.45 ± 0.19 (real 1.46 ± 0.17) with mitra and tabpfn-v2-6; wine is unchanged. A column with a few
  distinct levels gets one bin per level and is drawn at those levels.
- **LimiX-2M on ROCm no longer aborts DuckDB on a large table.** At 3000 rows x 100 features (the 4096 x 128
  bucket), the sample attention's score tensor is 24.4 GiB. MIGraphX's compile could not allocate it on a 16 GiB
  GPU, and its `hip.cpp:155` assertion killed the process, for both tasks. LimiX buckets larger than the largest
  one measured to work (4096 x 16, which admits 2048 x 64, 1024 x 256 and 512 x 512 too) are now refused before
  the compile. A predict raises an error naming the bucket and `SET anofox_tabfm_device = 'cpu'`.
  `tabfm_gpu_precompile` returns `status = 'refused'` with the reason in a new `reason` column. `tabfm_backends()`
  states the ceiling. GPUs with less VRAM get a proportionally lower ceiling. Diagnosis, measurements and a
  four-node MIGraphX reproducer: docs/archive/ROCM_SINGLE_EVAL_POS.md "LimiX-2M bucket ceiling",
  tools/gpu_test/repro/migraphx_attention_oom.py.
- **`tabpfn-v3` classification works from a fresh download.** Its `.ckpt` also stores `regression_borders`, which
  the classification graph does not use; the CPU offered it to ORT under the `m.` fallback name, so every
  prediction failed ("Failed to find existing initializer with name m.regression_borders") unless the cache
  already held `convert_weights.py`'s output, and `tabfm_download` wrote no GPU file. The classification tensor
  map now declares `"complete": true`: the CPU reads the `.ckpt` with no Python step, and `tabfm_download` writes
  the GPU `model.safetensors` byte-identical to `convert_weights.py`'s (the regressor already did).
  `tools/export_tabpfn` keeps a map's `"complete"` and `"ckpt_aliases"` when it re-exports.
- **TabPFN-3.5 and TabPFN-3.5-Fast now run on CUDA, and are no longer refused there.** Their ext graphs failed
  inside ONNX Runtime 1.29's CUDA execution provider: in a CUDA session ORT gives the CPU buffer of one live
  shape tensor to another, so `node_expand` received `{170, 1, 170}` instead of `{170, 1, 5}`. ORT 1.31.1 fails
  the same way. The workaround is the same kind as issue #21: `tools/pin_cuda_shape_operands.py` names every
  shape-computation tensor as a graph output, so its buffer is never reused (`make_external_graph.py
  --pin-cuda-shapes`; CI checks it). Tested with plain `onnxruntime-gpu` 1.29.0 (the runtime the plugin bundles)
  on an RTX 4090 and an RTX 3090: all four graphs run at 7 shapes. With the real weights in fp32, 3.5-Fast and
  3.5 both give 0/160 query-label differences, max prob diff 8.8e-06 / 3.2e-06, and regression max abs
  1.8e-05 / 4.0e-05. CPU results are bit-identical; weights layout and header shas are unchanged.
  `CudaKnownWrong` now lists nothing. Not yet re-run through the extension with `cuda_catalog.sh`. Draft
  upstream issue: docs/archive/UPSTREAM_ORT_ISSUES.md, Draft 3.

### Known issues
- **ROCm: models without a measured bucket ceiling can still abort DuckDB on a large table**, as in
  v2026.11.01 (for example `nori-30m`). The per-model ceilings ship in a later release. Until then, keep ROCm
  calls of those models small, or run them on the CPU. CPU, CUDA and MLX are not affected.

### Documentation
- docs/api/04-gpu.md "ROCm compile time": cold-compile time, warm call against the CPU, VRAM and CPU agreement
  per shape bucket for the five newest masked ROCm graphs (`tabicl-v2`, `limix-2m`, `orion-bix`, `orion-msp`,
  `causilo`), measured on a gfx1201 with the real weights, and how to precompile the buckets you use.

## [v2026.11.01] - 2026-11-01

### Added
- **ROCm serves `tabicl-v2` and `limix-2m`** (classification and regression) through a second, masked graph per
  task (`x, y_full, train_size, d, n_rows`; tools/export_tabicl and tools/export_limix `--contract mask`),
  bundled beside the positional CPU/CUDA graphs and keyed to the same weights. On a gfx1201 (100 x 8, fp32):
  0/100 label differences from the CPU for both models; regression max |diff| 4.4e-5 (TabICL) and 3.5e-4
  (LimiX, scale 7.9); warm calls 0.02 s against 0.11-0.14 s on the CPU; cold compile 3-4 min per task and
  bucket. LimiX's graph reads the `model.safetensors` that `tabfm_download` writes beside the checkpoint.
- **ROCm serves `orion-bix` and `orion-msp`** (classification). Both read the train/test split from `len(y)`,
  which a fixed-shape MIGraphX compile cannot bucket, so each now bundles a second, masked graph
  (`tools/export_orion_bix`, `tools/export_orion_msp`: `--contract mask`) that takes the split and the feature
  count as values. On a gfx1201 with the real weights: 0/100 label differences against the CPU for both; first
  compile per bucket 2.2 / 4.3 minutes; warm 0.017 s / 0.023 s against 0.12 s / 0.31 s on the CPU. They read the
  same `model.safetensors` as the CUDA graphs, which `tabfm_download` already writes.
- **`causilo` on ROCm (MIGraphX)**, classification and regression: a second, masked graph per task
  (`x, y_full, train_size, n_rows, d`; `tools/export_causilo --contract mask`) replaces the positional split, so
  MIGraphX can compile it per shape bucket. On gfx1201 with the real weights: 0/100 label differences from the CPU,
  regression max |diff| 3.6e-5; ~13-16 min first compile per task and bucket; warm ~0.05 s vs ~0.2 s on the CPU.
  See docs/archive/ROCM_CAUSILO_PLAN.md.
- **The whole built-in catalog is checked on `mlx` against the CPU with the real weights**
  (`test/sql/tabfm_mlx_real_models.test`, Apple M3, 100 rows). All 40 model x task pairs that ship an ext graph agree:
  0/100 label differences for every classifier, regression max |diff| at most 1.3e-4 (mitra-v2: 1.0e-3) and corr
  > 0.9999999. `exaone-tabular` and `nori-30m` ship no ext graph, so `mlx` refuses them (the test asserts it). No
  model is refused as known wrong.

### Fixed
- **`tabpfn-v2-6` downloads and runs on a fresh machine, with no Python step.** The regressor's manifest byte
  count (51955328) matched no Hugging Face revision, so `tabfm_download` refused it everywhere; both tasks are
  now pinned to revision `24148873` (the 2026-04-02 config update), so an upstream re-upload cannot break it
  again. The cache directory moves from `Prior-Labs__tabpfn_2_6@main` to `...@24148873...`, so existing
  caches download once more. The regressor's `.ckpt` also stores its borders as `criterion.borders`, where
  the graph reads `regression_borders`: tensor maps gain an optional `"ckpt_aliases"` object, which the CPU
  path and `tabfm_download` apply, so the CPU reads the `.ckpt` directly and the GPU `model.safetensors` is
  written natively (byte-identical to `convert_weights.py`'s).
- **MLX: TabDPT classification (v1.2 and v1.3) and orion-msp now agree with the CPU, and are no longer refused
  on `mlx`.** No op was misinterpreted. MLX's Transpose and Slice return strided views, and the graph
  interpreter copied its output, and the integer operands it reads to host (shapes, axes, indices), in
  storage order rather than index order. tabdpt's classification graph ends in `Slice(Transpose(...))`, so
  every probability was a scrambled one (63-66 of 100 labels differed); orion-msp read a strided integer
  operand (9 of 100). Both reads are now made contiguous first. On an Apple M3 with the real weights all three
  give 0/100 label differences, and `auto` serves them on `mlx`.
- **MLX: `limix-2m` runs on `mlx` and agrees with the CPU; it had never been run on a Mac.** Two graph-interpreter
  bugs, each with a weight-free fixture test: integer `Div` was a true division (ONNX Runtime truncates), so a Slice
  end computed as `2 * ((H + 1) / 2)` came out `H + 1` and neither task ran; and float64 initializers and constants
  were handed to MLX as float32, reading each double as two garbage floats, so regression disagreed (max |diff|
  1.74, corr 0.9938 over 100 rows). With both fixed: 0/100 labels, regression max |diff| 1.1e-5.
- **TabPFN-3.5 and TabPFN-3.5-Fast are refused on CUDA by name** (`CudaKnownWrong`). Measured on an RTX 4090,
  both graphs fail inside ONNX Runtime 1.29's CUDA execution provider on both tasks (it reproduces with plain
  `onnxruntime-gpu` 1.29.0 at every optimisation level), so `device := 'auto'` picked CUDA and then errored.
  `auto` now serves them on the CPU and `tabfm_backends()` gives the reason.

### Verified
- **The whole catalog on CUDA** (RTX 4090, the released v2026.10.31 extension and CUDA plugin): every model
  CUDA serves agrees with the CPU on 100-row tables (36 model×task pairs, 0 label differences, regression max
  abs diff ≤ 6e-5), including the 12 never run on CUDA before (`limix-2m`, `causilo`, `tabpfn-v2-5-real`,
  `tabpfn-v2-6`, `tabdpt`, `orion-msp`, `mitra-v2`, `tabdpt-v1-3`, `tabfm-v1-1`, the three Kumo sizes).
  `nori-30m` and `exaone-tabular` are refused (no ext graph). Reproduce with `tools/gpu_test/cuda_catalog.sh`
  (`scenarios/cuda_catalog*.sql`).

## [v2026.10.31] - 2026-10-31

### Added
- **Google TabFM 1.1 (`tabfm-v1-1`)**, classification and regression: the v1 architecture at embed_dim 128
  (410 M parameters, 0.82 GB BF16 per task, against 6.56 GB for v1), non-commercial like v1. Serves on CPU and on
  ROCm (MIGraphX), whose graphs now Cast BF16-stored weights in-graph. `tabfm-v1` is unchanged.
- **`mitra-v2`: Mitra-v2 (AWS AutoGluon, Apache-2.0, ungated) as a new catalog entry beside `mitra`.** The
  classifier is a drop-in (byte-identical safetensors header), so it runs mitra's bundled graphs on the v2
  weights; the regressor's new 1,000-bin distributional head gets its own graph that min-max scales and
  bins the target in-graph and returns the mean of the bin distribution. Wider size regime (32,768 rows,
  256 features). CPU and ROCm. In-context only: the card's numbers use 50-step fine-tuning with bagging.
- **`tabdpt-v1-3`: TabDPT v1.3 (Layer 6 AI, Apache-2.0, ungated) as a new catalog entry beside `tabdpt`.**
  Re-exported for v1.3's per-task y-encoders (`tools/export_tabdpt --config real13`); one 252 MB file serves
  both tasks and lives under `tabdpt1_3/` so it cannot overwrite v1.2's. CPU and ROCm. A tensor map may now
  list `unused_by_graph` checkpoint tensors, which the engine skips at injection (needed when one weights
  file serves two graphs that read different subsets of it).
- **TabPFN-3.5 and TabPFN-3.5-Fast** (`tabpfn-v3-5`, `tabpfn-v3-5-fast`; Prior Labs, non-commercial
  `tabpfn-3-5-license-v1.0`, gated like `tabpfn-v3`). Classify and regress on CPU, CUDA (ext graph) and ROCm
  (bundled MIGraphX graphs), read straight from Prior Labs' safetensors with no conversion step; one file per
  variant serves both tasks. A tensor map can now declare `"complete": true`, so a weights file may carry tensors
  a task's graph does not use. See docs/REAL_MODELS.md.
- **`nori-30m`** (Synthefy Nori-30M, Apache-2.0, ungated): the first REGRESSION-ONLY built-in. The engine
  reads the released `nori.pt` natively (the checkpoint reader now prefers `ema_state_dict`); the 999-quantile
  head is reduced in-graph to its mean. `tabfm_classify` is refused and the error now names the models that do
  classify. ROCm is served through a second, masked graph, which reads the `model.safetensors` that
  `tabfm_download` writes beside the checkpoint.
- **`exaone-tabular`** (LG AI Research EXAONE Tabular v1, classify + regress): non-commercial weights (EXAONE
  AI Model License 1.2 - NC), gated by `anofox_tabfm_accept_hf_license`. Plain attention in place of
  upstream's pinned FlashAttention; labels identical to upstream's single forward on iris and wine. ROCm is
  served through a second, masked graph per task (0/100 label differences against the CPU on a gfx1201).
- **NVIDIA Kumo-Tabular, three sizes: `kumo-tabular-small`, `-medium`, `-large`** (classify + regress).
  Weights OpenMDW-1.1: commercial use permitted, no licence gate; the agreement and NVIDIA's notice ship in the
  binary and show in `tabfm_list_models()`. The `.pt` checkpoints run on the CPU with no conversion, and
  `tabfm_download` writes the `model.safetensors` the bundled CUDA/ROCm graphs need. One estimator, up to 10
  classes, 5,000 rows. See docs/REAL_MODELS.md.

- **`tabfm_download` writes the GPU weights of `nori-30m` and the Kumo models itself**: the `model.safetensors`
  beside the checkpoint that their bundled CUDA/ROCm graphs read by offset, byte for byte what
  `tools/export_*/convert_*_weights` write, and only when its header matches the one the graphs pin. The Python
  step is no longer needed.
- **`tabfm_list_models()` gains an `attribution` column**: the notice each model's licence asks users to keep
  (it was in the registry but shown nowhere). For Kumo-Tabular it includes the OpenMDW-1.1 agreement, which
  the binary now carries because the bundled graphs may be a portion of the Model Materials; see
  `THIRD_PARTY_NOTICES.md`.

- **MLX serves Kumo-Tabular (all three sizes) and TabDPT regression.** The graph interpreter gains
  `ConstantOfShape` and `ReduceProd`; on an Apple M3 with the real weights they agree with the CPU (0/100 label
  differences, regression within 5e-5). TabDPT classification (63-66/100 labels differ) and orion-msp (9/100)
  also run now but disagree, so they are refused on `mlx` by name, with the reason in `tabfm_backends()`, and
  `auto` serves them on the CPU.

### Changed
- **Documentation restructured**: a short README in the anofox-forecast / anofox-decide layout, with guides
  under `docs/guides/` and API pages under `docs/api/`, `docs/BUILDING.md` and a labelled index in
  `docs/README.md`. Old README anchors still resolve. Factual fixes made while moving: every introductory
  snippet names `model := 'mitra'` (downloading a model does not select it); the gated models are the eight
  the registry gates, and the License section names every non-commercial model and both attribution duties;
  `auto` device routing and the `anofox_tabfm_max_sessions` scope follow the settings' own descriptions;
  `tabfm_load` is described as a presence check; one ROCm compile time per model; `n_estimators` (only 1)
  and `context_rows` (accepted, no effect) described as they behave.

### Fixed
- **Kumo-Tabular classifiers gave wrong answers on the CPU from a fresh download.** NVIDIA's classifier `.pt`
  files store `row_embedding.y_emb.weight` and `icl_block.y_emb.weight` as transposed views, and the native
  checkpoint reader ignored strides, so the CPU fed those embeddings in the wrong order: kumo-tabular-small
  classified a 3-class probe at 28-34% instead of 94%. Caches that also held a converted `model.safetensors`
  (which the engine prefers) were unaffected, which is how it passed review. The reader now gathers every
  strided view in index order; a fixture checkpoint saved with transposed views pins it.
- **A plugin from an older release no longer crashes the host.** A MIGraphX plugin from before the `n_rows`
  input left it unbound; MIGraphX then failed inside its run call and reported it by writing to `std::cerr`
  from a worker thread, which segfaulted `unittest` under `device = 'auto'`. Plugin ABI 2 makes each plugin
  list the graph inputs it binds; the extension refuses older plugins (so `auto` uses the CPU) and refuses a
  graph declaring an input the plugin does not bind, before the plugin runs. Plugins from v2026.10.26 are
  ABI 1, so this release's plugins must be fetched with it (`CALL tabfm_accelerate()`).
- **Orion-BiX and Orion-MSP read their `.ckpt` natively again.** The checkpoint reader rejected pickle opcode
  0x65 (`APPENDS`, which builds the lists in the checkpoint's config), so both needed
  `tools/export_orion_*/convert_weights.py` before the CPU could read them; it now reads past lists. Orion-MSP's
  checkpoint also carries tensors its graph never reads, which made injection fail; its tensor map now declares
  itself complete, and `tabfm_download` writes its GPU file from the map's tensors (byte-identical to the
  converter's). `test/sql/tabfm_fresh_download.test` (real weights) runs Orion-MSP, Orion-BiX and Kumo-small from
  an empty cache, the path every new user takes and the one the developer caches had hidden.
- **MLX no longer claims models it cannot run.** `tabfm_backends()` listed tabdpt, tabdpt-v1-3, the Kumo
  models and orion-msp as runnable on `mlx`, and under `auto` an Apple-silicon machine picked mlx for them and
  then failed to load. The extension now knows the op set of the plugin's graph interpreter (a test keeps it
  equal to the plugin source), so those rows say which op is missing and `auto` serves them on the CPU.
- `tabfm_load` on missing weights names the model and the exact fix: `model 'mitra' has no classification weights
  downloaded. Run: CALL tabfm_download('classification', model := 'mitra');` (it used to print the task as the model
  and leave out `model :=`). Its catalog description now says what it does: it checks the weights are present; the
  session is built on the first predict.
- The `anofox_tabfm_accept_hf_license` help text names every gated model (tabfm-v1, the tabpfn-* models, causilo,
  limix-2m), not only Google's weights.
- **MLX serves TabPFN-3.5 and 3.5-Fast**: the graph interpreter gained ONNX `Round` (half to even, as MLX's).
  `test/sql/tabfm_mlx_real_models.test` (Apple silicon, real weights) runs mitra-v2, tabfm-v1-1, tabpfn-v3-5
  and tabpfn-v3-5-fast on `mlx:0` and checks every row against the CPU (0/100 label differences each). TabDPT
  (v1.2 and v1.3) stays refused on mlx by name: with `ConstantOfShape` added its graphs run but disagree with
  the CPU, so the op is left out until that is found.
- The MLX plugin (Apple silicon) builds against mlx-c 0.7 as well as earlier versions: CMake probes the new
  `mlx_cumsum_axis` signature and picks the matching `cumsum` and `scaled_dot_product_attention` calls
  (Homebrew ships mlx-c 0.7.0). Verified on an M3: the full suite is green, and mitra on `mlx:0` matches CPU.


## [v2026.10.26] - 2026-10-26

### Added
- **`row_order` on the contract producers**: a last column on all six `tabfm_*_by` macros. It is the
  contract's optional 1-based ordinal over the whole table, in the producer's own order
  (DataZooDE/anofox-statistics#242, DataZooDE/anofox-visualization#445). The rows also come out in that order.

### Fixed
- **No more "Schema error … already registered" on the first model run** (#74). The vcpkg `onnx` port now
  builds with `ONNX_DISABLE_STATIC_REGISTRATION`, as the onnxruntime port requires. Before, every operator
  schema registered twice and printed 634 lines on stderr. The smoke test now fails on that noise.

### Changed
- **The DuckDB 2.0 build uses `v2.0.0`** (the same commit as before, stamped like the community build) and gets
  a smoke test against the official v2.0.0 CLI (#74). On pull requests that smoke test skips osx_arm64, which
  the reduced PR matrix does not build (#76).

## [v2026.10.25] - 2026-10-25

### Changed
- **NaN and Infinity in target columns now have one meaning, on every entry point.**
  A `NaN` in a target was not `NULL`, so the row became a *training* row. Measured
  on the committed TabICL fixture: regression with `NaN` query targets made every
  row `is_training` and **every prediction `NaN`, with no error**; classification
  made `'nan'` an extra class (a misleading "supports at most N classes" at a
  model's ceiling, otherwise a silent all-context table). It is shared
  preprocessing, so every model was affected, and loading test data with `NaN`
  instead of `NULL` (any pandas export) triggered it.
  The rule, now enforced in one place and used everywhere:

  | value in a target | meaning |
  |---|---|
  | `NULL`, or `NaN` in `FLOAT`/`DOUBLE` | missing: a query row, `is_training = false` |
  | `+/-Infinity`, `DATE`/`TIMESTAMP` infinity | **error** naming the column, with a fix that keeps the `NaN` rows |
  | a finite double beyond float32 (regression), `UHUGEINT` beyond float32 | **error** (it would become Infinity in the graph input) |
  | anything else, including the string `'nan'` | a usable label or value |

  Covered: `tabfm_classify`/`tabfm_regress` (the aggregate, the `is_training`
  flag, the window path including Infinity in the *scored* row), `tabfm_impute` and
  `tabfm_generate` (a `NaN` cell in a column being filled is filled; an all-`NaN`
  column behaves like an all-`NULL` one), the regression metrics, the three
  distribution scoring functions and the typed classification metrics (a `NaN`
  operand is skipped like `NULL`; `Infinity` is an error), and cross-validation.
  Features are unchanged in kind but closed at the source: a finite double beyond
  float32 and a `DATE`/`TIMESTAMP` infinity are now imputed before the mean is
  fitted, like `NaN` already was. Not covered: the metrics that bind labels as
  `VARCHAR` (log-loss, ROC-AUC, ECE) cannot tell a numeric `NaN` from the string
  `'nan'`.
- **Two-table form returns only the `test` rows.** In
  `tabfm_classify(data, target, test := ...)` a row of `data` whose target is
  missing used to be scored *and returned* (a context table with 8 missing targets
  and a 5-row `test` relation answered 13 rows). It is now neither context nor
  output, matching the documented "every row of the `test` relation". This is a
  behaviour change: anything that relied on those extra rows (rare, since
  `is_training` was `false` for them and they were not what the caller asked for)
  should select them from `data` directly. Cross-validation scores its held-out
  fold through this form and is unaffected.
- **A model that is commercial but gated no longer gets a "non-commercial" error.** `tabfm_download` said
  "(non-commercial, no redistribution)" for every gated model, which for `tabpfn-v2` and now `limix-2m` is the
  opposite of their licences. It now says the weights require accepting their terms and where to read them; the
  wording for genuinely non-commercial models is unchanged.
- **Builds on DuckDB 2.0** (#69), the line community-extensions builds `repo.ref` against, as well as on
  v1.5.6, from one source tree; the API differences sit behind the duckdb-compat shims. CI builds 2.0 on every
  platform and runs the SQL suite there.
- **DuckDB 1.4.x LTS is no longer supported** (#70): the supported lines are v1.5.6 and 2.0. Published 1.4
  binaries stay where they are.

### Added
- **tabfm results plot in anofox-visualization** (the anofox integration contract, v1;
  `docs/ANOFOX_CONTRACT_PLAN.md`). Six table macros give long tables that `anofox_plot(t)`
  detects, each per group of a table (one group per model):
  `tabfm_classification_metrics_by` and `tabfm_regression_metrics_by` (`summary`: one row per
  metric, the values of tabfm's own metric aggregates), `tabfm_confusion_matrix_by` (`matrix`,
  zero cells included; plot one model at a time), `tabfm_augment_by` (`obs`: y, fitted and
  residual per row, drawn as the diagnostics grid), and `tabfm_roc_curve_by` /
  `tabfm_calibration_curve_by` (`curve`: one-vs-rest per class, one curve for two classes,
  `pos_label :=` for one class; the mean ROC area is `tabfm_roc_auc(avg := 'ovr')`). They are tagged in `duckdb_functions()`
  (`anofox.contract = '1'`, `anofox.output`), every tabfm function carries
  `anofox.family = 'tabfm'`, and `anofox_contract_version()` returns `'1'` whichever anofox
  extension loads first. `scripts/visualization_pickup.py` (`make test_visualization`, and the
  CI job **Visualization pickup** that deploy waits for) renders every producer with a released
  anofox_visualization, including predictions the offline fixture model scored.
- **`limix-2m` (StableAI) is a built-in model**, both tasks. The small LimiX variant (2.4 M parameters), with
  **no conversion step**: one 9.5 MB checkpoint serves both tasks, downloaded once, and the engine reads its
  `.ckpt` directly. **Its weights permit commercial use**: the Stable AI Technology Co., Ltd. License v1.0
  (the weights repo's `LICENSE.txt`, 2026-09) is Apache-2.0 plus a Section 10 that requires the attribution
  "Built with StableAI LimiX" when you distribute or make available a product built on it, and a "LimiX"
  prefix on the name of any model derived from the weights. It is registered `commercial: true`, gated by
  `SET anofox_tabfm_accept_hf_license = true` (the gate is the acknowledgement, not a restriction). The older
  upstream README says "academic, commercial with authorization" and the model card contradicts itself
  (`license: other` against an Apache-2.0 body); the newest `LICENSE.txt` governs. **Whether this extension
  "distributes the Work" under Section 10 (it ships weight-free graphs and loads weights at run time) has not
  been confirmed with StableAI or counsel.** On the real weights, against upstream's own eager forward, iris
  and wine labels are identical (45/45, 54/54) and diabetes query R² is 0.3638 (upstream 0.36380679).

  What to know: the engine runs **one estimator**, while upstream's packaged default combines 4 (classification)
  or 8 (regression) preprocessing pipelines. The model **saturates when extrapolating** beyond the training
  range (identical in upstream's own forward) and handles a feature value **exactly at the training mean**
  badly, because its tokenizer gives an exact standardised zero its own token; both are measured and
  documented. The engine fills missing cells before the model, so LimiX's own missing-value encoding is unused.
  More than 10 classes is not supported. CPU memory grows roughly with rows^1.7 and linearly with features
  (15 GB at 5000 x 20, 14 GB at 3000 x 50), so the cap is 5,000 rows and 100 features and the table in
  `docs/REAL_MODELS.md` is worth reading. **It is refused on ROCm** by name, like `tabicl-v2`. The CUDA/CPU
  external-data graphs are bundled (CPU results are byte-identical to the injection path on real weights);
  **CUDA and MLX were not run**, and a static check finds every op in the MLX interpreter's table.
- **`causilo` (Nums AI) is a built-in model**, both tasks. A TabICL-style column-then-row model
  (36.1 M classifier / 37.1 M regressor, TabArena Elo 1785), with **no conversion step**: Nums AI
  publish safetensors and the Hugging Face repo is ungated. **The weights are non-commercial**
  (Causilo License v1.0); hosted/API/SaaS use needs a separate license from Nums AI, so it is
  registered like the other non-commercial models (`commercial: false`, gated by
  `SET anofox_tabfm_accept_hf_license = true`). On the real weights, against upstream's own
  single-estimator path, iris and wine labels are identical and probabilities agree to 1e-5.
  It runs on the CPU on every platform the extension builds for.

  What to know: the engine runs **one estimator**, while the leaderboard figure is an 8-member
  ensemble, so the leaderboard number is not what you get. The engine fills missing cells before
  the model sees them, so Causilo's own missing-value signal is unused. The engine's default
  `softmax_temperature` of 0.9 makes probabilities slightly sharper than upstream's (about 2e-2;
  labels are unaffected). More than 10 classes is not supported. **It is refused on ROCm** by name,
  like `tabicl-v2`. Its `is_training` rows are real in-context values; the cheaper route to them
  measured fitted R² 0.50 where the query R² is 0.999, which is why each call evaluates the context
  rows a second time.

  The CUDA/CPU external-data graphs are bundled too (CPU results are bit-identical to the
  injection path on real weights). CUDA and MLX are prepared but not yet run on those devices.

## [v2026.09.30] - 2026-09-30

### Changed
- **`is_training` rows now carry real in-context fitted values for `tabdpt`.**
  They previously carried a single constant: the export ran the model head over
  the query rows only and zero-padded the context rows, so every training row
  decoded to `argmax` of that pad. Over 80 context rows `tabdpt` returned ONE
  distinct label where `tabicl-v2` and `mitra` returned three. The column is
  documented as "in-context fitted values, handy for a sanity check", and for
  this model it was neither. **Predictions for scored rows are unchanged** (the
  head is applied per row, so their values cannot move); only the `is_training`
  rows differ. Anything that relied on that column being constant — as an
  is-this-a-training-row signal, say — should use the `is_training` flag
  instead, which has always been the supported way to ask.
- **The same fix, across the whole TabPFN family** (`tabpfn-v2`, `tabpfn-v2-5`,
  `tabpfn-v2-5-real`, `tabpfn-v2-6`, `tabpfn-v3`), both tasks. Measuring the
  rest with the oracles written for `tabdpt` found every generation doing it,
  not just `tabpfn-v2-6`: on separable data where chance is 1/3 and `mitra` and
  `tabicl-v2` score 1.0, all four scored **0.338** for classification and
  returned a single value (correlation NaN) for regression. After: **3 distinct
  / 1.0** classification and **80 distinct / corr 1.0** regression. Scored-row
  predictions are **bit-identical** to before — 0.000e+00 on every architecture
  and both tasks.

  Two caveats worth knowing:

  - `tabpfn-v2` and `tabpfn-v2-5`, and **regression on every architecture**,
    now evaluate the training rows a second time as queries, which costs about
    **1.5x** wall-clock (measured on v2.6 real dims: 198 -> 318 ms at T=500,
    489 -> 738 ms at T=1000). The cheaper path is kept where it is measurably
    correct — v2.6 and v3 classification — so the most-used models pay nothing.
  - `tabdpt` is **not servable on the MLX backend**, before or after this work:
    the interpreter has no `ConstantOfShape`, which that graph uses 32 times.
    The request is refused by name rather than served on the CPU.
- The ensemble layer now draws from `duckdb::RandomEngine` (pcg32) via the new
  `TabFMRandom` helper instead of a hand-ported CPython MT19937 (`PyRandom`,
  removed). Member configs no longer match upstream TabFM draw-for-draw — the
  ensemble is a variance-reduction device, so any valid set of permutations is
  statistically equivalent — and the tests now assert the structural invariants
  (a permutation is a permutation, `cat_mask` is composed through it, class
  shifts are in range) rather than literal draws. Draws remain deterministic per
  seed within a build.
- Extension scaffold on the DuckDB extension template (DuckDB v1.5.4),
  flavor-aware ONNX Runtime build (`TABFM_FLAVOR=cpu|cuda|rocm`, `cmake/ort.cmake`).
- SQL surface (SQL-API rev 4): `tabfm_predict`, `tabfm_predict_by`,
  `tabfm_predict_agg`, `tabfm_predict_win` (custom window callback),
  `tabfm_download`/`tabfm_models`/`tabfm_load`/`tabfm_unload`/`tabfm_remove`,
  `tabfm_devices`. Full names `anofox_tabfm_*` with short `tabfm_*` aliases.
- Settings `anofox_tabfm_*` (license gate, cache dir, threads, guardrails,
  device/ep_path, trace level) and house-style PostHog telemetry (opt-out).
- Safetensors reader (F32/BF16/I64), model manifest (built-in tabfm-v1),
  ORT engine (external-initializer injection), device discovery
  (CUDA via NVML, ROCm/MIGraphX via KFD topology).
- Weights lifecycle over DuckDB's VFS: license gate, 8 MiB chunked atomic
  download, cache scan, air-gapped pre-seeded caches.
- CI fixture model (weight-free, random-init) + real weight-free ONNX graphs
  in `resources/`; model tooling under `tools/` (uv).
- ONNX Runtime built with the MIGraphX EP for the ROCm flavor
  (see `docs/archive/rocm-build.md`); verified on gfx1201 (RX 9070 XT).
- Real predict engine (`tabfm_engine.cpp`): the classify/regress surface runs
  the full TabFM pipeline — preprocess (WS-F) → manifest/graph + safetensors
  injection (WS-B) → ORT session cached in `TabFMState` (WS-C) → forward pass →
  softmax/inverse-transform decode — validated end-to-end against the fixture
  model. Errors with the SQL-API §5 remediation text when weights are missing.

### Added
- **`CALL tabfm_accelerate()` — GPU acceleration without configuring anything.**
  Discovers the hardware, downloads the right backend plugin to the default
  `ep_path`, verifies it by `dlopen` + ABI check, and reports what is left to do
  (returns `(step, status, detail)` rows; idempotent; takes effect on reconnect).
  `anofox_tabfm_device='auto'` now resolves **per model**, so `tabfm-v1` can be
  served on the GPU while a model with no GPU graph is served on the CPU in the
  same session — no silent fallback, because no fallback event occurs. The new
  **`tabfm_backends()`** relation answers "why is this model not on my GPU?" as
  a query, one row per model x device with a `supported` flag and a `reason`.
- **Evaluation primitives**: classification and regression metrics, k-fold
  cross-validation (`tabfm_cross_validate`, `tabfm_fold_assign`) and scoring,
  all model-agnostic and usable on any table, not just predictions.
- **`tabdpt` runs on ROCm** — 2 of 11 catalog models becomes 3, at **5.6x** CPU
  with identical predictions. Its positional context split (`single_eval_pos`),
  which a fixed-shape MIGraphX compile cannot bucket, was converted to a mask
  over `arange(T) < train_size`; the rewrite was gated in PyTorch against the
  original before any ONNX was produced.
- **`tabpfn-v2`, `tabpfn-v2-5`, `tabpfn-v2-6` and `tabpfn-v3` run on ROCm**, both
  tasks — the ROCm-servable set goes from 3 of 11 catalog models to 7
  (`tabpfn-v2-5-real` reuses the 2.5 graphs). On an RX 9070 XT every row, context and query, agrees
  with the CPU to float noise (classification: 0 label differences in 100 rows;
  regression: max difference 2e-6 to 9e-6), at **3.5-7x** the CPU wall-clock and
  about **40x less CPU time** per call.

  **`tabpfn-v3` is the odd one out**, and needs its own line. Its architecture
  (inducing points, ICL blocks, a many-class decoder, softmax scaling by the
  number of keys) needed a separate conversion. Measured on the same GPU:
  classification 0 label differences in 100 rows (30 query, 70 context),
  regression within 1e-5 on every row, warm calls **about 3-4x** the CPU
  wall-clock at the sizes tried (0.07-0.15 s against 0.24-0.42 s; CPU time per
  call was not measured for v3, so no such claim is made). But **its cold compile
  is about 16 minutes per (rows, features) bucket** (951-992 s measured), against
  2.5-9 minutes for the rest. It is opt-in like every GPU backend, so nothing
  changes unless you ask for `rocm`, but plan for it or run
  `CALL tabfm_gpu_precompile(...)` first. Two MIGraphX GPU compiler failures had
  to be designed around to get there (below).

  Three things to know:

  - **The first call on each (rows, features) bucket compiles, for 2.5 to 9
    minutes** (154 s for v2, 330-550 s for v2.5/v2.6). It is paid once per
    bucket a user touches; `CALL tabfm_gpu_precompile(...)` moves it off the
    query path.
  - **The graphs need the matching plugin.** They take a fifth input, `n_rows`
    (the real row count before bucket padding), that older MIGraphX plugins
    cannot bind. An old plugin now fails with an instruction to
    `CALL tabfm_accelerate()` rather than MIGraphX's bare
    `Parameter not found: n_rows`. `tabfm_accelerate()` fetches the right one.
  - **MIGraphX's GPU target miscomputes an integer floor-division** —
    `j < (n + f - 1) // f` marks four groups real where there are three — while
    ORT and MIGraphX's own reference target are right. It was the entire
    difference between a first attempt that drifted 1-3% in the logits and the
    result above, so the graphs avoid integer division on runtime data, and a
    test enforces that. Worth reporting upstream.
  - **Two more MIGraphX GPU-compile failures, found on v3, both invisible to ORT
    and to MIGraphX's own reference target.** Each makes the GPU pipeline die in
    `simplify_reshapes` with `cannot create std::vector larger than max_size()`
    (a `find_concat_transpose` assertion in a debug build): a `Concat` whose
    inputs are all `Transpose`s, and a matmul with a contraction dimension of 1
    (`Linear(1, n)` on a `[1,1]` input) feeding a broadcast multiply. A third,
    an empty-shape `Reshape` (`reshape(())`), is read as zero elements and refused
    at parse time. All three are avoided, and each has a structural test that was
    shown to fail on the bad graph before it was trusted. The K=1 case was first
    suspected to be a coincidence between the bucket width and the head dimension;
    that was tested and is wrong (it fails at every width tried).
- **Synthetic data generation and imputation** (WS-G): `tabfm_generate(data, n, …)`
  samples new rows from a table's joint distribution, and `tabfm_impute(data, …)`
  fills NULL cells with the conditional best estimate. Both factorize the table
  column by column (the chain rule) over the existing predict engine, so
  correlations between columns are preserved and **every model in the registry
  works**, including classify-only ones — generation needs no regression weights
  at all. Generation returns the input columns plus `synthetic_id`; imputation
  returns exactly the input columns and never touches a non-NULL cell.
  Continuous columns are sampled through quantile bins (the ONNX exporters
  reduce the regression bar distribution to its mean inside the graph, so there
  is no continuous density to sample); imputation skips binning and keeps full
  precision. See `docs/GENERATE.md` and `examples/generate_*.sql`.

  Validated by reproducing the Prior Labs cookbook benchmark end to end
  (`examples/generate_breast_cancer.sql`, breast-cancer Wisconsin, 30 features,
  762 synthetic rows): a classifier given **only synthetic** in-context examples
  scores **97.78%** on held-out real rows against **98.33%** for the real
  training data, with correlation-of-correlations **0.970** across all 435
  feature pairs and zero synthetic rows identical to a real one. Correlations
  are attenuated by the binning (strongest pair 0.998 -> 0.954), which exact
  bar-distribution sampling would fix.
- **TabPFN-3** (`tabpfn-v3`, Prior Labs, released 2026-05-12) onboarded:
  weight-free graphs + tensor maps for both tasks, export parity 2.4e-07
  (classification) / 2.4e-06 (regression). Architecturally distinct from 2.5 —
  a distribution-embedding stack with inducing points, a feature-aggregation
  stack, and RoPE instead of a pre-generated column-embedding table — but it
  needed **no engine change and no new export patches**: the only branch
  blocking `torch.export` is the multiclass target-range guard 2.5 already has.
  Licensed `tabpfn-3-license-v1.0` (non-commercial, gated), so `commercial:false`
  like 2.5. Offline fixture: `test/sql/tabfm_tabpfn3.test`.

### Fixed
- **On ROCm, two models sharing one graph but differing in weights silently
  received each other's compiled program.** The compiled-program cache was keyed
  by a hash of the graph's bytes, on the reasoning that different models have
  different graphs. But a graph is weight-*free*, and the compiled program bakes
  the weight values in, so models with a byte-identical graph and different
  checkpoints collided: `tabpfn-v2-5-real` on ROCm returned `tabpfn-v2-5`'s
  answers (GPU real vs GPU regular differed by 0.0, CPU real vs CPU regular by
  0.115), with no error and a plausible result. It was the same failure mode as
  the 2026-08-22 mitra/tabfm-v1 incident, which the graph-content hash had only
  half closed. The key now also carries a fingerprint of the weights the graph
  reads (file size plus 64 sampled 4 KiB blocks, so ~256 KB of reads even for a
  6.6 GB checkpoint), identical on every machine holding the same file so
  `anofox_tabfm_mxr_source` sharing still works. Any model that registers its own
  `migraphx_graph` next to different weights was exposed too.

  **One-time cost:** the key changed, so previously compiled programs are no
  longer found and each (rows, features) bucket recompiles once on first use
  after upgrading. The old `.mxr` files under `<cache_dir>/migraphx/` are
  orphaned and can be deleted.
- **A feature column present on only one side is now an error.** When the
  context relation and the `test` relation exposed different feature columns,
  the missing side was filled with NULL and the model returned near-chance
  predictions with **no error at all**. It now fails, naming the offending
  column and the three ways to resolve it (drop it, add it to the other side,
  or name the shared columns with `features := [...]`).
- **Checkpoint-based models could not load their converted weights.** Every
  `tools/export_*/convert_weights.py` writes a `model.safetensors` into the cache
  slug, but the manifests declare the downloadable `model.ckpt`, so nothing
  pointed at the converter's output. `model := 'tabpfn-v2'` therefore failed with
  `Failed to find existing initializer ...` even with correctly converted weights
  sitting next to the checkpoint — the raw ckpt carries upstream module names
  (`transformer_encoder.layers.*`) while the committed tensor map is keyed to the
  post-conversion namespace (`blocks.*`). The engine now prefers a sibling
  `model.safetensors` when the declared weights file is a `.ckpt`, and a
  checkpoint that matches zero tensor-map entries now fails with a message
  naming `convert_weights.py` instead of "corrupted — re-download it".

### Notes
- The user-facing surface is `tabfm_classify` / `tabfm_regress` (upstream
  `TabFMClassifier` / `TabFMRegressor` shape). The grouped / composable-
  aggregate / windowed surfaces are held behind an internal aggregate and will
  be re-exposed when needed.
- Real 6.6 GB weights, the numeric regression fixture, and NFR-Q1 parity are
  the next milestone; today's e2e coverage uses the classification CI fixture.
- Telemetry is a deliberate deviation from spec NFR-S1 — see the README.

## [v2026.08.15] - 2026-08-15

Two reports from [@maxdemarzi](https://github.com/maxdemarzi) and the follow-up
work they prompted.

### Fixed
- **The flavor-install route pointed at a host that does not exist**
  ([#25](https://github.com/DataZooDE/anofox-tabfm/issues/25)). `ext.anofox.com`
  has no DNS record, so the route the extension printed — and the README
  documented — could not work for anyone. It was wrong in both host and path:
  the repository is `https://get.anofox.com`, serving
  `/<duckdb_version>/<platform>/anofox_tabfm.duckdb_extension.gz`. Correcting
  the host alone would still have dead-ended a GPU user, because that
  repository serves the cpu flavor only, so the message now names the route
  that works — building the flavor from source — and cites the repository for
  released cpu builds. See `docs/archive/GPU_DISTRIBUTION.md` for why a published GPU
  artifact is not a pipeline change.
- **The class ceiling was hardcoded and blamed the user's graph**
  ([#26](https://github.com/DataZooDE/anofox-tabfm/issues/26)). The 10-class
  limit was asserted in the engine and reported as "TabFM v1 supports at most
  10" whatever model was selected, while `size_regime.max_classes` sat in the
  registry read only for display and for generate's bin sizing. A model with a
  narrower head than 10 got no early check at all: it ran preprocessing, weight
  resolution and a full forward pass before the graph-mismatch backstop fired,
  sending people to audit a registration that was not wrong. The ceiling now
  comes from the selected model's registry entry and the message names the
  model, the limit, the column and its class count. A spec that declares
  nothing keeps the historical 10.

### Changed
- **Every ScatterND slice bound is pinned, and CI enforces it.** The pins that
  keep `tabicl-v2` running on the CUDA EP (v2026.08.14) now cover `tabpfn-v3`
  and `orion-bix` too. Those two do *not* currently fail on CUDA — measured,
  unpinned, on an RTX 3070 — so this is insurance: the trigger is a recycled
  CPU-side buffer, an allocation pattern rather than a property of the
  construct, and nothing characterises when it bites. Each newly pinned graph
  was verified against its **real cached checkpoint**: `logits` bit-identical on
  CPU at three shapes, and agreeing with the unpinned graph on CUDA. With every
  affected graph pinned, `.github/workflows/graph_invariants.yml` checks them
  with a plain glob, so a new graph carrying the construct fails until someone
  pins it or excludes it deliberately. The three exporters that can emit the
  construct also apply the pass themselves, so a re-export cannot regress it.

### Added
- `tools/gpu_test/` — a harness for exercising GPU paths on a machine with no
  GPU: rent the cheapest one by the minute, ship files to it, run, destroy. Not
  wired into CI (it costs money per run). Includes the standalone reproducer
  filed as [onnxruntime#32083](https://github.com/microsoft/onnxruntime/issues/32083)
  for the CUDA `Slice` bug the pins work around.
- `docs/archive/GPU_DISTRIBUTION.md` — why `SET custom_extension_repository` cannot hand
  anyone a working CUDA build today, with the measurements, and the one
  unanswered question that gates the only route which would.

## [v2026.08.14] - 2026-08-14

Everything in this release is CUDA, and all of it comes from
[@maxdemarzi](https://github.com/maxdemarzi).

### Fixed
- **`tabicl-v2` could not run on CUDA at all.** Both TabICL graphs failed inside
  inference at a `ScatterND` node — `updates {S,…}` against `indices {T,1}` —
  while running correctly on the CPU EP. The graphs are not at fault: `indices`
  is `Slice(Range(0,T,1), 0, S)` and is length `S` by construction. On the CUDA
  EP that `Slice` returns its input **untrimmed**, `[0..T-1]`, because the
  CPU-side buffer holding `S` is recycled before the kernel reads it — an ONNX
  Runtime bug, still present in 1.28.0 (#21). Naming the bound tensors as graph
  outputs excludes them from buffer reuse, and both graphs now run on CUDA,
  agreeing with the CPU EP to 3.5e-4 (classification) and 1.5e-6 (regression)
  relative. CPU output is bit-identical to before, so nothing on the CPU path
  changes. `tools/pin_dynamic_slice_bounds.py` applies the pins structurally,
  and `--check` re-verifies them so a re-export cannot silently drop the
  workaround ([#23](https://github.com/DataZooDE/anofox-tabfm/pull/23)).
  The recycled buffer was isolated by exposing graph intermediates one at a
  time — only the two tensors carrying `S` change the outcome.
- **A failed execution-provider load reported the wrong error entirely**
  ([#22](https://github.com/DataZooDE/anofox-tabfm/pull/22)). ORT logs EP load
  failures through its *default* logger, which only exists once an `Ort::Env`
  does. Appending a GPU EP before creating the env therefore replaced ORT's real
  diagnosis — which library, which version it wanted — with the unrelated
  `Attempt to use DefaultLogger but none has been registered`. This is what made
  a newer ONNX Runtime look incompatible in #21 when the actual fault was a
  provider library that would not load. The env is now created before any EP is
  appended and before device discovery.

### Added
- **CUDA device discovery on Windows** ([#24](https://github.com/DataZooDE/anofox-tabfm/pull/24)).
  The NVML probe behind `tabfm_devices()` was Linux-only, so on Windows no CUDA
  device was ever discovered and `SET anofox_tabfm_device='cuda'` was refused —
  the CUDA execution provider itself was never the problem. NVML has the same C
  ABI on both platforms, so only the loader differs (`nvml.dll` via
  `LoadLibrary` against `libnvidia-ml.so.1` via `dlopen`); the probe is
  single-sourced. See `docs/archive/WINDOWS_INFERENCE.md`.

## [v2026.08.13] - 2026-08-13

### Changed
- **`anofox_tabfm_threads` now defaults to the container's CPU allocation, not
  the host's core count** ([#19](https://github.com/DataZooDE/anofox-tabfm/pull/19),
  contributed by [@maxdemarzi](https://github.com/maxdemarzi)).
  `std::thread::hardware_concurrency()` reports what the kernel can see, which
  inside a container is the whole machine: on a 64-CPU allocation in a 256-core
  host the default resolved to 128 intra-op threads *per ONNX session*, and
  DuckDB builds one session per concurrent task (measured: 132 threads and a
  load average of 143 against 64 usable cores, for a query with `SET threads =
  4`). The default is now sized by the smaller of the two limits a container can
  impose — the **cpuset** (`sched_getaffinity`) and the **CFS bandwidth quota**
  (cgroup v2 `cpu.max` or v1 `cpu.cfs_quota_us`), taken from the process's own
  cgroup and up the hierarchy. Kubernetes only pins a cpuset under the static
  CPU Manager policy, while the default enforcement for `limits.cpu` is quota,
  so honouring one and not the other leaves the other deployment
  oversubscribed. Unchanged off Linux, on an unconstrained host, and for anyone
  already setting `anofox_tabfm_threads`.

### Fixed
- **Missing weights were reported as a raw ONNX Runtime error on Windows.** ORT
  phrases an unresolvable external-data file per platform — POSIX says `cannot
  get file size`, Windows says `file_size: The system cannot find the file
  specified` (from `FormatMessage`, not `strerror`) — and only the POSIX shapes
  were matched. A Windows user who had not run `tabfm_load` got that raw text
  instead of the remediation naming it. The predicate is now
  `IsMissingWeightsMessage()` with every phrasing pinned by unit tests, since an
  end-to-end test can only assert the shape of the platform it runs on.
- **CI never executed the C++ test suite.** The test targets filtered on
  `"test/*"`, which matches how the sqllogictests register (by path) but not how
  the Catch2 TUs do (by tag), so 106 cases and ~72,000 assertions were compiled
  into every build and then skipped — locally and in CI. Each flavor now runs
  the binary twice. Turning it on immediately surfaced the Windows error-mapping
  bug above. Spotted by [@maxdemarzi](https://github.com/maxdemarzi) while
  contributing #19.
- **A nested feature column crashed with an INTERNAL error instead of a binder
  error** ([#17](https://github.com/DataZooDE/anofox-tabfm/issues/17)). A
  `LIST`/`ARRAY`/`STRUCT`/`MAP`/`UNION` column fell through the preprocessing
  classifier's "unknown → categorical" fallback (right for scalar unknowns like
  `BLOB`, wrong for nested ones): it produced no usable encoding, so a relation
  whose only feature was nested reached the engine with an empty feature matrix
  and failed as `INTERNAL Error: … Run() called with null input buffers`, while a
  nested column *next to* usable scalars was silently encoded as garbage and
  returned predictions with no warning at all. `tabfm_classify`/`tabfm_regress`
  now reject nested feature (and target) columns at bind time, naming the column,
  its type, and both remedies — projecting into scalar columns or excluding it
  with `features := [...]`. `tabfm_generate`/`tabfm_impute` got the same guard:
  there every column is a chain-rule target, so a nested one was not merely an
  unusable feature but was *sampled*, silently emitting meaningless values.
  Independently, a batch that loses every feature column (a relation with none
  besides the target, or all of them constant across the training rows) now
  raises an actionable `Invalid Input Error` rather than the same assertion, and
  that check runs before the model's weights are resolved — a relation that can
  never be scored no longer reports "model not downloaded" first.
