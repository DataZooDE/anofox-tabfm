# Opt-in q8_0 variants

Contract frozen in Stage 1, 2026-12-08, committed by the orchestrator as
`1ef95f8`. The original fp32 production baseline is `db59957`; its captured
outputs remain immutable. Stage 2 implements the packed loader and offline
candidate exporter. The acceptance results and shipping decision are recorded
in [the Stage 2 report](../tools/q8_variants/evidence/stage2/REPORT.md).

## Names and registry

Candidates are `tabdpt-q8`, `tabdpt-v1-3-q8`, `orion-bix-q8`, `mitra-q8` and
`kumo-tabular-large-q8`. Orion-BiX supports classification only; the other four
must pass classification **and** regression before their shared name ships.
`mitra` means the original AutoGluon checkpoints, not `mitra-v2`.

Users select a variant explicitly with `model := 'tabdpt-q8'`. Existing names,
default resolution, preprocessing, target scaling, class limits and fitted-value
semantics retain the fp32 behavior. The registry clones those model contracts,
then assigns the packed artifacts and folded graphs their own identities. It
must never infer packed format by stripping `-q8` from arbitrary registered IDs.
The initial red registry test enumerates every candidate. Stage 2 replaces this
candidate list with the measured shipping allowlist, and asserts rejected IDs
remain unknown, linking each exclusion to the recorded gate failure. Removing a
candidate is not permission to weaken any threshold.

Unapproved candidates are evaluated through
`CALL tabfm_register_model(manifest := '<candidate>/model.json')` in a fresh
process. Registration does not add a built-in or change any other process's
default. Its overhead is included in the candidate's measured SQL process.

## Manifest and cache identity

Add `weight_format` (`f32` by default, or `q8_0`) and
`weights_header_sha256` to the manifest/task artifact contract, propagating them
through v1 `ModelManifest`, v2 `ModelTaskArtifacts`, registry resolution and the
session loader. Unknown formats fail at parse time. A q8_0 declaration requires
a 64-character hexadecimal header digest. `f32` here denotes the existing
unpacked contract, including existing BF16 upcast behavior; it does not change
activation precision.

A packed file is ordinary safetensors containing U8 byte vectors for packed
matrices and F32 tensors for the rest. The header includes:

```json
{
  "__metadata__": {
    "format": "anofox-tabfm-weights-v1",
    "weight_format": "q8_0",
    "tensor:w": "{\"ggml_type\":\"q8_0\",\"logical_shape\":[32,2],\"transposed\":true}"
  },
  "w": {"dtype":"U8", "shape":[68], "data_offsets":[0,68]}
}
```

Validate the header digest and declared format **before** interpreting any
payload. Missing format metadata is permitted only for legacy unpacked files.
Validate every tensor against the graph/map: logical shape, storage shape,
consumer layout, block alignment, overflow-safe element and byte counts,
non-overlapping bounded offsets, dtype and transpose flag. A q8 block contains
32 signed bytes and a little-endian fp16 scale (34 bytes); execution row length
must be divisible by 32. F32 passthrough must remain aligned and shape-correct.
Do not treat arbitrary U8 files as packed models.

Use a separate cache root identity:
`datazoo__anofox-tabfm-models@<q8-mirror-revision>/<variant>/<task>/model.safetensors`.
There is no upstream-fp32 fallback and no migration from an fp32 cache path.
Keep the basename `model.safetensors` because `WeightsHeaderMatches` checks it.
`ExpectedWeightsHeaderShaFor` must have independent packed pins; a packed header
must fail the base model's contract and vice versa. The session cache already
keys by model/task/revision/device; keep these distinct and retain the existing
device-switch rules. Registered manifests use the same validation, including
when both formats have the same model name or file size.

The tiny committed fixture tests both positive controls and both swapped-file
cases using registered manifests. It deliberately contains a packed matrix and
an ordinary F32 bias. It is generated from constants, not trained weights.

## Offline packing and injection

Implement `tools/q8_variants/pack.py` in Stage 2; inputs are local, hash-verified
cached fp32 safetensors and this repository's graph/tensor map. No network
fetching, runtime quantization or uploads. Reuse
`vendor/anofox-ggml-adapter/tools/q8_0.py::quantize_q8_0` (or its C++
`QuantizeQ8_0` equivalent), rather than duplicating the encoder. Pin tool package
versions and adapter commit; serialize tensors/maps deterministically in sorted
order and record source/graph/map/output SHA-256, exact bytes and policy version.
A second run must reproduce every byte. `make_tiny.py` already uses that encoder.

Follow the Phase 6 `scripts/tensors.py` policy: fold static 2-D transpose nodes,
deduplicate aliases, and remove unused initializers before classifying consumers.
Resolve each folded tensor back to its original key and compose source transpose
with execution transpose. Folded output graphs remain weight-free. Pack only
2-D F32 matrices consumed exclusively as MatMul/Gemm RHS in a common layout,
with execution K divisible by 32. Preserve biases, normalization, embeddings,
unsupported consumers, mixed-layout uses, graph I/O and nonfloating constants.
No q6_K or embedding quantization in these variants. A matrix still consumed by
Transpose/Reshape is not automatically eligible. Do not copy Phase 6 artifacts:
those use the NER namespace and separate standalone runner contract.

The graph retains logical FLOAT shapes. Extend the tabfm safetensors reader and
initializer reference to carry packed storage without `MaterializeF32Arena`
expanding it. The ggml session lookup returns `ExternalWeight` with logical
`count`, `weight_type=Q8_0`, mapped `bytes`, exact `byte_size`, and `transposed`.
Pass F32 tensors through the current float lookup. Keep buffers alive for the
session lifetime. The adapter checks layout/size and copies packed weights once;
its default F32 executor can accept prepacked external tensors independently.
Test through the actual SQL loader, not merely an adapter-only runner.

On Apple, use the existing ggml fallback for packed tensors. The adapter's
Accelerate SGEMM branch checks `weight->type == GGML_TYPE_F32`; packed tensors
cannot enter it. Tabfm also sets `batch_invariant=true`, which disables that
Accelerate branch. Preserve these guards and run the packed-injection and SQL
checks on `osx_arm64`, as well as `linux_amd64` and `windows_amd64`. Portable C++
uses the existing mapping/reader infrastructure, not Phase 6's POSIX mmap runner.
GPU plugin ABI remains unchanged: explicit unsupported GPU requests must refuse
clearly; auto selection can use the CPU. No CPU success is proof of GPU support.

## Mirror and licensing handoff

The existing fp32 pin is `c84cb90e5e6821a10e756d96968944c71744f78b` in
`tools/mirror_models/rebuild.py` and `src/include/tabfm_mirror_catalog.hpp`.
Keep that pin for existing files. Stage 2 introduces a separate explicit
`HF_Q8_MODEL_MIRROR_REVISION = "PENDING_Q8_UPLOAD"` constant; never `main` and
never pretend the old revision contains new files. The orchestrator replaces
this placeholder with the uploaded commit in a subsequent red/green pin change.

Stage all candidate artifacts under
`hf-staging/anofox-tabfm-models/<variant>/<task>/model.safetensors`, with matching
graph/map files, LICENSE/NOTICE, per-model README and SHA-256/size manifest.
Task-specific folding can yield different tensors even for shared TabDPT source
files; deduplicate only byte-identical complete artifacts. Use
`hf_revision: null` until publication. Report unique artifact and total download
bytes separately; never present upstream checkpoint archive size as fp32 tensor
size. Extend `tools/mirror_models/catalog.json`/document provenance consistently.
Failed candidate artifacts must be removed from the upload-ready tree (retain
local evidence under `build/q8-gates`); publish only passing variants.

Reuse pinned licensing evidence and original cards from
`tools/mirror_models/documents.json` and the read-only Phase 6 report:

| Candidate | Weight license | Attribution and retained material |
|---|---|---|
| TabDPT, TabDPT v1.3 | Apache-2.0 | Layer 6 AI / The Toronto-Dominion Bank and affiliates; LICENSE, any upstream NOTICE, original card, prominent modification notice |
| Mitra | Apache-2.0 | AWS AutoGluon / Xiyuan Zhang and collaborators; LICENSE, applicable notices and original task cards |
| Orion-BiX | MIT | Lexsi Labs / named original authors; copyright and permission notice, original card |
| Kumo Tabular Large | OpenMDW-1.1 | NVIDIA CORPORATION & AFFILIATES, 2026; agreement and applicable origin/copyright notices, original card |

Display names say “Anofox q8_0 derivative of <original model>”; cards name the
upstream repository, revision, authors, conversion and quantization changes, and
license link. Preserve any further derivative naming obligation found in the
pinned documents. TabPFN and nonpermissive models are outside this task; never
download their weights. This tooling does not upload to Hugging Face.

## Fixed evaluation protocol

`tools/q8_variants/gate.py` is an opt-in, offline SQL gate. It generates and then
checks committed CSV checksums. These three new synthetic datasets were not used
in Phase 6 or candidate selection (Phase 6 used iris, wine, breast cancer and
diabetes). Each row has four independent uniform(-2,2) features and Gaussian
noise with sigma 0.15. `linear` uses a linear signal, `interaction` a product and
linear terms, and `radial` a squared-radius signal and a linear term. Regression
uses `3*signal+7`; classification thresholds the signal at -0.6 and 0.8. The
script records the exact formulas and generated bytes. These are synthetic
held-out cases, not a claim about accuracy on every real-world distribution.

| Dataset | Seed | Context | Query rows | Tasks |
|---|---:|---:|---:|---|
| linear | 202612081 | 128 | 128 | classification, regression |
| interaction | 202612082 | 128 | 128 | classification, regression |
| radial | 202612083 | 1,024 | 128 | classification, regression |

Every candidate sees 384 classification queries across three datasets; each
regressor also sees 384 regression queries. Context and query rows are disjoint.
Query labels never enter SQL inputs: explicit features exclude row ID and both
targets, and only row ID is retained for joining predictions. `context_values`
is false, context caching is off, CPU is explicit, inference and DuckDB use two
threads, query batches contain 128 rows, and Linux processes use CPUs 0–3.
The model seed is 42, there is one estimator, softmax temperature is 0.9 and
`context_rows=0` explicitly disables context sampling. Record every output, source weight digest,
protocol digest, binary digest, source commit, adapter commit and platform.

Before any production change, run `capture` against the original fp32 binary
and commit `test/fixtures/q8_variants/fp32/*.csv` with provenance sidecars. It
refuses to overwrite existing oracles. Stage 1 capture elapsed time/RSS are
provenance only; **not** a performance comparison.

Stage 2 `compare` alternates fresh SQL processes **AB / BA / AB** per model,
task and dataset. A=fp32, B=q8; three samples per arm; report all samples and
medians. Cold means a new process/session; OS file cache is not forcibly evicted
on the shared host. Timing includes SQL setup, loading, preprocessing, inference
and output; peak RSS covers that same process. Never compare a warm standalone
runner against a cold SQL call. A must exactly reproduce the frozen fp32 output
on the capture platform. Cross-platform evidence captures its own pre-change
fp32 baseline with identical dataset bytes and compares locally.

All of these must pass, separately for both tasks and all cases:

- Classification: zero changed labels, finite normalized probabilities; report
  max absolute probability difference over **all** class columns and query rows.
- Regression: `abs(RMSE_q8 - RMSE_fp32) / RMSE_fp32 <= 0.001` on held-out truth,
  reported per dataset and task. Zero benchmark RMSE requires zero variant RMSE.
- Both small and large contexts: median process peak RSS no greater than fp32,
  and median elapsed SQL-process latency no greater than fp32. No tolerance for
  a “small” regression and no dropping slow samples. Failures retain numbers.
- Successful packed tests and real SQL gates on all three supported platforms.
  Missing platform evidence is **pending**, never a pass. The Python harness
  uses wait4 on Linux/macOS; Windows requires a native process peak-memory
  collector before its performance gate can pass (missing RSS fails closed).
- Record actual source fp32 download bytes → packed download bytes, including
  graph/map overhead and deduplicated totals. Stage 2 joins these sizes and the
  platform evidence with results; a local quality pass alone cannot ship.

Freeze the policy and corpus now. Do not change seeds, discard flips, tune the
packing policy on this corpus, or relax thresholds to rescue a candidate. If
policy changes are necessary, record the old failure and reserve a new holdout
before evaluation. No Stage 2 packing work begins in Stage 1.

## Commands and stage boundary

```sh
uv run tools/q8_variants/make_tiny.py
uv run --no-project python tools/q8_variants/gate.py generate
DATAZOO_DISABLE_TELEMETRY=1 GEN=ninja make release
DATAZOO_DISABLE_TELEMETRY=1 taskset -c 0-3 build/release/test/unittest --test-dir . '[q8_variants]'
DATAZOO_DISABLE_TELEMETRY=1 TABFM_Q8_REAL_WEIGHTS=1 uv run --no-project python tools/q8_variants/gate.py capture
# Stage 2: pack verified local sources, then register unshipped candidates:
DATAZOO_DISABLE_TELEMETRY=1 uv run --offline tools/q8_variants/pack.py
DATAZOO_DISABLE_TELEMETRY=1 TABFM_Q8_REAL_WEIGHTS=1 uv run --offline --no-project python tools/q8_variants/gate.py compare --candidate-root hf-staging/anofox-tabfm-models --out build/q8-stage2-gates
```

The tiny tests run in ordinary CI on all platforms. The real-weight SQL smoke
file requires `TABFM_Q8_REAL_WEIGHTS`; the Python gate is the full acceptance
harness. Stage 1 records red failures in `.codex-commits.md` and stops. Stage 2
must keep existing C++/SQL tests green, update README/API/models skill/changelog,
pass the doc snippet checker, and stop with the per-variant gate table. Neither
stage commits, changes submodule metadata, or uploads files.

## Stage 2 implementation notes

`tools/q8_variants/pack.py` verifies cached source hashes, folds static matrix
transposes and calls the adapter's offline q8_0 helper. It externalizes eligible
matrix weights as U8 bytes with pinned logical-shape metadata, retaining F32
for other float initializers and inline storage for non-float constants.
F32 tensors precede U8 storage to preserve alignment. A scalar-rank exporter
bug was detected by the first real SQL load before any candidate predictions;
the corrected contiguous conversion preserves rank zero and has a regression
test. No policy or holdout changes were made in response to quality results.

The session passes packed bytes directly to `ExternalWeight::Q8_0`. On Apple,
the adapter's `weight->type == GGML_TYPE_F32` Accelerate guard sends packed
matmuls through ggml. Native execution on each required platform is a separate
gate; this code inspection does not count as macOS or Windows evidence.
Explicit GPU requests for packed manifests fail with a CPU-setting instruction.

Re-registering or unregistering an id evicts its sessions; a same-name fp32
session cannot satisfy a new packed manifest. This has separate red/green
regression evidence in the Stage 2 checkpoint.

The packer's `REVISION = 'PENDING_Q8_UPLOAD'` is deliberately unresolved, as are
candidate manifest revisions. The existing published fp32 mirror revision is
unchanged. Staging includes source LICENSE files, original cards and derivative
NOTICE files. Only an explicit passing upload inventory authorizes publication.
