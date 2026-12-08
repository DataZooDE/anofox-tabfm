# Issue #107 — bounded CPU row attention

Stage 2 builds on the committed red tests at `f4a2a2d`. Adapter changes have a
separate checkpoint; its ggml dependency is unchanged. No model graph, weight,
public option, or numerical tolerance changes. Final correctness replay passes.

## Implementation

The CPU adapter recognizes uniform Where-mask arms expanded through
value-preserving shape operations, while rejecting nonuniform biases.
Mitra/Mitra-v2 row attention uses **192-query FP32 tiles against all keys**.
QK, full-key softmax and PV retain the original reduction order; scratch is
O(T × 192) at fixed feature width. It does not use online softmax across key
tiles. CPU flash was evaluated but exceeded the strict classification logit
tolerance, so this path preserves the stronger numerical contract.

Tiles write into one computed output buffer with a layer-local lifetime.
K is copied directly from its pre-transpose source into the same contiguous
FP32 layout, eliminating redundant K^T materialization. CPU projection bias
adds and GELU run before their storage reshape, allowing ggml to reuse the
large MLP buffer without forcing aliasing. A separately observable projection
remains intact. Feature attention with fewer than 64 queries keeps its original
lowering.

Already-fused CPU attention uses 256-query flash tiles for broadcast key masks,
sharing a bounded repeated F16 mask instead of expanding it to T × T. Short
tails retain the existing 64-row kernel padding. Genuine pairwise masks retain
their original path. GPU fusion remains disabled as before. The updated
[inventory](../test/fixtures/attention_memory/cpu_inventory_after.json) covers
all 47 full bundled graphs without loading any real weights, including TabPFN.

## Attention allocation: red to green

The test slices the shipped Mitra mask chain and first row attention, using
16 feature channels, four heads and head width eight. It checks outputs as well
as the actual activation arena:

| Total T | Before bytes | After bytes | Limit |
|---:|---:|---:|---:|
| 1,000 | 260,096,000 | 55,689,216 | 64 MiB |
| 2,000 | 1,032,192,000 | 110,985,216 | 128 MiB |
| 4,000 | 4,112,384,000 | 221,577,216 | 256 MiB |

Weights and caller-owned Q/K/V are excluded from this arena metric; process RSS
includes them. Attention arithmetic remains quadratic. These results establish
no universal RAM limit for other feature counts, concurrency or larger contexts.

A separate projection-memory test is red at 2,162,688 bytes before reordering
bias/GELU and green against its 1.5 MiB bound afterward. Swapped bias operands
and separately observable projection outputs are covered. The K-transpose
regression is red with two transpose ops and green with only V's transpose.

## Whole-process RSS

Mitra regression: 15 features, 500 test rows, query_batch=250, four inference
and DuckDB threads, SQL seed 0.42. Each point is a fresh CPU process returning
all 500 predictions. RSS is Linux `wait4().ru_maxrss` converted from KiB to bytes.
Wall time includes loading, compilation and both query batches. Measurements
use a shared AMD Ryzen 9 3950X (16 cores / 32 logical CPUs), with this task's
other builds and inference stopped. The before grid is frozen Stage 1 evidence,
not the older OOM report.

| Context rows | RSS before (bytes) | RSS after (bytes) | Grid time before (s) | Grid time after (s) |
|---:|---:|---:|---:|---:|
| 1,000 | 1,151,090,688 | 819,679,232 | 115.15 | 126.42 |
| 2,000 | 2,339,536,896 | 1,147,682,816 | 243.31 | 388.86 |
| 4,000 | 6,256,545,792 | 1,740,484,608 | 712.08 | 764.99 |

The 2,000-row peak, **1,147,682,816 bytes**, is **50.94% lower**
and passes the **1,169,768,448-byte** ceiling. The 4,000-row call completes at
**1,740,484,608 bytes**, below **15,000,000,000 bytes**.
Grid times are unpaired observations on a busy host; timing acceptance uses
the separate interleaved experiment below.

The final grid was captured in two serial invocations (`--rows 2000`, then
`--rows 4000 1000`), with fresh processes at every point. The merged records
were checked for identical executable hashes and both RSS gates. Evidence:
[`mitra_rss_before.jsonl`](../test/fixtures/attention_memory/mitra_rss_before.jsonl),
[`mitra_rss_after.jsonl`](../test/fixtures/attention_memory/mitra_rss_after.jsonl).
Candidate executable SHA-256: `c8d696795a673b1ddc7818c1bdd7d90adfb03c39e46eddf5f219189cb86cbf48`.

## Interleaved 1,000-row timing

Three cold-process runs per executable, ordered AB, BA, AB, with identical
seeded SQL and no other builds or inference from this task. Both executables
use four threads with no affinity override.

| Pair | Order | Baseline (s) | Candidate (s) |
|---:|---|---:|---:|
| 1 | AB | 146.29 | 144.22 |
| 2 | BA | 133.49 | 138.42 |
| 3 | AB | 101.66 | 130.73 |

Medians: **133.49 s before**, **138.42 s after**.
Ratio **1.036937**: **3.69% slower**, passing the **1.10** ceiling.
All six calls complete with 500 predictions served on CPU. The observed host
variation is why the stored Stage 1 115-second result is not the timing gate.
Raw samples: [`mitra_timing_interleaved.jsonl`](../test/fixtures/attention_memory/mitra_timing_interleaved.jsonl).

The initial 64-query candidate failed this gate: 152.984 s baseline median,
171.091 s candidate median (11.84% slower). All six samples remain in
[`mitra_timing_64_query_red.jsonl`](../test/fixtures/attention_memory/mitra_timing_64_query_red.jsonl).
Larger tiles reduce kernel calls; direct K reuse removes the redundant copy.
No sample was discarded from either experiment.

## Numerical validation and tests

Final correctness replay passes. The original Mitra fixture is
unchanged. Mitra-v2 references were captured using the preserved **before**
probe (SHA-256 `819ccff2fb73f9e04b4bf953c34ddae1f24147d44f811bd0114afe1a115f0b0e`).
Fixtures record graph and whole-weight hashes, seeds and executable hashes.
Only already-cached weights are read; nothing downloads or converts.

Both models are checked for classification and regression at total T=300 and
T=1,500, 15 features and 64 query rows. Classification requires zero label flips
and max absolute logit drift <=1e-4; regression requires per-element relative
error <=1e-4. All raw outputs are compared. SQL preprocessing/postprocessing is
outside this numerical gate; the RSS grid exercises the complete SQL path.

All eight real-weight cases match exactly: zero label flips, zero logit drift,
and zero regression relative error. The final tabfm C++ suite passes 289 cases
(115,487 assertions); SQL passes 68 cases (2,552 assertions), with 11 guarded
skips (one GPU and ten optional-real-weight tests). The adapter passes 82 cases
(694,377 assertions). All 47 bundled full graphs compile. No TabPFN weights
were loaded or downloaded.

All 55 documentation snippets pass. The checker also required aligning plugin
and skill version headers from 2026.12.05 to the existing release tag 2026.12.08;
this metadata-only alignment passes the static consistency check.

## Reproduction

See the [harness README](../tools/attention_memory/README.md) for standalone
memory/parity builds, RSS and interleaved commands. The release executable uses
GCC, Release optimization, non-native ggml and repository DuckDB v1.5.6.

```bash
export DATAZOO_DISABLE_TELEMETRY=1
taskset -c 0-3 build/release/test/unittest --test-dir . '[tabfm]'
taskset -c 0-3 build/release/test/unittest --test-dir . 'test/*'
# From vendor/anofox-ggml-adapter:
../../build/adapter-tests/adapter_tests
```

The explicit test directory is needed because a direct DuckDB CMake build
otherwise changes into its own source directory and misses tabfm fixtures.
Tabfm correctness suites use a four-CPU affinity mask to bound automatic thread pools
on this busy host. RSS and A/B runs have no affinity override for either binary.
