# Issue #107 — CPU row attention baseline (2026-12-08)

Stage 1 only. Source: `c014cdff0500c44d5de9ee05fbbb7c37955e3df6`
(`feat/mitra-chunked-attention`, stacked on `feat/hf-mirror`). Adapter:
`aba5e293d00c076a96eacc25144cbe69cf442e27`; ggml:
`d9fe7bff3d2bf4d077e25c654486d02c321734aa`. No production implementation has
changed. No commits or submodule updates were made. The memory-estimator
worktree was read for its measurement method; none of its changes were copied.

The historical OOM in [#107](https://github.com/DataZooDE/anofox-tabfm/issues/107)
and the `(H+1) × heads × T × T` analysis in
[MLX_SPIKE_RESULTS.md](MLX_SPIKE_RESULTS.md) motivated this work. Those historical
process RSS figures are not interchangeable with measurements of this revision.

## Where attention is built

The CPU session (`src/tabfm_ggml_session.cpp`, `CreateGgmlSessionState` / `GgmlRun`)
runs the bundled ONNX graphs through the shared adapter. Exporters construct
SDPA; the ONNX graphs spell it as QK MatMul, scaling/masking, Softmax, PV MatMul.
The execution path is `vendor/anofox-ggml-adapter/src/ggml_lower.cpp`:
`fuse_attention` around line 1826, MatMul/Softmax lowering around line 2381,
dead-node elimination around line 2840, and CPU gallocr allocation around line
3101. Fusion is already enabled on CPU and disabled on GPU.

Construction sites:

| Family | Export/source and shipped graph |
|---|---|
| Mitra, Mitra-v2 | `tools/export_mitra/src/export_mitra/mitra_model_patched.py`, `MultiheadAttention.forward` and `Layer.forward`; `resources/graph_mitra_{classification,regression}.onnx`, `graph_mitra2_regression.onnx`. Mitra-v2 classification shares the v1 graph. |
| TabDPT / 1.3 | `tools/export_tabdpt/src/export_tabdpt/tabdpt_patches.py`, patched attention forward; `resources/graph_tabdpt{,13}_{classification,regression}.onnx`. 64 thinking tokens extend context and query lengths. |
| Orion BiX / MSP | `tools/export_orion_{bix,msp}/src/export_orion_{bix,msp}/`, standard column/row/ICL attention; `resources/graph_orion_{bix,msp}_classification.onnx`. |
| TabICL-v2 | `tools/export_tabicl/src/export_tabicl/{export,tabicl_patches,split,kv}.py`; `resources/graph_tabicl_{classification,regression}.onnx`. Column attention uses 128 inducing points; full-context ICL attention is the quadratic candidate. |
| Kumo small / medium / large | `tools/export_kumo/src/export_kumo/kumo_patches.py`, `_GqaFunctional.scaled_dot_product_attention`; `resources/graph_kumo_{small,medium,large}_{classification,regression}.onnx`. |
| Nori 30M / 1.5 | `tools/export_nori/src/export_nori/{configs,nori_patches}.py`, full sequence attention and context attention policy; `resources/graph_nori{30m,15}_regression.onnx`. |

## Actual CPU fusion versus logical score size

The shape probe compiles all **47 full bundled graphs**, without inference or
real weights. No checkpoints were downloaded, including TabPFN. Raw results:
[`cpu_inventory_before.json`](../test/fixtures/attention_memory/cpu_inventory_before.json).
Symbols: T=total input rows, S=context rows, H=features. Table values use
T=4,000, S=3,750, H=15, batch=1, float32. Bytes are **per score tensor**, not
per model, per layer summed, or process RSS. Rectangular T×S attention is also
quadratic when S grows with T.

| Model | Largest row/ICL logical score shape / bytes | Full row scores materialized on current CPU? |
|---|---|---|
| Mitra classification / regression; Mitra-v2 | `[H+1,4,T,T]`: **4,096,000,000** | **Yes**. 23 live row softmaxes and 23 feature softmaxes, zero flash ops. |
| TabDPT / TabDPT-1.3 | `[1,8,T+64,S+64]`: 496,003,072 | No; 32 flash ops. Regression's remaining softmax is its output distribution. |
| Orion-BiX | `[1,4,S,S]`: 225,000,000 (test attention `[1,4,T-S,S]`: 15,000,000) | No; 33 flash ops, no softmax. |
| Orion-MSP | Same row/ICL sizes as BiX | No; 30 flash ops. Ten remaining softmaxes are feature-scale attention, linear in T. |
| TabICL-v2 classification / regression | `[1,8,T,S]`: 480,000,000 | No; 21 flash ops, no softmax. |
| Kumo small / medium | `[1,8,T,T]`: 512,000,000 | No; 24 / 66 flash ops, no softmax. |
| Kumo large | `[1,16,T,T]`: 1,024,000,000 | No; 66 flash ops, no softmax. |
| Nori-30M | `[9,4,T,S]`: 2,160,000,000; support `[9,4,S,S]`: 2,025,000,000 | No; 84 flash ops, no softmax. |
| Nori-1.5 | `[H,4,T+S,S]`: 6,975,000,000 | No; 61 flash ops, no softmax. |

For all “No” rows the allocated **full score tensor** bytes are zero. This does
not claim zero attention memory, zero quadratic masks, or linear whole-model RSS.
The existing fusion casts masks to float16 and repeats key masks over query
rows; that can still allocate `2 × batch × mask_heads × query_rows × key_rows`
bytes. Genuine pairwise masks can also remain quadratic. Feature attention and
induced attention were distinguished from full row attention when reading the
inventory, rather than treating every remaining Softmax as a failure.

The broader scan finds the same existing flash fusion in tabfm-v1/v1.1,
EXAONE-Tabular, Causilo/1.5, InPriorA, LimiX-2M/2, and all bundled TabPFN
v2/2.5/2.6/3/3.5/3.5-fast graphs. Their full row/ICL score tensors also allocate
zero bytes after fusion. The JSON gives each variant's exact logical dimensions
and bytes; remaining softmaxes are output distributions or feature-local terms.
Thus Mitra and Mitra-v2 are the concrete full-row **score-materialization**
candidates for Stage 2 on this revision.

## Why Mitra misses the existing fusion

The shipped first row attention is `node_MatMul_152` -> `node_Add_153` ->
`node_Softmax_154` -> `node_scaled_dot_product_attention`. Its additive mask is
`view_2`, produced by Reshape(Expand(Where(...))). The Where arms are themselves
expanded/unsqueezed arrays of zero and -1e9, not scalar constants.
`fuse_attention`'s `is_mask` calls `scalar_of` on each Where arm; `scalar_of`
requires `floats.size()==1`. It therefore rejects this mask, even though its
values are semantically a key-padding mask. Mitra's wrapper puts the whole
table in both support and query streams and masks keys after S, so its score
length is T, not just S.

Recognizing the expanded constant arms alone is insufficient for the requested
linear scratch bound: the existing fused path would repeat the F16 mask to
`[H+1,1,T,T]`, **512,000,000 bytes** here. Stage 2 must address mask storage as
well as score fusion. The red test includes both and does not prescribe a
specific implementation.

The vendored `ggml_flash_attn_ext` API and its CPU tiled implementation are
available (`vendor/ggml/src/ggml.c`, `ggml_flash_attn_ext_impl`; `src/ggml-cpu/ops.cpp`,
`ggml_compute_forward_flash_attn_ext_tiled`). The API currently requires a
contiguous F16 mask, and the CPU kernel indexes one mask row per query. A simple
zero-stride broadcast view therefore cannot be assumed to work without checking
that contract. This is inspection only; no fusion or kernel code was changed.

## Red memory evidence

`test/cpp/test_tabfm_attention_memory.cpp` extracts the production attention
slice with its actual mask chain. Synthetic projected Q/K/V use four heads,
16 feature/label streams and head width 8 (released width 128). This keeps
linear input storage small while retaining the exact quadratic score shape.
The outputs are checked before the memory assertion. `ActivationBytes()` is
the actual ggml CPU allocator arena after execution, excluding caller inputs
and weights; it includes graph intermediates and outputs. It does not expose
the CPU executor's separate per-thread kernel work buffer. The process-RSS grid
measures that buffer and every other resident allocation as well.

| T | Measured attention arena | Required limit | Result |
|---:|---:|---:|---|
| 1,000 | 260,096,000 bytes | 67,108,864 bytes | FAIL |
| 2,000 | 1,032,192,000 bytes | 134,217,728 bytes | FAIL |
| 4,000 | 4,112,384,000 bytes | 268,435,456 bytes | FAIL |

Doubling T approximately quadruples the allocation. Every case has zero flash
ops. Catch2: **12 assertions passed, 3 failed**, exit 3, all failures at the
intended memory bounds. Build and reproduction instructions:
[`tools/attention_memory/README.md`](../tools/attention_memory/README.md).

## Frozen real-weight numerical baseline

[`mitra_cpu_before.json`](../test/fixtures/attention_memory/mitra_cpu_before.json)
was captured before any implementation changes, using the current adapter and
cached real classification and regression checkpoints. It contains four cases:
T=300 and T=1,500 for each task, H=15, 64 query rows, fixed seeds, four CPU
threads, batch-invariant executor configuration. Ext-graph nodes are identical
to the production graph nodes; every external offset and shape was checked
against the safetensors header. Weight and graph hashes accompany each case.

These are nondegenerate fixtures: classification's 64 query predictions cover
all three generated classes (25/14/25 and 23/20/21); query regression outputs
span approximately 0.148–0.798 and 0.154–0.861. The replay gate compares raw
outputs, including every query row: **zero label flips and max absolute logit
drift <=1e-4**, regression **max per-element relative error <=1e-4** with only a
1e-12 denominator floor. No relaxed probability or correlation metric is used.
The gate's self-test rejects injected label flips, logit drift, relative drift,
zero-denominator drift, nonfinite data and length mismatches.

Replaying the **unmodified** CPU implementation against the frozen fixture
passed all four cases (exit 0): classification had zero label flips and maximum
absolute logit drift 0 at both sizes; regression's maximum relative error was
0 at both sizes. See
[`parity_replay_before.txt`](../test/fixtures/attention_memory/parity_replay_before.txt).
This verifies the baseline/gate wiring; it is not a claim that Stage 2 exists
or has passed. The fixture SHA-256 remained
`fc325793dc90f0c385dad93ff50e52e0179d6d827e301c10061efb01732cd3a0`.

## SQL peak RSS baseline

The grid uses 1,000 / 2,000 / 4,000 context rows, 15 features,
500 test rows, query_batch=250, four inference threads and four DuckDB threads.
Host: AMD Ryzen 9 3950X, Linux x86_64, approximately 125 GiB RAM. This host is
large enough to measure the 4,000-row call rather than intentionally killing
the process at 15 GB; the Stage 2 gate checks peak RSS against 15 decimal GB.

The baseline DuckDB binary is the existing Release build in
`../anofox-tabfm-mirror/build/stage1/duckdb`, with the same clean source HEAD and
adapter revision as this worktree. Its SHA-256 is recorded in every result.
It statically links the extension. The standalone probe is built freshly in
this worktree. This task runs no other inference or builds concurrently with the RSS
grid. Wall time is cold end-to-end process time, not just kernel time.

Raw evidence:
[`mitra_rss_before.jsonl`](../test/fixtures/attention_memory/mitra_rss_before.jsonl).
Each call returned 500 rows, reported `device=cpu`, and exited 0.

| Context rows | Total T per batch | Peak RSS (bytes) | Peak RSS (GiB) | Wall (seconds) |
|---:|---:|---:|---:|---:|
| 1,000 | 1,250 | 1,151,090,688 | 1.072 | 115.15 |
| 2,000 | 2,250 | 2,339,536,896 | 2.179 | 243.31 |
| 4,000 | 4,250 | 6,256,545,792 | 5.827 | 712.08 |

**The current revision already completes the 4,000-row grid point below 15 GB.**
Do not present the historical issue's OOM or 6.8 GB figure as a reproduction on
this revision. This run does not impose a 15 GB cgroup limit; it establishes
that measured peak RSS is below that ceiling. The C++ test remains red and
proves that the score allocation itself still grows quadratically.

Stage 2's relative targets use these fresh numbers: 2,000-row peak RSS must be
**<=1,169,768,448 bytes**, and 1,000-row end-to-end time must be **<=126.67 s**
(the script compares unrounded values). The 4,000-row completion/15 GB gate
must continue to pass. The other models already fuse scores; improvements
there need to distinguish any remaining masks from already-eliminated scores.

Stage 1 is complete. Stop here for the orchestrator's commit; no Stage 2
implementation or public row-budget changes have been made.
