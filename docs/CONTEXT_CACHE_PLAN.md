# Context cache, next steps: design and tabicl-v2 spike (#37), 2026-11-01

**Status: Stage 2 green (2026-12-08), ready for the orchestrator's commit.** Phase 3
canonical support order and all twelve Phase 4 pairs pass the frozen real-weight,
batching, SQL, timing and one-call RSS gates. Scope: Orion BiX/MSP, Kumo
small/medium/large, TabDPT and TabDPT v1.3; no other models. No pair was excluded,
no new weight files were required, and no combined graph or frozen fixture changed.
[Phase 1](#phase-1-what-shipped) and [Phase 1b](#phase-1b-admission-on-the-second-sighting)
remain historical records; their caller-order restriction is superseded below.
Background: [archive/KV_CACHE_DESIGN.md](archive/KV_CACHE_DESIGN.md), which records what shipped in #38 and #40.

## Phase 3: canonical support order

Owner accepted the one-time caller-order shift on 2026-12-08: at most 1.6e-4 log-probability /
5.2e-5 × std(y) for `tabicl-v2`. The preprocessor sorts support rows on every engine call for an
exact pair, independently of the cache switch, before target encoding and key construction.
The comparison is numeric lexicographic encoded features, then numeric regression target or
lexicographic classification label, then source index for equal rows. Signed feature and target zero is
normalized; numeric and datetime imputation sums are computed in numeric order. Scaling follows sorting; fitted outputs use the inverse row mapping. No pointer/hash
order or platform byte order enters the comparison. Feature ordinal encoding retains its existing
first-appearance behavior: if a shuffle changes the encoded values, it can still miss.
The historical Phase 1b decision below is superseded by this accepted sort on **both** execution paths.
Classification labels already use alphabetical encoding; the earlier first-appearance label note
below referred incorrectly to the feature encoder.

Stage 2 checkpoints are in `.codex-commits.md`; the complete measured table and retained
samples are below. The frozen Stage 1 gates remain unchanged. No additional weight files
have been introduced.

Phase 3 measurements (2026-12-08, S/Q/H, wall seconds, GiB): five alternating cold-process
rounds, pre-change binary 7740730 combined against canonical split. Both arms warm their model session
before latency measurement; RSS uses separate single-call processes. Shared host; medians only.

| task | S/Q/H | off | warm | one-call RSS before / after GiB |
|---|---|---:|---:|---:|
| classification | 64/16/10 | 0.2605 | 0.1170 | 0.185 / 0.202 |
| classification | 375/16/10 | 1.3640 | 0.6500 | 0.221 / 0.288 |
| regression | 64/16/10 | 0.3975 | 0.1860 | 0.176 / 0.198 |
| regression | 375/16/10 | 2.2015 | 1.6070 | 0.241 / 0.313 |

RSS adds 0.017–0.072 GiB for the pair sessions/state, below the previously documented ~200 MB second-session
cost. An initial three-round run had a slower warm small-regression median (0.484 vs 0.3455 s); the
five-round repeat above is reported alongside that observation, not as a claim of noise-free timings.
The Stage 1 real SQL shuffle gates and all six cache C++ tests pass. Documentation checker: 55 PASS,
0 FAIL, 0 STALE (22 network snippets skipped). Raw measurement logs are named in `.codex-commits.md`.

## Phase 4: Orion results

Both classification pairs pass the frozen ggml gates at S/Q/H=12/5/4 and 33/9/7,
plus the unchanged combined-graph comparison at 375/16/10,
including fitted rows, zero label flips, one prepare per batched call, warm reuse and a
changed-label control. BiX maximum raw logit difference is at most 9.54e-7; MSP at most
2.87e-6. Their real SQL gates each pass 29 assertions. Initializer names map directly to
the unchanged mirror files; no weight upload is needed.

| model | S/Q/H | off s | warm s | one-call RSS before / after GiB |
|---|---|---:|---:|---:|
| orion-bix | 12/5/4 | 0.0975 | 0.0540 | 0.156 / 0.166 |
| orion-bix | 33/9/7 | 0.2885 | 0.0440 | 0.162 / 0.170 |
| orion-bix | 375/16/10 | 1.0155 | 0.1340 | 0.221 / 0.254 |
| orion-msp | 12/5/4 | 0.1675 | 0.0290 | 0.180 / 0.206 |
| orion-msp | 33/9/7 | 0.3275 | 0.1400 | 0.198 / 0.212 |
| orion-msp | 375/16/10 | 1.3870 | 0.2260 | 0.230 / 0.283 |

Timing: three alternating cold-process rounds, except BiX 33/9/7: seven rounds after
an initial slower warm median (0.072 vs 0.0635 s). A separate attempted repeat was
invalidated by relinking the binary during a sample; the reported repeat uses an immutable
binary snapshot. RSS adds 0.008–0.033 GiB for BiX and
0.014–0.053 GiB for MSP, from the prepare/query sessions and state, below TabICL's previously
documented ~200 MB second-session cost. Raw logs are in the checkpoint.

Canonical-sort sensitivity versus the pre-change combined binary, all rows/all three
class log-probabilities: zero label flips; zero difference at the two small shapes;
at 375/16/10, BiX max 4.738e-6 and MSP max **5.716e-4** log-probability. This is the
measured one-time sort shift, distinct from the much tighter split-versus-combined bound
on the same sorted sequence. MSP's sparse-row PMA feature count must use integer ceiling
arithmetic: float-to-int conversion froze the tracing width in the first split export.
The corrected export remains dynamic and passes both frozen shapes.

## Phase 4: Kumo results

Small, medium and large pass both frozen tasks and the added 375/16/10 comparison.
The largest classification difference is 1.15e-5 raw logits; the largest relative
regression error is 1.80e-7. There are zero classification label flips. Each size
passes 45,512 assertions across its raw and SQL gates (small was run in two commands).

The pair uses upstream Cache record/replay, preserving grouped-query attention.
Prepare derives `train_size` from support length. `cat_mask` and `d` are explicit
prepare inputs, are hashed and fully compared in the key, and cross to query as
prepared state. Real-weight controls change each independently, require an encode,
compare against the original combined graph, and verify a subsequent hit. This
extends the frozen baseline gate rather than replacing it. Original x/y-only pairs
retain their key and byte accounting. No new or transformed weight files are needed.

## Phase 4: TabDPT results

Both versions pass classification and regression at 12/5/4, 33/9/7 and 375/16/10,
including every fitted row, final single-row query batches, encode counters and
changed-label controls. Each version passes 35,666 assertions across three raw/SQL
test cases. Maximum raw classification differences: v1.2 4.77e-6, v1.3 7.63e-6;
regression is bit-identical at these shapes. Zero classification labels flip.

Prepare carries both rounds of support-only clipping bounds, feature mean/std,
per-layer K/V including thinking rows, and regression target scaling. Query uses
the cached row count for attention temperature. V1.3's task-specific target
encoders remain in prepare. Initializer names and mirrored weights are unchanged.
An independent ONNX Runtime diagnostic reached 1.012e-4 versus a frozen ggml
classification output; the required ggml pair-versus-combined gate above remains
1e-4 and passes without relaxation.

## Stage 2 release measurements

All 40 rows below pass: warm is faster, all classification labels agree, raw logit
error is at most 1e-4 and relative regression error at most 1e-4. C = classification
(absolute raw-logit error); R = regression (relative error, denominator
`max(abs(combined), 1e-12)`). Zeros are observed equality on these inputs, not a
claim about every possible dataset. S/Q/H = support/query/features.

**Protocol.** Alternating cold processes AB/BA/AB, medians on the shared host,
4 model threads. Off uses the saved pre-change combined executable (7740730);
on uses immutable per-family implementation snapshots. Latency excludes initial
session construction; first/second timings remain in the sample artifact. RSS is
measured separately in processes making exactly one call: old combined versus
new uncached prepare/query. Units are GiB (the harness's legacy field is named
`peak_rss_gb`). Both arms use the same affinity within each run: cores 0–3 for
TabICL, Orion, Kumo small/medium; 4–7 for Kumo large and TabDPT, while regression
tests used 0–3. Compare within rows, not absolute times across model runs.

Five rounds except Orion's initial three-round blocks, BiX 33/9/7's seven-round
repeat, and Kumo small's three-round 375/16/10 / seven-round tiny-shape blocks.
Slower initial pilots are retained: TabICL small regression; BiX 33/9/7; Kumo
small classification 33/9/7 and regression 12/5/4. The BiX relink-invalidated
repeat and incomplete Kumo-large samples from a paused timing run are excluded.
No failing sample was removed from a selected complete run.

| model | task | S/Q/H | off s | warm s | one-call RSS before / after GiB | max pair diff |
|---|---|---|---:|---:|---:|---:|
| tabicl-v2 | C | 64/16/10 | 0.2605 | 0.1170 | 0.185 / 0.202 | 0 |
| tabicl-v2 | C | 375/16/10 | 1.3640 | 0.6500 | 0.221 / 0.288 | 0 |
| tabicl-v2 | R | 64/16/10 | 0.3975 | 0.1860 | 0.176 / 0.198 | 0 |
| tabicl-v2 | R | 375/16/10 | 2.2015 | 1.6070 | 0.241 / 0.313 | 0 |
| orion-bix | C | 12/5/4 | 0.0975 | 0.0540 | 0.156 / 0.166 | 9.54e-07 |
| orion-bix | C | 33/9/7 | 0.2885 | 0.0440 | 0.162 / 0.170 | 9.54e-07 |
| orion-bix | C | 375/16/10 | 1.0155 | 0.1340 | 0.221 / 0.254 | 0 |
| orion-msp | C | 12/5/4 | 0.1675 | 0.0290 | 0.180 / 0.206 | 2.86e-06 |
| orion-msp | C | 33/9/7 | 0.3275 | 0.1400 | 0.198 / 0.212 | 1.91e-06 |
| orion-msp | C | 375/16/10 | 1.3870 | 0.2260 | 0.230 / 0.283 | 0 |
| kumo-tabular-small | C | 12/5/4 | 0.1455 | 0.0490 | 0.185 / 0.201 | 4.53e-06 |
| kumo-tabular-small | C | 33/9/7 | 0.2190 | 0.1470 | 0.176 / 0.189 | 7.63e-06 |
| kumo-tabular-small | C | 375/16/10 | 1.5540 | 0.9410 | 0.610 / 0.382 | 0 |
| kumo-tabular-small | R | 12/5/4 | 0.1845 | 0.0720 | 0.166 / 0.181 | 0 |
| kumo-tabular-small | R | 33/9/7 | 0.2905 | 0.1420 | 0.182 / 0.188 | 0 |
| kumo-tabular-small | R | 375/16/10 | 1.6255 | 0.2900 | 0.619 / 0.364 | 0 |
| kumo-tabular-medium | C | 12/5/4 | 0.3505 | 0.1570 | 0.304 / 0.350 | 3.81e-06 |
| kumo-tabular-medium | C | 33/9/7 | 0.9060 | 0.2820 | 0.317 / 0.394 | 1.14e-05 |
| kumo-tabular-medium | C | 375/16/10 | 5.5620 | 2.1820 | 1.472 / 0.841 | 0 |
| kumo-tabular-medium | R | 12/5/4 | 0.3620 | 0.1300 | 0.308 / 0.356 | 0 |
| kumo-tabular-medium | R | 33/9/7 | 0.4835 | 0.2300 | 0.315 / 0.392 | 7.85e-08 |
| kumo-tabular-medium | R | 375/16/10 | 6.2250 | 3.0860 | 1.478 / 0.845 | 0 |
| kumo-tabular-large | C | 12/5/4 | 0.8050 | 0.1910 | 0.872 / 0.917 | 3.1e-06 |
| kumo-tabular-large | C | 33/9/7 | 1.2095 | 0.5210 | 0.878 / 0.958 | 5.36e-06 |
| kumo-tabular-large | C | 375/16/10 | 9.8410 | 1.9740 | 2.060 / 1.430 | 0 |
| kumo-tabular-large | R | 12/5/4 | 0.5395 | 0.0950 | 0.875 / 0.941 | 1.19e-07 |
| kumo-tabular-large | R | 33/9/7 | 1.6075 | 0.4540 | 0.885 / 0.965 | 1.8e-07 |
| kumo-tabular-large | R | 375/16/10 | 9.8055 | 2.9130 | 2.060 / 1.430 | 0 |
| tabdpt | C | 12/5/4 | 0.2810 | 0.1100 | 0.293 / 0.338 | 4.77e-07 |
| tabdpt | C | 33/9/7 | 0.3095 | 0.1110 | 0.317 / 0.354 | 4.77e-06 |
| tabdpt | C | 375/16/10 | 1.0840 | 0.2830 | 0.316 / 0.469 | 0 |
| tabdpt | R | 12/5/4 | 0.2180 | 0.1750 | 0.297 / 0.324 | 0 |
| tabdpt | R | 33/9/7 | 0.3150 | 0.0930 | 0.294 / 0.333 | 0 |
| tabdpt | R | 375/16/10 | 1.1485 | 0.2550 | 0.317 / 0.473 | 0 |
| tabdpt-v1-3 | C | 12/5/4 | 0.1730 | 0.0520 | 0.290 / 0.323 | 7.63e-06 |
| tabdpt-v1-3 | C | 33/9/7 | 0.1660 | 0.0460 | 0.306 / 0.329 | 4.77e-06 |
| tabdpt-v1-3 | C | 375/16/10 | 0.8410 | 0.3220 | 0.297 / 0.482 | 0 |
| tabdpt-v1-3 | R | 12/5/4 | 0.2625 | 0.0320 | 0.292 / 0.323 | 0 |
| tabdpt-v1-3 | R | 33/9/7 | 0.2500 | 0.0900 | 0.300 / 0.344 | 0 |
| tabdpt-v1-3 | R | 375/16/10 | 1.1935 | 0.2250 | 0.317 / 0.486 | 0 |

**One-call memory.** Maximum increases by family: TabICL 0.072 GiB, BiX 0.033,
MSP 0.053, Kumo small 0.016, medium 0.077, large 0.080, TabDPT 0.156 and v1.3
0.185 GiB (about 199 MB). None exceeds the previously documented roughly 200 MB
second-session example. These are total observed RSS differences, not an allocator
breakdown: prepare/query share loaded weight storage, but retain separate compiled
graphs/working buffers and host state/input copies. Kumo's large-shape RSS is lower;
in particular its combined grouped-query path computes full-row context and query
branches before selecting by train mask, whereas the pair queries only Q rows.
The largest observed reduction is 0.633 GiB. No new weight allocation format or
new mirrored file is involved.

**One-time canonical-sort shift.** Separate old/new cache-off comparisons over
all fitted and query rows, using `tools/bench/context_cache_sort.py`. All seven
Phase 4 models have zero classification label flips. Both small shapes are
unchanged; the maxima below occur at 375/16/10. These are order sensitivity,
not the pair errors in the table above. TabICL retains the owner's accepted
1.6e-4 log-probability / 5.2e-5 × std(y) bound from Phase 3.

| model | maximum C log-probability shift | maximum R shift / std(y) |
|---|---:|---:|
| orion-bix | 4.738e-06 | — |
| orion-msp | 0.0005716 | — |
| kumo-tabular-small | 3.32e-07 | 3.962e-07 |
| kumo-tabular-medium | 1.992e-07 | 3.289e-06 |
| kumo-tabular-large | 2.098e-07 | 4.36e-06 |
| tabdpt | 1.983e-06 | 2.779e-06 |
| tabdpt-v1-3 | 1.354e-05 | 2.779e-06 |

**Evidence and verification.**
- [Raw timing/RSS samples and protocols](../tools/bench/results/context_cache_stage2.jsonl):
  binary hashes, affinity, counters, all four phases and retained pilots;
  summary rows with `used_for_gate: true` produce the table above.
- [Raw pair errors](../tools/bench/results/context_cache_stage2_parity.json) and
  [sort shifts](../tools/bench/results/context_cache_stage2_sort.jsonl).
- Full default C++/SQL suite: **363 cases, 134,185 assertions passed**, 13
  environment-gated skips. The requested real-weight suites ran separately.
  The graph census executes all 75 CPU graphs, including every new pair.
- Documentation checker: **55 PASS, 0 FAIL, 0 STALE**, 22 network snippets skipped.
  Frozen fixtures and existing combined resources have no diff; HEAD is 7740730.

## Phase 1: what shipped

**Surface.** No new function.
- `anofox_tabfm_context_cache` defaults to `true` and is the kill switch.
- `anofox_tabfm_context_cache_memory` (default `'256MB'`, `'0'` keeps nothing) bounds the cached contexts per
  loaded model (per backend, i.e. per model, task, revision, device, precision). It is instance-wide (GLOBAL
  scope; `SET SESSION` is refused) and read when a statement runs.
- `opts := MAP{'query_batch': 'N'}` scores a call's test rows N per forward pass against one encoded context.
- `tabfm_models()` gains `context_cache` (marks the cached session's row) and `context_bytes`,
  `context_entries`, `context_hits`, `context_misses`. Hits and misses count lookups, one per call.

**Graphs.** `export_tabicl --split-context` writes the kv pair (`kv.py`) for both tasks, and `resources/`
bundles it for `tabicl-v2`. The regression pair z-scores `y` in prepare, carries `y_mean`/`y_std` as state and
returns the mean over the quantiles, inverse-scaled, as the shipped regression graph does. Both halves inject
through their own tensor maps by name, so no header sha is involved (the pinned weights' header shas are
unchanged; the gate ran on the pinned revision `4dcd344e`).

**Exactness on the real weights** (`gate_context_cache`, pair vs the shipped combined graph, ORT, CPU):
- classification, 11 tables (breast_cancer, digits, random labels; S 64-1000, Q 16-128): 0 label differences
  on test and context rows, max |Δlogit| 1.9e-05; re-batching bit-identical; the permuted-label control moves
  the answers by 0.46-9.8 logits;
- regression, 6 tables (diabetes, a synthetic nonlinear target; S 64-1000): max |Δyhat| 2.8e-06 x std(y);
  re-batching within 7.8e-07 x std(y); the control moves the answers by 1.8-2.4 std(y);
- through the extension (`test/sql/tabfm_context_cache_real.test`, 600 rows x 10 features): every row equal to
  the kill switch's, labels identical, |Δscore| ≤ 1e-5, regression |Δ| ≤ 4e-5 at std(y) ≈ 3.9.

**Speed through `tabfm_classify` / `tabfm_regress`** (built-in `tabicl-v2`, CPU, H = 100, `SET threads = 4;
SET anofox_tabfm_threads = 4`, single-relation form so each call returns S + Q rows). Two rounds of one *off*
process (combined graph, 5 timed calls) and one *on* process (5 x [cold, warm]); medians of the 10 values per
cell. *cold* is a support table the cache has never seen (one feature of one row perturbed). Cells are wall
seconds / CPU seconds (user + sys). The machine was shared (load average 12-40 on 32 cores): read the ratios.
Single cells swing; *off* at S=375, Q=16 came out slower than at Q=128, which is load, not the model.

| task | S | Q | off | cold | warm | warm vs off, CPU | warm vs off, wall | cold vs off, CPU |
|---|---|---|---|---|---|---|---|---|
| classification | 64 | 16 | 1.45 s / 6.6 | 1.56 s / 7.6 | 0.24 s / 1.15 | **5.7x** | 6.1x | 1.15x |
| classification | 375 | 16 | 3.41 s / 16.0 | 2.67 s / 12.6 | 0.13 s / 0.62 | **26.0x** | 25.7x | 0.79x |
| classification | 375 | 128 | 1.78 s / 8.7 | 1.69 s / 7.8 | 0.35 s / 1.64 | **5.3x** | 5.1x | 0.90x |
| classification | 1000 | 16 | 3.73 s / 14.6 | 3.70 s / 15.9 | 0.15 s / 0.60 | **24.5x** | 24.6x | 1.09x |
| classification | 1000 | 128 | 4.09 s / 18.1 | 3.84 s / 18.7 | 0.41 s / 1.65 | **10.9x** | 10.1x | 1.03x |
| regression | 375 | 16 | 1.52 s / 6.0 | 1.42 s / 5.9 | 0.11 s / 0.43 | **13.8x** | 14.1x | 0.99x |
| regression | 1000 | 16 | 3.69 s / 14.7 | 3.72 s / 16.5 | 0.15 s / 0.58 | **25.1x** | 25.0x | 1.12x |
| regression | 1000 | 128 | 4.96 s / 22.2 | 4.71 s / 21.4 | 0.47 s / 2.13 | **10.4x** | 10.6x | 0.96x |

**Chunked scoring in one call** (the `--test-chunk` case from #37): every call a new support table, so every
call is cold; *off* re-encodes the context per batch, *on* encodes it once.

| task | S | Q | query_batch | cache off | cache on | CPU | wall |
|---|---|---|---|---|---|---|---|
| classification | 450 | 128 | 32 | 9.89 s / 39.0 | 2.24 s / 10.1 | **3.9x** | 4.4x |
| classification | 1000 | 512 | 128 | 16.59 s / 80.7 | 5.72 s / 26.0 | **3.1x** | 2.9x |

**Review round (#96).** The crew review's changes, all in this PR:
- The cached (split) session has its own slot beside the combined one (`SessionKey` adds the split flag).
  Before, generation/imputation (which never use the cache) and a connection with the kill switch on rebuilt
  the shared slot as combined and emptied the cache on every alternation. "Split and combined must not
  coexist" was a leftover of #40's opt-in, single-context design, not a correctness requirement.
- `SplitOrtBackend` locks its own list; a multi-connection stress test ('auto' and 'cpu' connections, mixed
  contexts, `query_batch`, budgets changing underneath including '0', unloads in flight) checks answers
  against the sequential run and the counters' invariants. Not run under TSan.
- A pair is served only if `ContextCachePairProblem` finds nothing: prepare takes `(x, y)` and emits
  `context_logits` and every state tensor query reads, query emits `logits`, and the combined graph takes
  nothing beyond `(x, y)` (the historical restriction; Stage 2 adds the explicitly keyed
  Kumo auxiliary contract described below). Checked from the graphs before a
  session is built; the memo is keyed by path, size and mtime. A failing pair falls back to the combined graph.
- `query_batch` looks the context up once per call and runs the query graph on slices of the caller's buffer.
- Memory: the cache is trimmed before the `anofox_tabfm_max_memory` check, and bytes retained by the cache are
  not recorded as forward cost. Default budget 1 GB -> 256 MB (RSS numbers in the CHANGELOG).
- The bundled pair is pinned by a default-CI C++ test (resolved by id, byte-equal to `resources/`, contract
  holds).

**Memory measured** (real `tabicl-v2`, CPU, RSS of the `duckdb` process): one call at S = 375, H = 100 is
1.27 GB with the cache off and 1.58 GB with it on (two ORT sessions, +310 MB, of which 39 MB is the cached
context). After three calls: 2.29 GB off, 1.69 GB on. A 500-group aggregate (64 support + 4 query rows per
group, H = 20; each context about 7.9 MB): 0.58 GB off, 1.72 GB on at a 1 GB budget (127 contexts kept),
1.15 GB at 256 MB (32 kept).

**Small batches** (S = Q = 2000, H = 100, one call each; wall / CPU seconds): off, one pass 14.2 / 66.6; on, cold:
one pass 14.5 / 69.7, `query_batch` 256 13.4 / 58.9, 16 17.7 / 87.0, 1 119 / 531. The per-call O(S x H) overhead is
gone; what remains at tiny batches is the query graph's fixed cost per pass (about 60 ms at 2000 support rows).

**Where it departs from the plan.**
- *A pair without `context_logits` is no longer served*, rather than kept opt-in. With the setting default-on,
  "opt-in" would have needed a third state; the only such pair is the CI fixture's, and no released model
  ships one. `test/sql/tabfm_context_cache.test` pins that it is ignored.
- *GPU sessions bypass the cache* (the plan's fallback, done by device rather than by error): the split path is
  only ever considered when the resolved device is the CPU (`UseContextCache`, unit-tested without a GPU), so
  CUDA/ROCm/MLX sessions are built and served exactly as before.
- *Eviction is LRU per backend*: a hit moves the context to the front; a lowered budget applies on the next call.
- *Not done in this phase:* canonical row order (a reordered support table misses; safe, pinned by a test),
  an admission rule for single-use contexts (e.g. cache on the second sighting of a hash), and real-weight
  parity in CI (no real-weights CI job exists; `gate_context_cache` and `tabfm_context_cache_real.test` are a
  manual gate).
- *Not run:* the reporter's 28-dataset harness (the external check), TSan, and anything on a GPU.

## Phase 1b: admission on the second sighting

Both follow-ups from Phase 1's "not done" list were tried. One shipped; the other was measured and dropped.

**1. Admission (shipped).** `anofox_tabfm_context_cache_admit` (default `'second'`, instance-wide like the
budget, `SET SESSION` refused) keeps an encoded context only the second time its key is seen.
- The first sighting runs prepare + query exactly as before, so the answers are the same. It serves every
  `query_batch` pass of its own call from one encode (#37's promise), then drops the context.
- Sightings are a bounded LRU of 64-bit key hashes (`ContextSightings`, 4096 per loaded model, about 256 KB),
  never the rows. Every lookup is a sighting, hits included, so a context in use that is evicted is kept again
  on its next miss. A hash collision only admits a context one sighting early; a hit still needs the full
  compare.
- `'first'` restores Phase 1's eager admission.

Why a setting. The default is right for unknown workloads: a `GROUP BY` of single-use contexts no longer fills
the budget. It does cost one extra encode for every reused context, and that extra encode is a whole cold call:
up to about 4 s CPU at S = 1000, H = 100. A caller who knows a context will be reused (a scoring service over
one training table, an interactive what-if session, chunks of one test set sent as separate calls) gets
Phase 1's behaviour back with one `SET`, without turning the cache off. The setting also lets the LRU and
budget tests pin one step per call.

`tabfm_models()` gains `context_first_seen`: misses whose key was not in the window. Under `'second'` those
contexts answered their call and were not kept, so `context_misses - context_first_seen` counts the contexts
that were kept (or dropped as larger than the budget). Hits and misses still count lookups, one per call; each
miss is exactly one prepare run (pinned by a C++ test).

**Memory.** Measured with the real `tabicl-v2` weights on the CPU, `SET threads = 4; SET anofox_tabfm_threads = 4`, as RSS
of the `duckdb` process. The workload is Phase 1's 500-group aggregate: 64 support + 4 query rows per group,
H = 20, each context about 7.9 MB, default budget 256 MB. Three processes per mode; medians. The machine was
shared, with a load average of 19-56 on 32 cores.

| mode | RSS after the aggregate | contexts kept | aggregate wall / CPU s |
|---|---|---|---|
| cache off | 0.73 GB | (none) | 54.3 / 215 |
| on, `'first'` (Phase 1) | 1.18 GB | 32 (252 MB) | 51.8 / 287 |
| on, `'second'` (default) | 0.97 GB | 0 | 49.6 / 260 |

The 0.24 GB that remains over *off* is the second ORT session (prepare + query), which Phase 1 measured at about
+310 MB. No context of the 500 is resident. The CPU time is noise-dominated, but the cold path at S = 64 has
cost about 1.15-1.2x the combined graph since Phase 1.

**Speed.** Measured through `tabfm_classify` / `tabfm_regress`, built-in `tabicl-v2`, CPU, H = 100, same thread settings.
There were two rounds. Each round ran one *off* process (4 timed calls) and one *on* process; in the *on*
process, each of 4 fresh support tables was called three times (1st, 2nd, 3rd sighting) and then once in a
shuffled row order. Cells are medians of 8 values, wall s / CPU s (user + sys). Load average 19-56: read the
ratios.

| task | S | Q | off | 1st | 2nd | 3rd (warm) | shuffled | warm vs off, CPU | Phase 1 warm vs off, CPU |
|---|---|---|---|---|---|---|---|---|---|
| classification | 375 | 16 | 1.42 / 6.29 | 1.61 / 6.81 | 1.57 / 7.38 | 0.12 / 0.52 | 1.58 / 7.05 | **12.2x** | 26.0x (*off* 16.0 CPU s, noted as load) |
| classification | 1000 | 16 | 3.48 / 14.44 | 3.47 / 14.96 | 3.47 / 14.14 | 0.15 / 0.50 | 3.45 / 13.67 | **29.1x** | 24.5x |
| classification | 1000 | 128 | 4.14 / 19.55 | 4.66 / 18.75 | 4.74 / 20.60 | 0.56 / 1.93 | 4.82 / 21.23 | **10.1x** | 10.9x |
| regression | 1000 | 16 | 3.84 / 18.29 | 3.56 / 16.53 | 4.39 / 16.54 | 0.15 / 0.57 | 4.83 / 18.37 | **31.9x** | 25.1x |

- The warm call is unchanged from Phase 1 in absolute CPU time: 0.52 / 0.50 / 1.93 / 0.57 s here, against
  0.62 / 0.60 / 1.65 / 0.58 s then. It now comes on the third call instead of the second.
- The first and second sightings each cost what *off* costs (0.90-1.17x CPU).
- A shuffled table is a miss, by design (part 2 below).

**2. Order-independent key (dropped).** The idea: canonicalise the support rows (sort the row indices by
(row bytes, label), ties by index) for hashing and the compare, and permute the context rows' outputs back
to the caller's order. It was built and tested: the fixture suites, a duplicate- and tie-heavy table, and
categorical columns, whose first-appearance coding means some reorderings change the encoded rows and miss.
It does not ship, because TabICL is permutation-equivariant in exact arithmetic but not in float32.

On the real weights (pinned `4dcd344e`, CPU, ORT), each dataset was run three ways:
- *off_A* and *off_B*: the combined graph (the kill switch) on the rows in order A and in a shuffled order B;
- *hit_B*: the cache warmed in order A and then hit in order B, with the context rows permuted back.

Every row is compared, context rows included. Classification reports max |Δp| and max |Δ log p| over all
classes; regression reports max |Δyhat| / std(y).

| dataset | rows (S + Q) | hit_B vs off_A | off_B vs off_A (the model's own order sensitivity) | hit_B vs off_B |
|---|---|---|---|---|
| iris | 105 + 45 | 1.0e-06 / 1.2e-05 | 7.9e-06 / 8.1e-05 | 7.1e-06 / 8.3e-05 |
| wine | 124 + 54 | 1.3e-06 / 1.1e-05 | 9.9e-06 / 5.8e-05 | 1.1e-05 / 6.1e-05 |
| synthetic (10 features, 3 classes) | 500 + 100 | 1.6e-06 / 2.1e-05 | 2.0e-05 / 1.6e-04 | 1.9e-05 / 1.6e-04 |
| random labels | 400 + 80 | 8.3e-07 / 6.0e-06 | 4.1e-06 / 3.6e-05 | 4.1e-06 / 3.2e-05 |
| duplicates and ties (150 rows x 2) | 300 + 60 | 7.5e-07 / 2.1e-05 | 3.2e-06 / 1.4e-04 | 3.2e-06 / 1.4e-04 |
| diabetes (regression) | 309 + 133 | 1.3e-06 | 6.4e-06 | 6.4e-06 |
| california, 1000 rows (regression) | 700 + 300 | 9.2e-06 | 5.2e-05 | 5.3e-05 |
| synthetic (regression) | 500 + 100 | 9.8e-07 | 2.0e-06 | 3.0e-06 |
| duplicates and ties (regression) | 300 + 60 | 1.1e-06 | 2.1e-06 | 2.1e-06 |

There are no label differences anywhere. The permutation is right: a hit in order B returns order A's answers
to within the pair's own Phase 1 bound. But the combined graph's answers move by up to 1.6e-4 in log-probability
and 5.2e-05 x std(y) when the support rows are shuffled; the float reductions over rows run in a different
order. That is 8x Phase 1's |Δlogit| ≲ 2e-5, and 17x its regression bound of 3e-6 x std(y). A cross-order hit
would therefore answer for the order the context was encoded in, not the caller's, and would not match the kill
switch on the caller's input within the tolerance the cache promises. The key stays order-sensitive.
`SplitOrtBackend` says why, and `tabfm_context_cache_kv.test` and the C++ admission test pin the miss.
The harness was `exact.py`, run outside the repo against the extension's own shell; it is not committed.

If row-order reuse is wanted later, two exact routes remain:
- sort the support rows canonically *before* the prepare graph runs on every call, so that every order encodes
  the same sequence. This changes every call's answers (cache on or off) by the same 1.6e-4, so it would need
  its own exactness decision;
- or define exactness as "within the model's own order sensitivity" and say so in the docs.

**Measured 2026-11-14 (#108): the miss is the common case, not a corner case.** With `threads = 8`, a context
filtered from a table of several row groups without `ORDER BY` never hit the tabicl-v2 cache: 0 of 5 identical
calls, because the parallel scan hands the rows over in a different order each time. With `ORDER BY` the same
calls hit from the third (1.8 s -> 0.09 s). The docs and skills now tell users to order the context. The first
route above (canonical sort before the prepare graph, on every call) is planned for Phase 3:

- the sort runs before label encoding (first-appearance class codes) and before the cache key is built, cache on
  or off, so the kill switch and a hit see the same sequence and Phase 1's bound still holds between them;
- the cost is a one-time shift of every answer by up to 1.6e-4 in log-probability / 5.2e-05 x std(y) against the
  caller's order (the table above), which is inside the model's own order sensitivity. It needs the user's
  exactness decision and a CHANGELOG line;
- context rows' outputs are permuted back to the caller's order; the C++ admission test and
  `tabfm_context_cache_kv.test` change from "a shuffle misses" to "a shuffle hits";
- per model: only models whose pair is exact under the sort (tabicl-v2 today; each Phase 4 pair re-measured).

## Summary

- **The cost is real.** On `tabicl-v2`, re-encoding the labelled context is most of a `tabfm_classify`
  call: 71-100% in the reporter's measurements on #37, and 83-98% of the CPU time at a 375- or 1000-row
  context in the spike below.
- **A split already exists, but leaves most of the saving on the table.** `export_tabicl --split-context`
  (#38) and `SET anofox_tabfm_context_cache = true` (#40) split the model in two. The query half still
  re-runs the 12-layer ICL transformer over all S support rows on every call. No built-in model ships
  the pair, so in practice nobody can use it yet.
- **The spike measures a better contract** (the "kv" contract):
  - prepare also emits each ICL layer's support keys/values, plus the context rows' own logits;
  - query runs the query rows only, and takes no `y`;
  - TabICL's own `cached_kv` path in `MultiheadAttentionBlock` does the work, with no patches.
- **The kv contract is exact on the real `tabicl-classifier-v2` weights:**
  - zero label differences, max |Δlogit| 1.2e-05 over 7 tables;
  - the context-row fitted values match as well, where today's pair moves them by up to 10 logits;
  - a warm call is **5.7-51x cheaper in CPU time** than the combined graph, against 4.5-8x for today's pair;
  - a cold call costs the same as the combined graph (0.91-1.04x), where today's pair costs 1.4-1.8x.
- **Recommendation: keep the cache transparent. Make it exact, bound it by bytes, and turn it on by
  default** for any model whose pair is exact. Do not add a context-handle API. Details in
  [Recommendation](#recommendation).
- **Every other built-in model splits exactly** at a model-specific cut. Three of them rely on an engine
  invariant to do so. None needs to change what it computes. See [Per model](#per-model).

## What exists today

| piece | where | what it does |
|---|---|---|
| split export | `tools/export_tabicl/src/export_tabicl/split.py`, `--split-context` (#38) | `prepare(x_S, y) -> hidden_0..2, support_reps`; `query(x_Q, y, state) -> logits` |
| engine | `SplitOrtBackend` in `src/tabfm_engine.cpp` (#40) | Finds `graph_{prepare,query}_<stem>_<task>.onnx` next to the combined graph. Caches **one** context, compared verbatim (`memcmp` of x and y), never hashed. On a miss: prepare, then query over S for the fitted values, then query over Q. On a hit: query over Q. CPU only (ORT); MIGraphX, MLX and CUDA plugin devices refuse with the setting on |
| setting | `anofox_tabfm_context_cache`, default `false` | Opt-in, because the old query half has no label path, so a context row's fitted value moves |
| shipped graphs | none | Only the CI fixture (`test/fixtures/tabicl`) carries a pair. `resources/` has none for `tabicl-v2` |

Three gaps in what exists:

1. **The query graph is not O(Q).** `QueryWrapper` concatenates `support_reps` with the query rows and
   runs `icl_predictor` over S+Q rows on every call (`split.py`). The ICL is 12 layers at width 512, so
   at S=1000 it dominates the warm call. `tools/export_tabicl/README.md` claimed the support rows never
   pass through the ICL stage again; that was wrong, and this PR corrects it.
2. **Fitted values change, and a cold call costs extra.** The engine gets context-row values from a
   query pass over the S rows. That pass costs as much as prepare itself, and it scores each row
   without its own label. On random labels at S=1000 this flips 999 of 1000 fitted labels (spike table
   below). That is why the setting is opt-in.
3. **The regression pair does not match the shipped regression graph.** The shipped graph z-scores `y`
   in-graph and returns the mean of the 999 quantiles, inverse-scaled (`ExportWrapper`). The split
   wrappers feed raw `y` and return raw quantiles. The pair's parity check compares against `model()`,
   not against the wrapper, so it passes anyway. No regression pair ships (the fixture's is
   classification only), so nothing is wrong in production, but the export flag is wrong for
   `--task regression`.

## The spike

`uv run spike_context_cache --graphs DIR --out DIR` lives in
`tools/export_tabicl/src/export_tabicl/context_spike.py`. It is a new module, and the shipped graphs
and `--split-context` are unchanged.

**What it compares.** Three contracts, each against the **shipped** combined graph
(`resources/graph_tabicl_classification.onnx`):

| contract | prepare outputs | query inputs | the context rows' fitted values |
|---|---|---|---|
| `pair` (today) | `hidden_0..2`, `support_reps` | `x`, `y`, state | a query pass over S, without labels |
| `fitted` | as `pair`, plus `context_logits` | as `pair` | from prepare, with labels, as in the combined graph |
| **`kv`** | `hidden_0..2`, `icl_k_0..11`, `icl_v_0..11`, `context_logits` | `x`, state (**no `y`**) | from prepare |

**How it runs.**
- All graphs are weight-free.
- The weights are **injected** from the safetensors file through each graph's tensor map
  (`add_external_initializers`), as the extension does.
- Runs use ONNX Runtime 1.27 on the CPU with 4 intra-op threads and spinning off.
- Weights: `~/.cache/anofox-tabfm/jingang__TabICL@main/classification/model.safetensors`
  (`tabicl-classifier-v2-20260212`).

### Parity

Each cell is max |Δlogit| over the real classes, then the number of argmax (label) differences.
"Today" is the shipped pair; the reference is the combined graph.

| table | S | Q | H | C | acc | test rows, today | test rows, kv | kv re-batched | context rows, today | context rows, fitted | context rows, kv | control |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CI fixture (random init) | 12 | 8 | 5 | 3 | - | 0 / 0 | 0 / 0 | 0 | 0.0028 / 0 of 12 | 0 / 0 | 0 / 0 | 2.2e-08 / 0 |
| breast_cancer | 64 | 16 | 30 | 2 | 1.000 | 0 / 0 | 5.2e-06 / 0 | 0 | 4.6 / 0 of 64 | 0 / 0 | 4.8e-06 / 0 | 6.4 / 5 |
| breast_cancer | 375 | 128 | 30 | 2 | 0.977 | 0 / 0 | 6.7e-06 / 0 | 0 | 4.9 / 3 of 375 | 0 / 0 | 6.7e-06 / 0 | 9.3 / 45 |
| digits | 64 | 16 | 64 | 10 | 0.938 | 0 / 0 | 5.1e-06 / 0 | 0 | 8.7 / 8 of 64 | 0 / 0 | 9.1e-06 / 0 | 7.7 / 12 |
| digits | 375 | 128 | 64 | 10 | 0.969 | 0 / 0 | 1.1e-05 / 0 | 0 | 10 / 8 of 375 | 0 / 0 | 1.2e-05 / 0 | 12 / 119 |
| synthetic, random labels | 64 | 16 | 100 | 4 | - | 0 / 0 | 5.7e-06 / 0 | 0 | 6.3 / 0 of 64 | 0 / 0 | 4.8e-06 / 0 | 2.3 / 12 |
| synthetic, random labels | 1000 | 128 | 100 | 4 | - | 0 / 0 | 3.3e-06 / 0 | 0 | 2.1 / 999 of 1000 | 0 / 0 | 4.8e-06 / 0 | 0.63 / 97 |

How to read the table:

- **The control is what makes the identity results mean something.** It prepares a state from
  permuted labels and scores the same query rows against it. On real weights this moves the answers by
  0.6-12 logits. On the random-init fixture it moves them by 2e-08, which is why the fixture proves only
  that the path ran, never parity. The reporter found the same thing on #37.
- **"Today" test rows come out exactly equal (0.0).** Both the combined graph and the pair slice the
  ICL keys to the support rows (`q[..., :train_size, :]`) rather than masking them, so the arithmetic
  is identical.
- **kv differs by about 1e-05.** It takes the keys from a `need_kv` projection of the support rows, and
  the reduction order differs. That is fp32 noise: no labels change.
- **"kv re-batched" splits the query rows in two calls** against one state. The answers are
  bit-identical, so a query row does not depend on which other query rows share its call.

### Timings (graph level)

**The measurement.** S support rows by Q query rows, at H = 100 features and 4 classes. Each value is
the median of 9 runs; the variants are interleaved round by round. The box is shared (load average
30-60 on 32 cores during the run). **CPU seconds** (process CPU, all ORT threads, no spinning) are the
stable measure. Wall seconds follow in a second table for completeness.

| S | Q | combined | pair cold (engine today) | pair warm | kv cold | kv warm | warm: today | warm: kv | cold: today | cold: kv | kv state |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | 16 | 1.87 | 2.99 | 0.44 | 1.94 | 0.32 | 4.3x | **5.8x** | 1.6x | 1.03x | 24 MB |
| 64 | 128 | 2.62 | 3.31 | 1.31 | 2.54 | 1.18 | 2.0x | **2.2x** | 1.3x | 0.97x | 24 MB |
| 375 | 16 | 5.10 | 9.03 | 0.65 | 5.09 | 0.25 | 7.8x | **20x** | 1.8x | 1.00x | 39 MB |
| 375 | 128 | 8.08 | 11.39 | 1.80 | 7.37 | 1.41 | 4.5x | **5.7x** | 1.4x | 0.91x | 39 MB |
| 1000 | 16 | 13.85 | 25.24 | 1.73 | 13.58 | 0.27 | 8.0x | **51x** | 1.8x | 0.98x | 70 MB |
| 1000 | 128 | 16.45 | 28.86 | 2.88 | 16.31 | 1.36 | 5.7x | **12x** | 1.8x | 0.99x | 70 MB |

How to read the columns:

- *cold* is the first call against a new context.
  - Today's engine runs prepare, then a query pass over S, then a query pass over Q.
  - kv runs prepare (which also emits `context_logits`), then a query pass over Q.
- *warm* is every later call against the same context: only the query graph runs.
- The *warm* and *cold* ratios compare against the combined graph. For *cold*, above 1x means the
  first call is slower than the combined graph.
- *kv state* is the resident cost of one cached context. Today's pair holds 21-23 MB: it is dominated
  by the column-ISAB `hidden_*`, which scale with H, not S. kv adds 2 × 12 layers × S × 512 floats of
  ICL keys/values.

Wall seconds, same runs (noisier):

| S | Q | combined | pair cold | pair warm | kv cold | kv warm |
|---|---|---|---|---|---|---|
| 64 | 16 | 0.78 | 1.10 | 0.21 | 0.62 | 0.12 |
| 64 | 128 | 0.81 | 1.04 | 0.41 | 0.77 | 0.36 |
| 375 | 16 | 1.49 | 2.63 | 0.21 | 1.47 | 0.08 |
| 375 | 128 | 5.00 | 7.82 | 0.66 | 6.35 | 1.17 |
| 1000 | 16 | 4.65 | 7.26 | 0.51 | 3.89 | 0.10 |
| 1000 | 128 | 4.93 | 8.31 | 0.84 | 4.89 | 0.43 |

**Fixed versus marginal cost** (CPU seconds, kv, read off the table above):

- A call against a cached context costs about **0.1 s fixed + 10 ms per query row** at S=375-1000:
  the fixed term barely moves with S.
- The combined graph pays a fixed cost that grows with S on **every** call: about 1.8 s at S=64,
  4.7 s at S=375 and 13.5 s at S=1000. Its per-row cost also grows with S, from 7 ms to 23-27 ms.
- Today's pair removes most of that fixed cost but keeps an S-proportional ICL term: its warm call at
  Q=16 is 0.44 s at S=64 and 1.7 s at S=1000.

### Through the extension

The same graphs were run through `tabfm_classify`. The kv pair needs no engine change to run: the
released engine already serves it, and gives the same test-row results. This branch's build adds
`context_logits`, and the table below is from that build.

**Setup.**
- A model registered with `tabfm_register_model`. Its `base_dir` holds the shipped combined graph and
  map, plus a pair: either today's pair, or the kv pair renamed to `graph_{prepare,query}_tabicl_*`.
  The engine finds both by name, and the kv query graph takes no `y`, which the engine already allows.
- `SET threads = 4; SET anofox_tabfm_threads = 4`, H = 100, 4 classes, single-relation form, so each
  call returns S + Q rows. Medians of 5 runs.
- *off* is the combined graph.
- *cold* changes one feature of one support row before each call, which forces a re-encode.
- *warm* repeats the call unchanged.

| S | Q | contract | off (combined) | cold | warm | warm vs off, CPU | cold vs off, CPU | context-row labels changed |
|---|---|---|---|---|---|---|---|---|
| 64 | 16 | today's pair | 0.40 s / 1.6 | 0.63 s / 2.7 | 0.11 s / 0.45 | **3.6x** | 1.64x | 0 of 64 |
| 64 | 16 | kv + context_logits | 1.87 s / 6.0 | 2.10 s / 6.2 | 0.47 s / 1.07 | **5.6x** | 1.03x | 0 of 64 |
| 64 | 128 | kv + context_logits | 3.06 s / 9.1 | 3.42 s / 9.5 | 1.85 s / 4.53 | **2.0x** | 1.04x | 0 of 64 |
| 375 | 16 | today's pair | 1.45 s / 7.1 | 2.43 s / 12.1 | 0.21 s / 0.81 | **8.8x** | 1.69x | 75 of 375 |
| 375 | 16 | kv + context_logits | 5.92 s / 17.2 | 8.03 s / 19.8 | 0.65 s / 1.48 | **11.6x** | 1.15x | 0 of 375 |
| 375 | 128 | kv + context_logits | 4.04 s / 15.3 | 1.86 s / 9.2 | 0.36 s / 1.53 | **10.0x** | 0.60x | 0 of 375 |
| 1000 | 16 | today's pair | 3.96 s / 18.9 | 7.52 s / 36.3 | 0.52 s / 2.43 | **7.8x** | 1.92x | 183 of 1000 |
| 1000 | 16 | kv + context_logits | 3.78 s / 18.1 | 4.03 s / 15.6 | 0.17 s / 0.69 | **26.4x** | 0.86x | 0 of 1000 |
| 1000 | 128 | kv + context_logits | 4.34 s / 21.1 | 4.07 s / 19.5 | 0.41 s / 1.81 | **11.7x** | 0.92x | 0 of 1000 |

Each cell is wall seconds / CPU seconds (user + sys) of the whole `tabfm_classify` statement. The box was under heavy
shared load, and the extension's ORT threads spin, so these are noisier than the graph-level table: read the ratios, not
the absolute times. All kv rows ran first, then today's pair, on the same binary. Single values swing
by up to 4x between runs: `off` at S=64, Q=16 was 0.40 s in one run and 1.87 s in the other. The cold
ratio of 0.60x at S=375, Q=128 is such a swing, not a real saving. The graph-level table is the clean
measurement; this one shows that the extension path delivers the same order of saving, and the same
exactness.

**Checks through the extension.** Test rows: 0 label differences against the combined graph for both
pairs (|Δscore| 0 for today's pair, at most 3.7e-06 for kv). Context rows: with this branch's engine the
kv pair's `context_logits` makes them match too (|Δscore| at most 3.1e-06, 0 labels changed), while today's
pair changes 75 of 375 and 183 of 1000 fitted labels on this synthetic table. A custom registration of the
shipped graph also matches the built-in `tabicl-v2` exactly, so the setup measures the real model.

**What the extension adds on top of the graph.** A warm call through `tabfm_classify` costs more than the
query graph alone: at S=1000, Q=16 about 0.2-0.6 s wall against 0.1 s. The rest is O(S) work that does not
go away with the cache: reading and preprocessing the support rows, comparing them with the cached key,
and emitting S fitted rows with their `proba` maps in the single-relation form. Once the model cost is
cached, that is the next thing to measure (Phase 2).

## Recommendation

**Transparent caching, made exact, bounded by bytes, and on by default for models whose pair is exact.
No new SQL function.**

The options considered:

| option | surface | for | against |
|---|---|---|---|
| A. transparent cache (today's design, extended) | none: `tabfm_classify` as it is, plus settings | Every existing query benefits, including the reporter's harness, chunked scoring, cross-validation folds and the per-segment `UNION ALL` pattern. The key is the exact preprocessed tensors, so a hit cannot be wrong. Nothing for the user to keep alive or invalidate | Every call still reads and preprocesses the support rows (milliseconds against seconds). Memory is spent without being asked for, unless it is bounded |
| B. prepared-context handle: `CALL tabfm_fit('ctx', 'history', 'churned', model := ...)`, then `tabfm_classify(test := 'prospects', context := 'ctx')` | 2 new functions, 1 new argument, plus `tabfm_contexts()` / `tabfm_drop_context()` | Explicit lifetime and memory. Skips re-reading the support table | The user has to manage a handle. A snapshot of a table that has since changed returns stale answers, silently, which is the failure the verbatim key exists to rule out. It does not compose with `tabfm_cross_validate` or the `_by` macros without a parallel API. The engine still needs everything in A |
| C. transparent cache keyed by a hash of rows + model + preprocessing | as A | Cheaper lookup with many entries | A collision answers from someone else's training data (archive/KV_CACHE_DESIGN.md). Acceptable only as an index in front of a verbatim compare, which makes it A |

**Why A.**
- B's one real advantage, skipping the read and preprocessing of the support rows, is worth
  milliseconds. Its cost is a second, stateful API with a stale-snapshot failure mode.
- A is exact by construction, because the key is the very input the graph would have seen.
- With the kv contract, A has no downside on the first call: cold costs the same as the combined graph.

**Concretely:**

1. **Exact pairs only.** A pair is *exact* when its prepare graph emits `context_logits`, so every
   output column equals the combined graph's. For exact pairs, `anofox_tabfm_context_cache` becomes
   default `true` and remains as a kill switch. A pair without `context_logits` keeps today's opt-in
   behaviour.
2. **Bound by bytes, not by entries.** `anofox_tabfm_context_cache_memory` sets the bound, with a
   default such as `'1GB'`. Entries are kept in LRU order inside each backend, where they share the
   backend's lifetime and per-device lock.
   - Each entry costs its state plus the verbatim key.
   - A context larger than the whole budget is not cached; the call is still exact.
   - `tabfm_unload()` and session eviction drop the entries with the session, as they do today.
   - `tabfm_models()` gains a `context_bytes` column.
   - `anofox_tabfm_max_memory` already refuses a call above the process ceiling. Cached contexts count
     toward resident memory, so the refusal message should name `anofox_tabfm_context_cache_memory` as
     a remedy.
3. **Lookup.** Use a 64-bit hash of `(H, S, x, y)` as an index, then `memcmp` before accepting a hit,
   so the cache stays verbatim.
   - Lookup is scoped per backend, so per model, task, revision, device and precision, as the session
     already is.
   - The preprocessing is fitted on the support rows only (`tabfm_preprocess.cpp`: the imputation
     means, the train-constant filter and the scaler loop over `n_train`). So the same support set
     gives the same tensors whatever query rows come with it. That property is what makes a transparent
     key hit across query batches, and it needs a regression test (Tests, item 5).
4. **Query chunking inside one call.** Add `opts := MAP{'query_batch': 'N'}`: one call scores its test
   rows N at a time against the context it encoded once.
   - This is the reporter's second point on #37. `--test-chunk` is the only way to bound peak memory,
     and today it costs one full support re-encode per chunk.
   - With a cached context, chunking becomes nearly free, and it no longer needs one SQL call per chunk.
5. **Row order.** DuckDB may hand the support rows over in a different order between calls. A
   different order is a different key, so that call misses: safe, but slower.
   - Sorting the support rows into a canonical order before encoding would make those calls hit. TabICL
     is order-invariant in exact arithmetic (attention over the rows, no positional term) but not in
     float32 (up to 1.6e-4 log-prob, Phase 1b part 2), so the sort must run on every call, cache on or off.
   - Class codes are assigned in order of first appearance, so the sort has to come before the label
     encoding.
   - Phase 3, measured first.

## Graph contract

Two graphs, found by name next to the combined graph. Discovery is unchanged:
`graph_prepare_<stem>_<task>.onnx` and `graph_query_<stem>_<task>.onnx`, each with its
`tensor_map_*.json`.

```
prepare(x [1,S,H] f32, y [1,S] f32)
    -> state tensors, f32, named        # any names except x, y, logits, context_logits
    -> context_logits [1,S,C] f32       # required for admission; numerical parity is gated separately
query(x [1,Q,H] f32, <state tensors by name> [, y [1,S] f32])
    -> logits [1,Q,C] f32
```

- **Kumo auxiliary contract (Stage 2).** For a combined graph with exactly
  `(x, y, cat_mask, d, train_size)`, prepare must take exactly `(x, y, cat_mask, d)`.
  `train_size = S` is derived from the support shape, already in the key. `cat_mask`
  (normalized boolean bytes) and `d` participate in both the hash and full equality
  comparison; their storage is counted in `context_bytes`. Prepare passes them to
  query as float state. Changing either forces an encode, verified against the
  combined graph with real weights. Unknown extra combined inputs remain refused.
  Ordinary x/y pairs retain their existing key and memory accounting.
- **Tensors travel by name.** The engine asks the query graph which state it reads (its non-`x`/`y`
  inputs) and requests exactly those from prepare. Extra outputs are ignored, such as the `val_*` left
  by the ScatterND pinning. The kv query graph takes no `y`. The engine already handles that.
- **State shapes may depend on S and H only, never on Q.** The batch axis is 1.
- **The query graph must be row-independent:** `query(x_a ++ x_b) == query(x_a) ++ query(x_b)`. The
  spike's "re-batched" column checks this.
- **Regression pairs** carry the target scaler: prepare emits `y_mean` and `y_std` as state, and query
  returns the in-graph point estimate (the mean of the quantiles, inverse-scaled), so its output matches
  the combined graph's `[1,Q,1]`.
- **Precision.** The state is cached as f32 in host memory. A GPU backend may keep a device copy; see
  [GPU plugins](#gpu-plugins).

The kv pair for TabICL is about 30 lines of wrapper (`PrepareKVWrapper` and `QueryKVWrapper` in
`context_spike.py`) on top of upstream modules, with no new monkeypatch. TabICL's own `cached_kv` path
handles SSMax with the right key count: `src_len` comes from the cached K.

## Per model

**Release scope (owner decision, 2026-12-08):** Phase 4 is limited to Orion BiX/MSP,
Kumo small/medium/large, TabDPT and TabDPT v1.3. All other rows below are an
architectural survey, **not shipped pairs or measured exactness claims**. A pair
ships only after its frozen combined-output, batching, SQL and performance gates.


**The engine invariant.** The engine drops every column that is constant on the **train** rows, for
every profile (`tabfm_preprocess.cpp`, UniqueFeatureFilter). So any in-graph "is this column constant?"
test over all rows gives the same answer on support rows alone. The models below that rely on this are
marked †.

Measured C errors below are absolute raw-logit differences; R errors are relative regression differences.

**What "state" scales with.** S is support rows, L is layers, d is width, G is feature groups or
columns. O(S·L·d) is a single-axis ICL. O(S·G·L·d) is per-column 2D attention, which is the largest.

| model | where the cut goes | state crossing the boundary | exact? | notes |
|---|---|---|---|---|
| **tabicl-v2** | column-ISAB `hidden` per block; then per-ICL-layer K/V (kv contract) | O(H) ISAB state + O(12·S·512·2) | **yes, measured here** | Ship kv. Regression needs the scaler in the pair. Upstream has `kv_cache.py` |
| causilo | upstream `ModelRunner.build_cache` / `predict_cached` | column-latent K/V (O(1) in S) + prediction K/V O(L·S·d) + normalisation stats | candidate | In-graph stats are train-prefix only. Upstream already has the API: second candidate |
| limix-2m | per smf layer, the support K/V of the sample-attention module, per feature group | O(L·S·G·d) | candidate † | ValidFeatureEncoder tests constancy over all rows. No upstream cache API |
| nori-30m | as LimiX (fork): per layer, support K/V per group | O(28·S·G·d) | candidate | Upstream supports a frozen valid-feature count |
| orion-bix | as TabICL v1: ISAB `hidden` + ICL K/V | as tabicl | measured | C max 9.54e-7; support skip masks cross the boundary |
| orion-msp | as orion-bix (the block-sparse mask is within a row; Perceiver memory is off) | as tabicl | measured | C max 2.87e-6; symbolic PMA width; sort shift 5.716e-4 log-probability |
| tabpfn-v2 / v2.5 / v2.5-real / v2.6 | per layer, first-head K/V of train (+64 thinking) rows | O(L·(S+64)·G·d_head) + feature statistics | candidate † | Constant-feature and feature-group masks are fitted over all rows. Upstream: `TabPFNV2Cache` / `TabPFNV2p5Cache` |
| tabpfn-v3 | ICL K/V + per-column inducing hidden + scaler + train embeddings for the retrieval decoder | O(24·S·512) + O(H·128·E) | candidate | Upstream: `TabPFNV3Cache` |
| tabpfn-v3.5 / v3.5-fast | as v3, plus the ECDF ruler `(3, H, min(8192,S))` | O(L·S·1024) | candidate | Upstream: `TabPFNV3p5Cache`. Classification fitted values need prepare to emit the train embeddings' logits |
| tabdpt | per-layer context/thinking K/V and support-only clipping/scaling | O(32·(S+64)·512·2) + statistics | measured | C max 4.77e-6, R relative 0; temperature from cached K length |
| tabdpt-v1-3 | same cut, task-specific target encoders in prepare | as tabdpt | measured | C max 7.63e-6, R relative 0 |
| mitra / mitra-v2 | per layer, support K/V per column + in-graph quantile/moment tables | O(L·S·(F+1)·d) + O(999·F) | candidate | v2 regression bucketizes `y` in-graph: that goes in prepare |
| tabfm-v1 / v1.1 | two column ISABs (`hidden`) + per-ICL-layer K/V | O(L·S·2048) (v1), O(L·S·1024) (v1.1) | candidate | The largest single-axis state: budget for it |
| kumo-tabular-small | upstream Cache record/replay: column K/V, ICL K/V, impute mean | O(C·S·D) per column block + O(L·S·kv·hd) | measured | C max 7.63e-6, R relative 0; cat_mask/d keyed, train_size derived |
| kumo-tabular-medium | same cut, grouped-query ICL K/V | as small | measured | C max 1.15e-5, R relative 7.85e-8 |
| kumo-tabular-large | same cut, grouped-query ICL K/V | as small | measured | C max 5.37e-6, R relative 1.80e-7 |
| exaone-tabular | per CAST layer: feature summary + single-head K/V of [summary + support] per column | O(L·G·(S+32)·hw) | candidate † | `retained = (src[1:] != src[0]).any(0)` runs over all rows |


**Architectural hypothesis, requiring per-model validation.** No surveyed exported graph has test-to-test attention, and none
has a statistic over train and test rows that is not neutralised by the train-constant filter. The cut
is model-specific every time, and upstream already ships one for causilo, kumo, every TabPFN line and
TabICL's ICL. The original proposed order is superseded by the release scope above. The † candidates
would need prepare to compute the all-row tests on support only, or assert the invariant.

The table began as source inspection. The Stage 2 sections above record the measured release
models; all other rows remain unvalidated candidates. No other model is added in this release.

## GPU plugins

> **Status (2026-11-23).** This section was written for the ONNX Runtime CUDA plugin and the MIGraphX ROCm plugin,
> both since removed. CUDA and ROCm are now served by the ggml GPU plugin, which reads the same `ext` graphs as the
> CPU and has no per-shape compile; MLX interprets the graph. The cache is still CPU-only: a GPU device serves the
> combined graph.

What carries over: the prepare/query pair uses the same ops as the combined graph, so every GPU plugin can run it once
the engine passes named state (the cached context) through the plugin ABI. That ABI change is the work. A first phase
can copy the cached state host to device per call (about 70 MB at S=1000, a few ms over PCIe against a forward pass of
0.1 s or more); a second keeps it device-resident under the per-device lock that already guards the backend.

## Tests

1. **Parity per model and pair**, in the export tool. Against the **shipped combined graph**, on **real
   weights**:
   - test-row labels identical, |Δlogit| ≤ 1e-4;
   - context-row `context_logits` the same;
   - a permuted-label control must move the answers, or the check is void.

   `context_spike.py` is the template. The CI fixture can prove only that the path ran: it is
   near-constant.
2. **Re-batching**: `query(a ++ b) == query(a) ++ query(b)` bit-for-bit.
3. **Engine (sqllogictest)**:
   - every row equals the combined graph's when the pair is exact (`test/sql/tabfm_context_cache_kv.test`,
     added here);
   - a hit gives the identical answer;
   - a changed row, width or label forces a miss;
   - unload drops the entries;
   - the setting off restores the combined graph exactly (`test/sql/tabfm_context_cache.test` already
     covers this for the old pair).
4. **Memory bound**: entries beyond `anofox_tabfm_context_cache_memory` are evicted oldest first; a
   context larger than the bound is not cached and the call is still correct; `tabfm_models()` reports
   the bytes.
5. **Key stability**: one support set with two different query sets hits the cache, so the
   preprocessing is query-independent (explicit train/test form and single-relation form).
6. **Concurrency**: two connections, one on device `auto` and one on `cpu`, against one backend
   (the #42 lock-keying hazard noted in `SplitOrtBackend`).
7. **Real-weights test** (`test/sql/real_*`, skipped without the weights): `tabicl-v2` with the cache
   on and off, every row equal within 1e-5.

## Phases

| phase | scope | done when |
|---|---|---|
| 0 (#89) | This document. The spike module. The engine reads `context_logits` from prepare when present (prototype, behind the existing off-by-default setting), with a kv-contract CI fixture and its test | spike numbers in this doc; test green |
| 1 (shipped, Phase 1 PR) | `export_tabicl --split-context` emits the **kv** pair (classification), and the regression pair with the target scaler. Bundle both for `tabicl-v2` in `resources/`. Real-weights parity in CI's real-model job | `tabicl-v2` ships an exact pair |
| 2 (shipped, Phase 1 PR) | `anofox_tabfm_context_cache_memory`, LRU over several contexts, `context_bytes` in `tabfm_models()`. Default the setting to `true` for exact pairs. GPU devices fall back to the combined graph instead of erroring | the reporter's harness runs unchanged and gets the warm-call numbers |
| 3 (green) | Canonical encoded support order on cache-on and cache-off calls; caller-order fitted values. `query_batch` reuse already shipped | Stage 1 shuffle/oracle gates and imputation/signed-zero audit tests pass |
| 4 (green) | Orion BiX/MSP, Kumo small/medium/large, TabDPT/v1.3 only | Frozen real weights, one prepare per call, interleaved timing and one-call RSS per model |
| 5 | GPU plugins (ggml CUDA/ROCm, MLX): a named-state plugin ABI, then device-resident state | per backend |

## Reproduce

```bash
cd tools/export_tabicl && uv sync
# today's pair, at the real architecture (random weights, weight-free graphs)
uv run export_tabicl --task classification --config real --out /tmp/ctx/graphs --split-context
cp ../../resources/graph_tabicl_classification.onnx ../../resources/tensor_map_tabicl_classification.json /tmp/ctx/graphs/
# fitted + kv pairs (real and fixture scale), parity, timings
uv run spike_context_cache --graphs /tmp/ctx/graphs --out /tmp/ctx/spike --threads 4 --reps 9
```

The extension half used a `tabfm_register_model` registration whose `base_dir` holds the shipped
combined graph plus a pair, and timed `tabfm_classify` with `.timer on`.
