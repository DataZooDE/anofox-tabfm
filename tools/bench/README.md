# bench — reproducible model × device × shape timings

Every performance number in `docs/` was produced by hand with `.timer on` in a
shell and pasted into a table. That makes them unauditable: you cannot tell
whether two rows came from the same build, the same context size, or even the
same device — and **a device that silently fell back to the CPU looks exactly
like one that did not**, which is how this repo's first GPU equivalence result
turned out to be CPU vs CPU reporting a perfect score.

So this harness enforces one rule, the same one
`tools/gpu_test/scenarios/README.md` states: **every measurement carries the
device that actually served it**, read from `tabfm_models()` after the query.
A cell whose `served_by` is not what was asked for is flagged, never quietly
averaged in, and the process exits non-zero so a mismatch cannot pass in CI.

## Use

```bash
# CPU baseline
python3 tools/bench/bench.py --duckdb ./build/release/duckdb \
    --models mitra,tabdpt --devices cpu --rows 100,1000,2500 --features 10

# a GPU, via its plugin
python3 tools/bench/bench.py --duckdb ./build/release/duckdb \
    --models mitra --devices rocm --ep-path ~/.cache/anofox-tabfm/runtime \
    --rows 100,2500 --precision bf16
```

One JSON object per line, so runs append and are queryable by the thing this
repo is:

```bash
python3 tools/bench/bench.py ... >> bench.jsonl
duckdb -c "SELECT model, served_by, rows, per_call_ms FROM 'bench.jsonl'
           WHERE ok ORDER BY model, rows"
```

## How the number is derived, and what it is not

The CLI reports no per-statement timing in csv mode, and timing one session
would fold in process startup, extension load, table build, session
construction, weight injection and any shape compile. On a 6.5 GB model that
dwarfs the inference being measured.

So each cell runs the **identical session twice** — once with N timed repeats,
once with none. Everything except the N inferences is common to both and
cancels; the difference divided by N is the warm per-inference cost. That is
what `per_call_ms` means, and `metric` says so in every record.

It is therefore:

- **warm**, excluding the first call, which pays for loading the session and
  building the graph. Reporting that as latency would be wrong by orders of
  magnitude.
- **end-to-end through SQL**, including preprocessing and decode, not a bare
  forward pass. That is the number a user experiences.
- **with its resources**: `peak_rss_gb` and `cpu_s` are the peak resident set and the CPU time of the session with the timed
  repeats (the whole process: load, table build, warm-up and repeats), read from the one child a small wrapper runs.
- **null when unmeasurable** — if the difference is not positive the inference
  is lost in startup noise at that size, and the field is `null` rather than a
  suspiciously small number.

## Before you quote a number

Run against a **release** build. A debug build is ASan-instrumented and is
roughly an order of magnitude slower; the figures are internally consistent but
meaningless as absolute performance.

And read `served_by` before `per_call_ms`. Always.

## Context cache release gate (#37)

`context_cache.py` adds the off / first sighting / second sighting / warm protocol
for `orion-bix`, `orion-msp`, `kumo-tabular-{small,medium,large}`, `tabdpt`, and
`tabdpt-v1-3`; `tabicl-v2` remains available as a control. Orion is classification
only. This harness does not download weights.

```bash
DATAZOO_DISABLE_TELEMETRY=1 taskset -c 0-3 uv run python tools/bench/context_cache.py \
  --models orion-bix,orion-msp,kumo-tabular-small,kumo-tabular-medium,kumo-tabular-large,tabdpt,tabdpt-v1-3 \
  --shapes 64:16:10,375:16:10,1000:128:10 --rounds 3 > context-cache.jsonl
```

Each shape/task uses new processes in **AB/BA/AB** order (A: cache off, B: cache
on). B makes three calls to exercise default second-sighting admission. The CLI's
per-statement timers report wall and process CPU seconds. A makes an untallied
`off_load` call, then two measured combined calls; warm is compared to these
already-loaded combined calls. First-sighting times include weight and session
construction. Every sample checks the served device, split
session, hits and misses; a silent combined-graph fallback fails the run. The
summary reports medians and requires warm wall time below off wall time.

A separate AB/BA/AB series exits each process after **one call**, comparing off
against the first uncached on call. Its peak RSS includes loading the session(s)
and inference, and cannot be contaminated by the second or warm call. Report its
delta along with the second-session explanation; do not treat it as a steady
state cache-size estimate. `--query-batch 32` exercises within-call batching.
Keep the JSONL samples and binary hash with any quoted timings. Timing acceptance
remains a measured release gate, not a threshold in shared-runner CI.

`context_cache_weights.py` verifies cached files against the pinned mirror
catalog and prints their hashes and source URLs. `--download` fetches missing
files from `datazoo/anofox-tabfm-models` only. Both scripts reject models outside
this release's scope. Neither script can download TabPFN.

```bash
uv run python tools/bench/context_cache_weights.py --models orion-bix
DATAZOO_DISABLE_TELEMETRY=1 TABFM_REAL_WEIGHTS=1 TABFM_CONTEXT_MODEL=orion-bix \
  taskset -c 0-3 build/release/test/unittest --test-dir . '[context_phase4_real]'
DATAZOO_DISABLE_TELEMETRY=1 TABFM_REAL_WEIGHTS=1 TABFM_CONTEXT_MODEL=orion-bix \
  taskset -c 0-3 build/release/test/unittest --test-dir . \
  test/sql/tabfm_context_cache_phase4_classification_real.test
```

The C++ gate compares raw logits, fitted context logits, query rebatching, a
permuted-label control, pre-change combined-output fixtures, and the actual
prepare counter. SQL adds preprocessing, inverse permutation and fitted second
passes. The `context_cache_real.yml` CI matrix selects each model explicitly;
regression uses `tabfm_context_cache_phase4_regression_real.test` for non-Orion
models. Missing weights or missing split sessions fail an explicitly selected
real-model test. Default CI also checks every bundled pair without real weights.

For Stage 2's before/after RSS gate, preserve the pre-change binary and pass
`--combined-duckdb /path/to/pre-change/duckdb` to `context_cache.py`. Only the off arm
uses it; the on/first arms use `--duckdb`. The protocol record hashes both binaries.
This preserves the same alternating cold-process order for latency and separate
single-call RSS, while keeping the original combined graph as the benchmark.

Measure the intentional canonical-order shift separately from pair error:

```sh
DATAZOO_DISABLE_TELEMETRY=1 taskset -c 0-3 uv run --offline --no-project python tools/bench/context_cache_sort.py \
  --before /tmp/combined-duckdb --after /tmp/split-duckdb \
  --models orion-bix,orion-msp,kumo-tabular-small,kumo-tabular-medium,kumo-tabular-large,tabdpt,tabdpt-v1-3
```

Both arms disable the cache. This compares every fitted and query row by its
caller ID, reports classification flips/log-probability shifts and regression
shifts in target standard deviations, and performs no weight downloads.


The Stage 2 evidence is retained under `results/`: `context_cache_stage2.jsonl`
contains samples, protocols and pilots; select summary rows with `used_for_gate`
for the final table. `context_cache_stage2_parity.json` records raw pair errors,
and `context_cache_stage2_sort.jsonl` records the separate cache-off sort shift.
RSS's legacy `peak_rss_gb` field is **GiB**, rounded to three decimals. The protocol
records binary hashes and CPU affinity; each A/B pair uses the same affinity.
