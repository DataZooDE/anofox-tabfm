# CPU row attention: issue #107

Stage 1 freezes the original implementation. Its results and per-model analysis
are in [docs/ATTENTION_MEMORY_STAGE1.md](../../docs/ATTENTION_MEMORY_STAGE1.md).

Run all commands from the repository root. Every inference uses
`DATAZOO_DISABLE_TELEMETRY=1`. The standalone build compiles the vendored CPU
adapter with the same Release, non-native ggml configuration as the extension;
its executor uses four threads and `batch_invariant=true`, as TabFMSession does.
It needs no DuckDB rebuild, ONNX Runtime, Python packages, or network access
(the Python scripts require Python 3.11 or newer).
The C++ memory test is also registered in DuckDB's normal `[tabfm]` suite.

```bash
cmake -S tools/attention_memory -B build/attention-memory -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/attention-memory -j 4
DATAZOO_DISABLE_TELEMETRY=1 build/attention-memory/attention_tests '[attention_memory]'
```

The C++ test slices the first row attention from the **shipped Mitra graph**,
retaining its mask-producing nodes. Only projected Q/K/V become synthetic
inputs (head width 8 instead of 128). It checks the output and measures the
adapter's actual activation arena at 1,000 / 2,000 / 4,000 rows, with budgets
64 / 128 / 256 MiB. Caller-owned Q/K/V storage and model weights are excluded;
all graph attention intermediates and the output are included. The separate
per-thread CPU kernel work buffer is outside this arena metric and is covered
by the whole-process RSS grid. These bounds are
**red before Stage 2** and green with query tiling. A scalar-mask toy attention would already
fuse and would not reproduce the bug.

The inventory compiles all full bundled graphs without executing them, using
synthetic initializer storage. It never loads or downloads TabPFN (or any other
checkpoint). The JSON reports logical unfused score sizes and **live CPU op
counts**, so a theoretical quadratic ONNX shape is not confused with an
allocated quadratic score tensor after fusion. Split TabICL prepare/query graphs
are excluded; the full TabICL graph is included.

```bash
DATAZOO_DISABLE_TELEMETRY=1 python3 tools/attention_memory/inventory.py --out /tmp/attention-inventory.json
```

Real-weight predictions use only pinned Mitra / Mitra-v2 `model.safetensors` files
already under `~/.cache/anofox-tabfm` (override with `--cache`). Missing weights
fail; nothing downloads or converts. The `ext` graphs have the same nodes as
the production stubs and carry safetensors offsets. Their offsets and tensor
shapes were verified against the cached headers before capture. The fixture
stores both graph and whole-weight SHA-256 hashes, source revisions, seeds and
the probe binary hash. No weight bytes are committed.

```bash
# BEFORE implementing Stage 2; already performed, do not overwrite the fixture:
DATAZOO_DISABLE_TELEMETRY=1 python3 tools/attention_memory/parity.py capture
# After rebuilding the probe for a candidate implementation:
DATAZOO_DISABLE_TELEMETRY=1 python3 tools/attention_memory/parity.py check
python3 tools/attention_memory/parity.py self-test
```

The fixture has classification and regression at total T=300 and T=1,500,
15 features, and 64 query rows (236 / 1,436 context rows). The deterministic
input generator is in `probe.cpp`. The gate covers **all raw model outputs**,
including query rows: classification requires zero argmax flips across the ten
logits and maximum absolute logit drift <= 1e-4; regression requires maximum
per-element `abs(new-old)/max(abs(old),1e-12)` <= 1e-4. It does not substitute
probabilities, correlations, or range-scaled error for these requirements.
SQL preprocessing/postprocessing is outside this numerical gate; the SQL grid
below exercises the complete user-facing path. Self-tests deliberately inject
label flips, excessive logit drift, excessive relative drift, and invalid data.

The Linux RSS script runs a new DuckDB process at each grid point: 1,000 / 2,000 /
4,000 context rows, 15 features, 500 test rows, query_batch=250, four ggml and
DuckDB threads. Input generation is seeded and runs with one DuckDB thread so
the random stream is reproducible. RSS is `wait4().ru_maxrss` (KiB converted to
bytes); wall time includes cold model loading, graph compilation and both
query batches. Both 500 returned rows and `device=cpu` are required for success.
No download or acceleration calls occur. Run this serially with other inference
and builds stopped to avoid contaminating timing.

```bash
# --extension is optional when the extension is statically linked in DuckDB.
DATAZOO_DISABLE_TELEMETRY=1 python3 tools/attention_memory/peak_rss.py \
  --duckdb build/release/duckdb --out /tmp/mitra-before.jsonl
# Stage 2, after rebuilding the extension:
DATAZOO_DISABLE_TELEMETRY=1 python3 tools/attention_memory/peak_rss.py \
  --duckdb build/release/duckdb --out /tmp/mitra-after.jsonl \
  --baseline test/fixtures/attention_memory/mitra_rss_before.jsonl --skip-wall-check
```

The RSS comparison exits nonzero unless every call completes, the 2,000-row
RSS is <=50% of baseline, and the 4,000-row peak is below
**15,000,000,000 bytes**. Without `--skip-wall-check`, it also requires the
1,000-row wall time to be <=110% of the stored baseline. The shared-host timing
gate below replaces that historical-time comparison. Every measurement stores SQL,
binary hashes, settings, output, exit status, RSS and elapsed time. Output files
are created exclusively so reference evidence cannot be silently replaced.

## Stage 2: bounded query tiles

The adapter recognizes expanded scalar Where-mask arms. Mitra/Mitra-v2 row
attention uses 192-query FP32 tiles against all keys: QK, full-key softmax and
PV retain the old reduction order. This bounds scratch by O(T × 192), while
attention arithmetic remains quadratic. Tiles write into one computed output
buffer per layer. CPU projection bias and GELU run before their storage reshape
so ggml can reuse the MLP buffer. CPU flash attention was evaluated but
failed the strict 1e-4 classification logit gate; tolerances were not relaxed.
Existing flash paths use 256-query tiles for broadcast key masks, bounding the
repeated F16 mask too. Genuine pairwise masks retain their original path.

Mitra-v2 fixtures were captured with the preserved **before** probe, before
executing the candidate against them. They cover the same tasks, shapes and
seeds as Mitra. To check both:

```bash
DATAZOO_DISABLE_TELEMETRY=1 python3 tools/attention_memory/parity.py check
DATAZOO_DISABLE_TELEMETRY=1 python3 tools/attention_memory/parity.py check --model mitra-v2
```

On a shared host, `--skip-wall-check` defers only timing to a serial interleaved
A/B experiment; the RSS gates still apply. Preserve the baseline executable
before building the candidate, then run at least three repeats per executable:

```bash
DATAZOO_DISABLE_TELEMETRY=1 python3 tools/attention_memory/interleaved.py \
  --before build/attention-before/duckdb --after build/release/duckdb \
  --out /tmp/mitra-interleaved.jsonl
```

The order is AB, BA, AB, with fresh processes and identical seeded SQL. The
median candidate time must be at most 110% of the baseline median. Do not run
other builds or inference from this task during these measurements. Results,
limitations and validation commands are in
[ATTENTION_MEMORY_STAGE2.md](../../docs/ATTENTION_MEMORY_STAGE2.md).
