# CPU row attention: issue #107

Stage 1 measures the existing implementation. It does not change model graphs,
the adapter, weights, or numerical tolerances. Results and the per-model analysis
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
intentionally **red before Stage 2**. A scalar-mask toy attention would already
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

Real-weight predictions use only the two pinned Mitra `model.safetensors` files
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
  --baseline test/fixtures/attention_memory/mitra_rss_before.jsonl
```

The comparison exits nonzero unless every call completes, the 1,000-row wall
time is <=110% of baseline, the 2,000-row RSS is <=50% of baseline, and the
4,000-row peak is below **15,000,000,000 bytes**. Every measurement stores SQL,
binary hashes, settings, output, exit status, RSS and elapsed time. Output files
are created exclusively so reference evidence cannot be silently replaced.
