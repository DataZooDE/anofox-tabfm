# Stage 2 validation

Functional checks pass. **Performance acceptance remains open.** Some observed RSS and latency values exceed baseline; these measurements do not establish the requested no-regression condition. No upload or commit was performed.

The 288 C++ cases (115,472 assertions), 79 SQL cases (2,552 assertions), cached real-model accuracy suite (227 assertions), cached TabICL context-cache suite (35 assertions), and documentation checker (55 snippets) passed. The normal suite retains existing opt-in network/GPU skips. All 15 unchanged Stage 1 mirror cases passed 1,096 assertions.

All 20 mirrored task defaults downloaded from file:// staging into an empty cache without a checkpoint. Their full bytes match the existing compute files, and every prediction output column matches the preserved baseline exactly on the repository’s 200-row fresh-download sample. `validation.json` records prediction CSV hashes, binary hashes, all timing samples and controls.

The output tree has 84 files and was rebuilt twice with an identical manifest. All 20 pinned original model cards declare allowed licenses. All 13 generated model cards parse as YAML with HTTPS license links. The external inventory includes every file’s size and SHA-256, including the manifest itself.

## Runtime measurements

Five warm calls per executable/task; two engine and two DuckDB threads, CPU affinity 0–3. The independent cache sits on the same filesystem as the original cache. MB below is decimal peak RSS; times are warm medians. Original and mirror predictions match in every row.

| Model / task | RSS MB before → after | Warm seconds before → after |
|---|---:|---:|
| kumo-tabular-large / classification | 983.67 → 1098.92 | 4.792 → 4.282 |
| kumo-tabular-large / regression | 996.45 → 1123.00 | 3.714 → 4.216 |
| kumo-tabular-medium / classification | 382.21 → 494.81 | 2.650 → 2.348 |
| kumo-tabular-medium / regression | 496.54 → 515.10 | 2.471 → 2.038 |
| kumo-tabular-small / classification | 248.26 → 210.26 | 0.686 → 0.749 |
| kumo-tabular-small / regression | 234.85 → 253.31 | 0.572 → 0.821 |
| mitra / classification | 403.57 → 398.80 | 7.521 → 8.718 |
| mitra / regression | 391.77 → 390.14 | 6.085 → 4.207 |
| mitra-v2 / classification | 393.05 → 399.82 | 6.795 → 6.729 |
| mitra-v2 / regression | 397.07 → 400.36 | 6.736 → 5.323 |
| nori-1-5 / regression | 224.09 → 225.32 | 2.042 → 2.062 |
| nori-30m / regression | 247.71 → 246.09 | 3.159 → 3.017 |
| orion-bix / classification | 210.69 → 210.78 | 0.698 → 1.004 |
| orion-msp / classification | 224.10 → 229.09 | 1.538 → 1.818 |
| tabdpt / classification | 324.05 → 332.05 | 1.318 → 2.211 |
| tabdpt / regression | 326.41 → 325.11 | 1.575 → 2.099 |
| tabdpt-v1-3 / classification | 317.45 → 323.52 | 1.046 → 1.056 |
| tabdpt-v1-3 / regression | 325.86 → 337.63 | 1.181 → 1.175 |
| tabicl-v2 / classification | 225.26 → 233.99 | 0.281 → 0.308 |
| tabicl-v2 / regression | 251.66 → 236.25 | 0.220 → 0.283 |

Reversing execution order changed several timing comparisons (TabDPT classification: 1.678× in the primary run versus 0.818× in the control). A same-cache control also varied from 3.91 to 8.12 seconds for the baseline alone. This shared host was running other CPU workloads; no unrelated processes were stopped.

Kumo medium classification retained a higher uninstrumented RSS peak in the order control. The memory probe showed approximately 358 MB versus 367 MB retained RSS, while peak RSS differed more. Allocation profiling then reported **220.61 MB peak heap for both binaries**, with the same 445.52 KB retained allocation total; instrumented RSS was 502.73 MB baseline versus 501.98 MB mirror. Instrumentation changes allocation/residency behavior, so this is diagnostic evidence, not proof that the default-path RSS gate passes.

## Reproduce the controls

Use `validate.py` as described in README.md, then run:

```sh
python3 tools/mirror_models/validate.py \
  --baseline build/reference/duckdb --duckdb build/stage1/duckdb \
  --staging /home/jr/Projects/datazoo/hf-staging/anofox-tabfm-models \
  --affinity 0-3 --models kumo-tabular-medium tabdpt orion-bix \
  --mirror-first --repeats 3 --out build/mirror-validation-order-control
DATAZOO_DISABLE_TELEMETRY=1 taskset -c 0-3 heaptrack --record-only \
  -o build/mirror-heap-reference build/reference/duckdb -batch -no-init \
  < tools/mirror_models/memory_probe.sql
DATAZOO_DISABLE_TELEMETRY=1 taskset -c 0-3 heaptrack --record-only \
  -o build/mirror-heap-current build/stage1/duckdb -batch -no-init \
  < tools/mirror_models/memory_probe.sql
```

A baseline CLI must be preserved before changing source routing. The supplied memory probe uses the default cache path from this workspace; adjust it for another machine. The normal validation runner accepts `--source-cache`.
