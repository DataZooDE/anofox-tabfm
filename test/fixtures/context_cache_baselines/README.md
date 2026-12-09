Pre-Phase-3/4 **combined ggml graph** outputs, captured from main
`98f8149875a2246427a0a074a45b84c94e309ed5` before any production source or bundled
graph changed. These files contain predictions only, no weight bytes.

There are 24 fixtures: two `(S,Q,H)` shapes `(12,5,4)` and `(33,9,7)` for each of
12 model/tasks: Orion BiX/MSP classification, Kumo small/medium/large both tasks,
and TabDPT/v1.3 both tasks. `provenance.json` records graph/source/file hashes and
verified weight hashes with the pinned mirror URLs. All weights were already
cached; capture downloaded nothing.

Format: first line `T C`, followed by `T*C` float32 logits (or raw-space regression
outputs), in row-major order. Nine significant digits round-trip a float32.
These are raw model outputs, including context logits; the SQL real tests also
exercise preprocessing, class decoding and fitted second passes.

Inputs are deterministic dyadic values (no PRNG or libm dependency), defined by
`RealContextPair` in `test/cpp/test_tabfm_context_cache.cpp`. Feature zero increases
with row index, so the support is already in numeric lexicographic order. This
makes the captured combined reference remain valid after canonical sorting;
model-specific order-sensitivity measurements belong to the separate Stage 2
gate. Classification uses three classes. Regression targets are near 40, making
relative error and accidentally omitted target inverse scaling meaningful.

The capture command was:

```bash
DATAZOO_DISABLE_TELEMETRY=1 TABFM_REAL_WEIGHTS=1 \
TABFM_CONTEXT_CAPTURE=test/fixtures/context_cache_baselines \
  taskset -c 0-3 build/release/test/unittest --test-dir . '[context_phase4_real]'
```

Without `TABFM_CONTEXT_CAPTURE`, that same test reads these immutable references,
checks combined outputs, requires a split session, compares every raw output at
`1e-4` (classification absolute, regression relative), checks zero label flips,
query batching and prepare counters, and requires a changed-label control to
move query predictions. Use `TABFM_CONTEXT_MODEL=<id>` to select one model.
**Do not regenerate these fixtures while implementing Stage 2.**
