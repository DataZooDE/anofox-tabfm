
## Exact context pair (#37)

```sh
uv run export_tabdpt --config real --task classification --split-context --out ../../resources
uv run export_tabdpt --config real --task regression --split-context --out ../../resources
```

Use `real13` for `tabdpt-v1-3`. Prepare computes both rounds of support-only
outlier clipping, feature normalization, regression target scaling, and each
layer's K/V including thinking rows. It also emits fitted context logits.
Query uses those statistics and K/V; its attention temperature uses the cached
row count, including thinking rows. The v1.3 task-specific target encoders stay
in prepare. Every weight retains its original initializer/checkpoint name;
no transformed or new weight files are needed. `--split-context` writes only
the pair and leaves the combined graph intact.

Exports use the pinned upstream package, seeded random parameters and dynamic
support/query/feature dimensions. Run `[context_phase4_real]` with
`TABFM_REAL_WEIGHTS=1 TABFM_CONTEXT_MODEL=tabdpt` and `tabdpt-v1-3` to check frozen
combined outputs, both tasks, fitted rows, query batching and encode counters.
The real SQL gates additionally cover canonical sorting and label changes.
