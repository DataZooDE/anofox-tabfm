This synthetic, deliberately order-sensitive exact pair tests canonical support
ordering through preprocessing, cache lookup, inference and fitted-row decode.
It contains no trained weights. `scale = [.125, .25, .5]` is the only initializer
in `model.safetensors`.

The first support feature row plus its encoded target forms `state`. Every row
returns `x + state * scale`, so misplaced fitted rows and a sort applied only with
the cache enabled both change predictions. The C++ oracle independently pins the
minimum support row under numeric lexicographic feature order, then target order.
Duplicates retain their caller positions. Signed-zero ties must either have a
stable total order or be normalized, so their bit patterns cannot create shuffle
misses. The SQL test scans four physical row
groups at `threads=8` without ordering, and repeats against reversed physical
storage to guarantee different caller order even on a repeatable scheduler.

Regenerate deterministically:

```bash
uv run --with onnx --with numpy --with safetensors python tools/bench/make_context_order_fixture.py
```

These graphs prove the engine's ordering contract, not model accuracy or the
floating-point order sensitivity of any trained model.
