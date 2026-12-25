# export_nori15_62m: Nori 1.5 62M (Synthefy) to weight-free ONNX

Exporter for the built-in `nori-1-5-62m` model, regression only: `Synthefy/Nori-1-5` @ `91af7346989f7e00603561ae111909df64628622`
(`nori.pt`, run v11.8.4, Apache-2.0). The 21M `nori-1-5` and `nori-30m` come from `tools/export_nori`, which pins an older `synthefy-nori`
that cannot load this checkpoint; this project pins 0.26.0.

```bash
cd tools/export_nori15_62m && uv sync
uv run export_nori15_62m --config real --out ./out                  # graph, tensor map and report
uv run make_nori15_62m_fixture ../../test/fixtures/nori15_62m       # the committed random-init CI fixture
uv run pytest                                                       # TABFM_REAL_WEIGHTS=1 adds the real-weight tests
```

Copy the graph, map and report to `resources/`, then build the GPU graph against the `model.safetensors` that
`CALL tabfm_download('regression', model := 'nori-1-5-62m')` leaves in the cache:

```bash
uv run python ../make_external_graph.py regression --weights <cache>/model.safetensors \
    --graph ../../resources/graph_nori15_62m_regression.onnx --tensor-map ../../resources/tensor_map_nori15_62m_regression.json \
    --out ../../resources/graph_ext_nori15_62m_regression.onnx      # prints the header sha ExpectedWeightsHeaderShaFor pins
```

- **Contract**: `(x, y)` in, one value per row out. The split is `len(y)`; the target is standardised in the graph; the output is
  the mean of the 999 quantiles. One forward, not upstream's 4-member ensemble.
- **Tied values**: the graph uses upstream's `ramp` code where the checkpoint says `random` (`configs.py` explains why).
- **Patches**: `patches.py` describes the eleven runtime patches; `tests/test_export.py` compares each with upstream.

Measurements are in `docs/REAL_MODELS.md`.
