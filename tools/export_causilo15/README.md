# export_causilo15: Causilo 1.5 (Nums AI) to weight-free ONNX

Exporter for the built-in `causilo-1-5` model (`nums-ai/causilo-1.5`; Apache-2.0 code, non-commercial weights), one graph per task. Causilo 1.0 has its own
exporter, `tools/export_causilo`.

```bash
cd tools/export_causilo15 && uv sync
uv run export_causilo15 --task classification --out ./out    # graph, tensor map and report; same for regression
uv run make_causilo15_fixture ../../test/fixtures/causilo15   # the committed random-init CI fixture
uv run pytest                                               # TABFM_REAL_WEIGHTS=1 adds the real-weight tests
```

Copy the results to `resources/`, then build the GPU graphs with the released safetensors (no conversion):

```bash
W=~/.cache/anofox-tabfm/nums-ai__causilo-1.5@c2109e225b6cad0e827acf2e454c82fc550f5e7e
uv run python ../make_external_graph.py classification --weights $W/classification/model.safetensors \
    --graph ../../resources/graph_causilo15_classification.onnx --tensor-map ../../resources/tensor_map_causilo15_classification.json \
    --out ../../resources/graph_ext_causilo15_classification.onnx      # prints the header sha ExpectedWeightsHeaderShaFor pins
```

`causilo15_patches.py` describes the graph contract, the in-graph preprocessing and midranks and each runtime patch. Measurements are in
`docs/REAL_MODELS.md`.
