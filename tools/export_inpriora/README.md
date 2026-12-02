# export_inpriora: Inpriora (Ant Group) to weight-free ONNX

Exporter for the built-in `inpriora` model (`ai-for-data/inpriora`, Apache-2.0 code and weights), one graph per task.

```bash
cd tools/export_inpriora && uv sync
uv run export_inpriora --task classification --out ./out    # graph, tensor map and report; same for regression
uv run make_inpriora_fixture ../../test/fixtures/inpriora   # the committed random-init CI fixture
uv run pytest                                               # TABFM_REAL_WEIGHTS=1 adds the real-weight tests
```

Copy the results to `resources/`, then build the GPU graphs with the released safetensors (no conversion):

```bash
W=~/.cache/anofox-tabfm/ai-for-data__inpriora@8c41fb1a17dc775cf5c2d76bbe91097d55a040c9
uv run python ../make_external_graph.py classification --weights $W/classification/model.safetensors \
    --graph ../../resources/graph_inpriora_classification.onnx --tensor-map ../../resources/tensor_map_inpriora_classification.json \
    --out ../../resources/graph_ext_inpriora_classification.onnx      # prints the header sha ExpectedWeightsHeaderShaFor pins
```

`inpriora_patches.py` describes the graph contract, the in-graph midranks and each runtime patch. Measurements are in
`docs/REAL_MODELS.md`.
