# export_limix2: LimiX-2 (StableAI) to weight-free ONNX

> Built with StableAI LimiX. The code is under the [Stable AI Technology Co., Ltd. License v1.0](https://github.com/limix-ldm-ai/LimiX/blob/main/LICENSE.txt),
> the weights under the [StableAI LimiX Non-Commercial License](https://huggingface.co/stable-ai/LimiX-2-1016/blob/main/LICENSE).

Exporter for the built-in `limix-2` model (`stable-ai/LimiX-2-1016`), one graph per task from one checkpoint. LimiX-2M is
`tools/export_limix`.

```bash
cd tools/export_limix2 && uv sync
uv run export_limix2 --task classification --out ./out    # graph, tensor map and report; same for regression
uv run make_limix2_fixture ../../test/fixtures/limix2     # the committed random-init CI fixture
uv run pytest                                             # TABFM_REAL_WEIGHTS=1 adds the real-weight tests
```

Copy the results to `resources/`, then build the GPU graphs against the `model.safetensors` the engine writes beside the checkpoint
(`CALL tabfm_download('classification', model := 'limix-2')`; `tools/export_limix`'s `convert_limix_weights` writes the same bytes):

```bash
W=~/.cache/anofox-tabfm/stable-ai__LimiX-2-1016@276f3d3266d2c7b360ddecb04ada1552c6f15b4e
uv run python ../make_external_graph.py classification --weights $W/model.safetensors \
    --graph ../../resources/graph_limix2_classification.onnx --tensor-map ../../resources/tensor_map_limix2_classification.json \
    --out ../../resources/graph_ext_limix2_classification.onnx      # prints the header sha ExpectedWeightsHeaderShaFor pins
```

`limix2_patches.py` describes the graph contract, the fixed column draw and each runtime patch. Measurements are in
`docs/REAL_MODELS.md`.
