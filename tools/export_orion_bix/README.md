# export_orion_bix — Orion-BiX (Lexsi Labs) → weight-free ONNX

WS-A exporter for onboarding **Orion-BiX** (`Lexsi/Orion-BiX`, MIT) into the
anofox-tabfm engine. Mirrors `tools/export_tabicl` — Orion-BiX is a TabICL
descendant, so the upstream package is pinned by **git sha** (it is not on PyPI)
and patched at runtime rather than vendored. No upstream source and no weight
bytes live in this repo.

```bash
uv sync
# shipping graph (real dims) -> resources/
uv run export_orion_bix --config real --out ../../resources
# committed CI fixture (random-init graph + safetensors + golden)
uv run make_orion_bix_fixture ../../test/fixtures/orion_bix
uv run pytest   # export, dynamism, license-wall and fixture-pin guards
# verify the committed tensor map covers the real checkpoint 1:1
uv run python convert_weights.py
```

## Exported contract (engine feeds by NAME)

```
inputs:  x [1,T,H] f32   (preprocessed features, all rows; H dynamic)
         y [1,S]   f32   (TRAIN labels only; train_size is implicit = len(y))
output:  logits [1,T,C] f32   (C = max_classes = 10)
```

Same `(x, y)`-only shape as TabPFN and TabICL, so the engine's y-as-train-prefix
path drives it with **no model-specific C++**. `cat_mask`/`d`/`train_size` are
omitted; the engine reads predictions on rows `>= S`.

**Classification only.** Upstream ships `sklearn/classifier.py` and no regression
head, so the model spec declares `capabilities: ["classify"]` and
`tabfm_regress(..., model := 'orion-bix')` raises the unsupported-task error.

## What the released checkpoint actually is

Read from `Orion-BiX-v1.1.ckpt`'s own embedded `config` (27,051,666 params,
277 tensors), and transcribed into `configs._REAL_KWARGS`:

| flag | value | consequence |
|---|---|---|
| `col/row/icl_attention_type` | **`"standard"`** | despite the model's name, `BiAxialAttention` and `LinearAttentionBlock` are **not instantiated** — the traced path is ISAB → MHA+RoPE → MHA |
| `*_feature_map` | `"identity"` | linear-attention feature maps unused |
| state_dict keys | `_orig_mod.*` | saved from a `torch.compile`-wrapped module |

`configs.assert_shipped_path` fails loudly if a future checkpoint flips an
attention flag, rather than silently exporting a different architecture.

## What is patched (`orion_bix_patches.py`)

Runtime monkeypatches, each mathematically identical to upstream on the
inference path:

| upstream | rewrite | why |
|---|---|---|
| `SkippableLinear.forward` | branchless `torch.where` | `if skip_mask.any(): out[mask]=skip` is a data-dependent branch |
| `InducedSelfAttentionBlock.forward` | compute-all, then mask | same skip pattern; LayerNorm of a constant column is 0, never NaN |
| `RotaryEmbedding.__init__` | `cache_if_possible=False` | the freq cache becomes a **FakeTensor** under tracing (serialization dies), and would bake the export example's row count into the rotary table |

The wrapper also puts the model in `train()`: like TabICL, Orion-BiX dispatches
on `self.training`, and the eval path routes through `InferenceManager`
(chunking, memory probing, Python loops). With `dropout=0.0` in the released
config the two are numerically identical.

Verified: parity **2.24e-07** (budget 1e-3) at shapes different from the export
example, 277/277 initializers mapped, and `convert_weights.py` confirms all 277
map keys are present in the real checkpoint.

## Preprocessing

`orion_bix_v1_minimal` — **not** a `*_raw` profile. Unlike TabPFN/TabICL,
Orion-BiX does no internal normalization; its sklearn wrapper standardizes
externally (`CustomStandardScaler`, `RTDLQuantileTransformer`,
`OutlierRemover`). The engine therefore standardizes features, as it does for
`tabfm-v1` and `mitra`.

## The GPU graph

The GPU plugins (ggml-cuda, ggml-rocm, MLX) run the same positional graph as the CPU, rewritten so each initializer points at the cached `model.safetensors` as ONNX external data (`graph_ext_*`). `tools/make_external_graph.py` writes it and prints the safetensors header sha the engine pins in `ExpectedWeightsHeaderShaFor`:

```bash
W=~/.cache/anofox-tabfm/Lexsi__Orion-BiX@9504590d769648eeeb7ecfb0fead2a01c11fb12a   # written by tabfm_download
python ../make_external_graph.py classification --weights $W/classification/model.safetensors \
    --graph ../../resources/graph_orion_bix_classification.onnx --tensor-map ../../resources/tensor_map_orion_bix_classification.json \
    --out ../../resources/graph_ext_orion_bix_classification.onnx
```

`tools/export_orion_msp` is the same for Orion-MSP.


## Context-cache pair (#37)

`uv run export_orion_bix --config real --out ../../resources --split-context`
exports `graph_prepare_orion_bix_classification.onnx` and
`graph_query_orion_bix_classification.onnx`, each with its own tensor map. The combined
benchmark is left intact. The graphs retain the combined model's initializer names
and consume the existing mirrored `model.safetensors`; no new weight upload is needed.

Prepare computes column ISAB hidden states and support-derived skip masks, per-ICL-layer
projected K/V, and `context_logits`. Query reads that state and scores query rows only.
Reserved class columns reuse the prepare mask, avoiding the query-only skip-mask trap.
The model remains the sole `m` submodule in each wrapper to preserve initializer names.

Before shipping, run the C++ `[context_phase4_real]` gate with `TABFM_REAL_WEIGHTS=1`
and `TABFM_CONTEXT_MODEL=orion-bix`, the corresponding real SQL test, and
`uv run python tools/bench/context_cache.py --models orion-bix`. The frozen combined
fixtures must not be regenerated to accommodate the pair. Export success alone does
not establish real-weight exactness or a warm-call speedup.
