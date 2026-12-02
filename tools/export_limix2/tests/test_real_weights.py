"""The released weights: config, and the graph against upstream's own forward. Needs TABFM_REAL_WEIGHTS=1 and the engine's cache
(SET anofox_tabfm_accept_hf_license = true; CALL tabfm_download('classification', model := 'limix-2'))."""

from __future__ import annotations

import os
import pathlib

import numpy as np
import pytest
import torch
from sklearn.datasets import load_diabetes, load_wine
from sklearn.model_selection import train_test_split

from export_limix2 import configs, export
from export_limix2.limix2_patches import LimiX2Wrapper, load_real
from test_export import upstream

pytestmark = pytest.mark.skipif(not os.environ.get("TABFM_REAL_WEIGHTS"), reason="set TABFM_REAL_WEIGHTS=1")
CACHE = pathlib.Path(os.environ.get("TABFM_CACHE_DIR", pathlib.Path.home() / ".cache/anofox-tabfm"))
CKPT = CACHE / f"stable-ai__LimiX-2-1016@{configs.REVISION}" / "model.ckpt"


def _without_seeds(d):
    return {k: _without_seeds(v) if isinstance(v, dict) else v for k, v in d.items() if "seed" not in k}


def test_the_config_is_the_checkpoints():
    published = _without_seeds(torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True)["config"])
    ours = configs.get("real", "regression").model
    assert {k: published[k] for k in ours} == ours


@pytest.mark.parametrize("task", ("classification", "regression"))
def test_the_graph_on_the_real_weights_is_upstreams_forward(task, tmp_path):
    import onnxruntime as ort

    cfg = configs.get("real", task)
    model = load_real(cfg.model, str(CKPT))
    X, y = load_wine(return_X_y=True) if cfg.classes else load_diabetes(return_X_y=True)
    xtr, xte, ytr, _ = train_test_split(X, y, test_size=0.3, random_state=0)
    x = torch.from_numpy(np.vstack([xtr, xte]).astype(np.float32))[None]
    yt = torch.from_numpy(ytr.astype(np.float32))[None]
    want = upstream(model, x, yt, cfg.classes, generator=torch.Generator().manual_seed(0)).numpy()
    with torch.no_grad():
        eager = LimiX2Wrapper(model, regression=not cfg.classes)(x, yt).numpy()
    graph = tmp_path / "g.onnx"
    export.export_graph(model, graph, example=cfg.example, classes=cfg.classes)
    del model
    got = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"]).run(["logits"], {"x": x.numpy(), "y": yt.numpy()})[0]
    if cfg.classes:
        want, eager, got = (torch.softmax(torch.from_numpy(v), dim=-1).numpy() for v in (want, eager, got))
    scale = 1.0 if cfg.classes else ytr.std()
    gaps = [np.abs(v - want).max() / scale for v in (eager, got)]
    print(f"{task}: eager {gaps[0]:.2e}, graph {gaps[1]:.2e}")
    assert max(gaps) < 2e-4, gaps
