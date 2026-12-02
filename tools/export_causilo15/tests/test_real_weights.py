"""The released weights: the graph against the package's own ``mode="light"``, end to end from the raw table. Needs
TABFM_REAL_WEIGHTS=1 and the engine's cache (CALL tabfm_download(..., model := 'causilo-1-5'))."""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pytest
import torch
from sklearn.datasets import load_diabetes, load_wine
from sklearn.model_selection import train_test_split

from export_causilo15 import configs, export
from export_causilo15.causilo15_patches import load_real, unpatched

pytestmark = pytest.mark.skipif(not os.environ.get("TABFM_REAL_WEIGHTS"), reason="set TABFM_REAL_WEIGHTS=1")
CACHE = pathlib.Path(os.environ.get("TABFM_CACHE_DIR", pathlib.Path.home() / ".cache/anofox-tabfm"))
REPO = CACHE / f"nums-ai__causilo-1.5@{configs.REVISION}"
KIND = {"classification": "classifier", "regression": "regressor"}


@pytest.mark.parametrize("task", list(KIND))
def test_the_graph_on_the_real_weights_is_upstreams_light_mode(task, tmp_path):
    import onnxruntime as ort
    from causilo import CausiloClassifier, CausiloRegressor
    from huggingface_hub import hf_hub_download

    raw = pathlib.Path(hf_hub_download("nums-ai/causilo-1.5", f"{KIND[task]}/config.json", revision=configs.REVISION)).read_bytes()
    config = json.loads(raw)
    cfg = configs.get("real", task)
    assert config["model"] == cfg.model
    weights = REPO / task / "model.safetensors"
    (tmp_path / "config.json").write_bytes(raw)            # the package checks its sha256 against the weights
    (tmp_path / "model.safetensors").symlink_to(weights)

    X, y = load_wine(return_X_y=True) if task == "classification" else load_diabetes(return_X_y=True)
    xtr, xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    est = (CausiloClassifier if task == "classification" else CausiloRegressor)(mode="light", device="cpu",
                                                                              checkpoint_path=str(tmp_path))
    with unpatched():
        est.fit(xtr, ytr)
        want = est.predict_proba(xte) if task == "classification" else est.predict(xte)
    del est

    model = load_real(cfg.model, str(weights))
    graph = tmp_path / "g.onnx"
    export.export_graph(model, graph, example=cfg.example, classes=cfg.model["max_classes"])
    del model
    x = np.vstack([xtr, xte]).astype(np.float32)[None]
    out = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"]).run(
        ["logits"], {"x": x, "y": ytr.astype(np.float32)[None]})[0][0, len(ytr):]
    if task == "classification":
        gap = np.abs(torch.softmax(torch.from_numpy(out[:, :want.shape[1]]), dim=-1).numpy() - want).max()
    else:
        gap = np.abs(out[:, 0] - want).max() / ytr.std()
    print(f"{task}: max |delta| {gap:.2e}")
    assert gap < 1e-3, gap
