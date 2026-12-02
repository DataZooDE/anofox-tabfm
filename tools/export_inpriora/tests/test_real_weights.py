"""The released weights: config, upstream's single member end to end, and the graph. Needs TABFM_REAL_WEIGHTS=1 and the
engine's cache (CALL tabfm_download(..., model := 'inpriora')); set TABFM_CACHE_DIR if it is not ~/.cache/anofox-tabfm."""

from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pytest
import torch
from sklearn.datasets import load_diabetes, load_wine
from sklearn.model_selection import train_test_split

from export_inpriora import configs, export
from export_inpriora.inpriora_patches import load_real, unpatched

pytestmark = pytest.mark.skipif(not os.environ.get("TABFM_REAL_WEIGHTS"), reason="set TABFM_REAL_WEIGHTS=1")
CACHE = pathlib.Path(os.environ.get("TABFM_CACHE_DIR", pathlib.Path.home() / ".cache/anofox-tabfm"))
REPO = CACHE / f"ai-for-data__inpriora@{configs.REVISION}"
KIND = {"classification": "classifier", "regression": "regressor"}


def _table(task):
    X, y = load_wine(return_X_y=True) if task == "classification" else load_diabetes(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, random_state=0)


@pytest.mark.parametrize("task", list(KIND))
def test_the_graph_on_the_real_weights_is_upstreams_single_member(task, tmp_path):
    from huggingface_hub import hf_hub_download
    from inpriora import InprioraClassifier, InprioraRegressor

    weights = REPO / task / "model.safetensors"
    config = json.loads(pathlib.Path(hf_hub_download("ai-for-data/inpriora", f"{KIND[task]}/config.json",
                                                     revision=configs.REVISION)).read_text())
    cfg = configs.get("real", task)
    assert {k: config[k] for k in cfg.model} == cfg.model
    model = load_real(cfg.model, str(weights))
    assert sum(p.numel() for p in model.parameters()) == config["parameter_count"]
    classes = cfg.model.get("native_classes") or 0
    graph = tmp_path / "g.onnx"
    export.export_graph(model, graph, example=cfg.example, classes=classes)

    xtr, xte, ytr, yte = _table(task)
    local = tmp_path / "ckpt"
    local.mkdir()
    (local / "config.json").write_text(json.dumps(config))
    (local / "model.safetensors").symlink_to(weights)
    common = dict(model_path=str(local), n_estimators=1, norm_methods=["none"], feature_shuffle="none", device="cpu", amp=False)
    est = InprioraClassifier(class_shuffle="none", **common) if classes else InprioraRegressor(target_transforms=[None], **common)
    with unpatched():
        est.fit(xtr, ytr)
        want = est.predict_proba(xte) if classes else est.predict(xte)

    # the engine's job: upstream's own fitted pipeline gives the standardised features
    pipe = est.ensemble_.preprocessors_["none"]
    keep = est.ensemble_.unique_filter_.transform(np.vstack([xtr, xte]))
    x = pipe.transform(keep).astype(np.float32)[None]
    mu, sd = ytr.mean(), ytr.std()
    y = (ytr if classes else (ytr - mu) / sd).astype(np.float32)[None]
    import onnxruntime as ort
    out = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"]).run(["logits"], {"x": x, "y": y})[0][0, len(ytr):]
    if classes:
        got = torch.softmax(torch.from_numpy(out[:, :want.shape[1]]), dim=-1).numpy()
        gap, budget = np.abs(got - want).max(), 2e-4
    else:
        got = out[:, 0] * sd + mu
        gap, budget = np.abs(got - want).max() / sd, 2e-4
    print(f"{task}: max |delta| {gap:.2e}")
    assert gap < budget, gap
