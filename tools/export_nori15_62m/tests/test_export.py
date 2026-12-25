"""Nori 1.5 62M: the patches are upstream's function, the graph is the wrapper's.

Random weights at the fixture config (every structural flag of the released model, tiny dims), offline and fast. The
contracts that need the released weights are in test_real_weights.py.
"""

from __future__ import annotations

import pathlib
import re

import numpy as np
import onnx
import pytest
import torch

from export_nori15_62m import configs, export
from export_nori15_62m.patches import ExportWrapper, build_model, circular_groups, quantile_mean, unpatched

MLX_OPS_HEADER = pathlib.Path(__file__).resolve().parents[3] / "src" / "include" / "tabfm_mlx_ops.hpp"


@pytest.fixture(scope="module")
def model():
    return build_model(configs.fixture().model_config, seed=3)


# ---- the config ---------------------------------------------------------------------------------------


def test_the_fixture_has_every_structural_flag_of_the_released_config():
    real, fix = configs.real().model_config, configs.fixture().model_config
    sizes = {"target_tokens", "row_layers", "row_heads", "row_hidden_dim", "column_inducing_points", "row_readback_period"}
    a, b = real["two_phase_config"], fix["two_phase_config"]
    assert {k: v for k, v in a.items() if k not in sizes} == {k: v for k, v in b.items() if k not in sizes}
    assert set(a) == set(b) and a["target_tokens"] == b["target_tokens"] == 4
    assert fix["features_per_group"] == real["features_per_group"] == 3 and fix["feature_group_circular"]


@pytest.mark.parametrize("change,why", [
    ({"mask_prediction": True}, "imputation dict"),
    ({"task_type": "cls"}, "regression-only"),
    ({"feature_positional_embedding_type": "learned"}, "deterministic"),
    ({"feature_group_circular": False}, "circular"),
])
def test_a_config_off_the_traced_path_is_refused(change, why):
    with pytest.raises(ValueError, match=why):
        configs.assert_shipped_path(dict(configs.fixture().model_config, **change))


def test_the_released_random_tie_code_is_refused():
    """The checkpoint says "random"; the graph ships "ramp" (configs.py)."""
    cfg = configs.fixture().model_config
    cfg["encoder_config_x"]["prompt_quantile_ple_tie_code"] = "random"
    with pytest.raises(ValueError, match="not reproducible"):
        configs.assert_shipped_path(cfg)


def test_the_random_tie_code_does_not_survive_float32_rounding_and_the_ramp_does():
    """Why: one float32 ulp in one cell moves the "random" code by order one, the ramp not at all."""
    import synthefy_nori.model.encoders as emod

    x = torch.tensor([0.7071068, -1.4142135, 0.7071068, 0.3]).view(1, 1, 4, 1)
    moved = x.clone()
    moved[0, 0, 3, 0] = torch.nextafter(moved[0, 0, 3, 0], torch.tensor(1.0))
    a, b = (emod.PromptQuantilePLEEncoder._get_row_hash_positions(v) for v in (x, moved))
    assert (a - b).abs().max() > 1e-3
    edges = {"edges": torch.tensor([0.7071068]).expand(1, 4, 1, 9)}
    a, b = (emod.PromptQuantilePLEEncoder.encode(v, edges, tie_code="ramp") for v in (x, moved))
    assert torch.equal(a, b)


def test_the_released_architecture_builds_at_the_released_tensor_count():
    real = build_model(configs.real().model_config, seed=0)
    assert len(real.state_dict()) == 454
    assert sum(v.numel() for v in real.state_dict().values()) == 62_575_969


@pytest.mark.parametrize("h", [1, 2, 3, 4, 5, 9])
def test_the_circular_groups_are_upstreams(model, h):
    value = torch.arange(2 * 3 * h, dtype=torch.float32).view(2, 3, h)
    assert torch.equal(circular_groups(value, 3, h), model._get_feature_tokens(value))


# ---- the patches --------------------------------------------------------------------------------------


@pytest.mark.parametrize("t,h,s", [(30, 7, 20), (12, 4, 5), (9, 1, 2), (17, 2, 10)])
def test_the_patched_forward_is_upstreams_forward(model, t, h, s):
    """Every patch is the identical function on the inference path: the patched model and upstream's own
    forward (every patch reverted) agree, at odd and even widths, one feature, and S = 2."""
    torch.manual_seed(t + h + s)
    x, y = torch.randn(1, t, h), torch.randn(1, s)
    with torch.no_grad():
        ours = model(x, y, eval_pos=s, task_type="reg")
        with unpatched():
            theirs = model(x, y, eval_pos=s, task_type="reg")
    assert ours.shape == theirs.shape == (1, t - s, model.num_reg_quantiles)
    assert torch.allclose(ours, theirs, atol=1e-6, rtol=1e-6)


def test_the_patched_forward_handles_missing_values_like_upstream(model):
    torch.manual_seed(5)
    x, y = torch.randn(1, 24, 6), torch.randn(1, 15)
    x[0, 3, 2] = float("nan")
    x[0, 17, 0] = float("nan")
    x[0, 20, 5] = float("inf")
    x[0, :, 4] = 1.0                      # a constant column: the PLE boundaries are all equal
    with torch.no_grad():
        ours = model(x, y, eval_pos=15, task_type="reg")
        with unpatched():
            theirs = model(x, y, eval_pos=15, task_type="reg")
    assert torch.isfinite(ours).all()
    assert torch.allclose(ours, theirs, atol=1e-6, rtol=1e-6)


def _tied_table(t, s, seed):
    """Columns whose context quantiles tie: binary, 3 levels, zero-inflated, constant, and one continuous."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(1, t, 5, generator=g)
    x[..., 0] = (x[..., 0] > 0).float()
    x[..., 1] = x[..., 1].round().clamp(-1, 1)
    x[..., 2] = torch.where(x[..., 2] > 0.3, x[..., 2], torch.zeros_like(x[..., 2]))
    x[..., 3] = 2.0
    x[0, s:, 3] = torch.linspace(1.0, 3.0, t - s)       # queries below, at and above a constant column
    x[0, 1, 2] = float("nan")
    return x, torch.randn(1, s, generator=g)


@pytest.mark.parametrize("t,s", [(40, 25), (12, 2), (90, 70)])
def test_tied_columns_use_upstreams_ramp_code(model, t, s):
    """Patch 8: the zero-width bins of tied columns, without the cummax / cummin ONNX has no op for."""
    x, y = _tied_table(t, s, t)
    with torch.no_grad():
        ours = model(x, y, eval_pos=s, task_type="reg")
        with unpatched():
            theirs = model(x, y, eval_pos=s, task_type="reg")
    assert torch.allclose(ours, theirs, atol=1e-6, rtol=1e-6)


def test_the_ramp_coordinates_are_upstreams_bit_for_bit():
    import synthefy_nori.model.encoders as emod

    edges = torch.tensor([[0., 0, 0, 1, 1, 2, 2, 2, 2], [3., 3, 3, 3, 3, 3, 3, 3, 3],
                          [0., 1, 2, 3, 4, 5, 6, 7, 8], [-1., -1, 0, 0, 0, 1, 2, 2, 3]])[None, None]
    x = torch.tensor([-1., 0, 0.5, 1, 2, 3, 9, float("nan")]).view(1, 8, 1, 1).expand(1, 8, 1, 4)
    got = emod.PromptQuantilePLEEncoder.encode(x, {"edges": edges}, tie_code="ramp")
    with unpatched():
        want = emod.PromptQuantilePLEEncoder.encode(x, {"edges": edges}, tie_code="ramp")
    assert torch.equal(got, want)


def test_the_decimal_exponent_is_upstreams_at_and_around_every_power_of_ten(model):
    """Patch 9: equal to upstream's floor(log10(x)), including exactly 10**k (where Log(x) / Log(10) is not)."""
    from synthefy_nori.model.encoders import RBFembedding

    rbf = next(m for m in model.modules() if isinstance(m, RBFembedding))
    p = torch.tensor([float(f"1e{k}") for k in range(-12, 13)], dtype=torch.float32)
    x = torch.cat([p, -p, torch.nextafter(p, p * 2), torch.nextafter(p, p * 0), torch.zeros(1),
                   torch.logspace(-8, 8, 997), torch.tensor([100.0, -100.0, 1.0])]).double()
    mantissa, exponent = rbf._rbf_scientific_decompose(x)
    want_mantissa, want_exponent = RBFembedding._rbf_scientific_decompose(rbf, x)
    assert torch.equal(exponent, want_exponent) and torch.equal(mantissa, want_mantissa)


@pytest.mark.parametrize("t,s", [(20, 8), (530, 511), (530, 512), (640, 600)])
def test_context_rows_of_the_first_layer_use_the_fixed_label_scale(model, t, s):
    """Patch 7: context rows scale by log(512) and query rows by log(S), below, at and above S = 512."""
    torch.manual_seed(t)
    x, y = torch.randn(1, t, 3), torch.randn(1, s)
    with torch.no_grad():
        ours = model(x, y, eval_pos=s, task_type="reg")
        with unpatched():
            theirs = model(x, y, eval_pos=s, task_type="reg")
    assert torch.allclose(ours, theirs, atol=1e-5, rtol=1e-5)


def test_the_closed_form_mean_is_upstreams_quantile_mean_on_the_released_grid():
    from synthefy_nori.model.quantile_dist import quantile_dist_mean_simple

    k = 999
    tau = torch.tensor([(i + 1.0) / (k + 1.0) for i in range(k)], dtype=torch.float64)
    q = torch.randn(7, k, dtype=torch.float64) * 3 + 1          # deliberately unsorted
    assert torch.allclose(quantile_mean(q), quantile_dist_mean_simple(q, tau), atol=1e-12, rtol=0)


def test_the_wrapper_is_upstreams_regressor_on_one_forward(model):
    """The wrapper = upstream's NoriRegressor point path for ONE member: z-score y (population std),
    forward, quantile mean, invert. Query rows only, since upstream predicts only those."""
    from synthefy_nori.model.quantile_dist import quantile_dist_mean_simple

    rng = np.random.default_rng(0)
    xtr, xte = rng.standard_normal((25, 5)), rng.standard_normal((9, 5))
    ytr = rng.standard_normal(25) * 40 + 150
    x = torch.from_numpy(np.vstack([xtr, xte]).astype(np.float32))[None]
    with torch.no_grad():
        ours = ExportWrapper(model)(x, torch.from_numpy(ytr.astype(np.float32))[None])[0, 25:, 0].double()
        mu, sd = ytr.mean(), ytr.std()
        with unpatched():
            q = model(x, torch.from_numpy(((ytr - mu) / sd).astype(np.float32))[None], eval_pos=25,
                      task_type="reg")
        tau = torch.tensor(model.regression_quantiles, dtype=torch.float64)
        theirs = quantile_dist_mean_simple(q[0].double(), tau) * sd + mu
    assert torch.allclose(ours, theirs, atol=1e-3, rtol=1e-5)


def test_context_rows_are_the_context_presented_again_as_queries(model):
    """Rows < S are in-context values: the prediction a row gets when it is presented as a query against
    the full context, not a pad. Equal to asking for exactly those rows as the test set."""
    torch.manual_seed(1)
    x, y = torch.randn(1, 20, 5), torch.randn(1, 12)
    w = ExportWrapper(model)
    with torch.no_grad():
        full = w(x, y)[0, :, 0]
        ctx_as_queries = w(torch.cat([x[:, :12], x[:, :12]], dim=1), y)[0, 12:, 0]
    assert torch.allclose(full[:12], ctx_as_queries, atol=1e-5)
    assert full[:12].std() > 0


def test_query_rows_do_not_see_each_other(model):
    """Row attention is context-only, so a query row's answer cannot depend on which other queries come with
    it (the property the engine's query chunking relies on)."""
    torch.manual_seed(2)
    x, y = torch.randn(1, 18, 4), torch.randn(1, 10)
    w = ExportWrapper(model)
    with torch.no_grad():
        both = w(x, y)[0, 10:, 0]
        alone = torch.stack([w(torch.cat([x[:, :10], x[:, 10 + i:11 + i]], dim=1), y)[0, 10, 0]
                             for i in range(8)])
    assert torch.allclose(both, alone, atol=1e-5)


def test_the_clamp_activation_equals_relu_including_nan_and_negative_zero(model):
    """Patch 6: the replaced ReLUs are the same function on every input an activation can see."""
    relus = [m for m in model.modules() if type(m) is torch.nn.ReLU]
    assert relus, "the 1.5 encoder has ReLUs (its fusion network): the patch has something to replace"
    probe = torch.tensor([-3.0, -0.0, 0.0, 0.5, 7.0, float("nan"), float("inf"), -float("inf")])
    for relu in relus:
        want = torch.nn.functional.relu(probe)
        got = relu(probe)
        assert torch.equal(torch.nan_to_num(got, nan=-1.0), torch.nan_to_num(want, nan=-1.0))
        assert torch.isnan(got[5]) == torch.isnan(want[5])


# ---- the graph ----------------------------------------------------------------------------------------


def _mlx_ops() -> set[str]:
    text = MLX_OPS_HEADER.read_text()
    body = text.split("MlxImplementedOps()", 1)[1].split("};", 1)[0]
    return set(re.findall(r'"([A-Za-z0-9_]+)"', body))


def test_the_graph_is_dynamic_weight_free_and_runs_on_every_backend_op_set(tmp_path, model):
    """ORT on the exported graph = the wrapper, at shapes OTHER than the export example (odd and even H,
    a single feature, S far from T), every checkpoint tensor is an external stub that is deleted afterwards,
    and every op is one the MLX interpreter runs (Unique and Relu cost LimiX its first MLX port)."""
    cfg = configs.fixture()
    graph = tmp_path / "g.onnx"
    w = export.export_graph(model, graph, dim_rows=cfg.dim_rows, dim_train=cfg.dim_train,
                            dim_features=cfg.dim_features, example=cfg.example)
    tensor_map = export.postprocess(graph, dict(model.state_dict()))
    parity = export.check_parity(graph, w, ((40, 7, 30), (9, 1, 5), (33, 10, 21), (25, 2, 3)))
    assert parity["ok"], parity
    # the two data-dependent rules of this architecture, in the graph itself: tied columns, and S on both sides of
    # the fixed 512-key scale (a graph traced at S = 12 must not have folded either)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    for t, s in ((40, 25), (640, 600), (530, 512)):
        x, y = _tied_table(t, s, t)
        with torch.no_grad():
            want = w(x, y).numpy()
        got = sess.run(["logits"], {"x": x.numpy(), "y": y.numpy()})[0]
        assert np.abs(got - want).max() < 1e-4, (t, s, np.abs(got - want).max())
    ops = {n.op_type for n in onnx.load(str(graph), load_external_data=False).graph.node}
    assert not ops & {"Unique", "Relu", "NonZero", "Einsum"}, ops
    assert ops <= _mlx_ops(), sorted(ops - _mlx_ops())
    export.delete_weight_data(graph)
    export.assert_weight_free(graph, tensor_map)
    # every checkpoint tensor is a graph initializer (the engine injects them all by name)
    assert set(tensor_map["initializers"].values()) == set(model.state_dict())


# ---- the weights file ---------------------------------------------------------------------------------


def _write_ckpt(tmp_path, model, key):
    sd = {k: v.detach().contiguous().clone() for k, v in sorted(model.state_dict().items())}
    path = tmp_path / "nori.pt"
    torch.save({"model_config": configs.fixture().model_config, key: sd,
                "inference_config": {"name": "model_v4_inference.json", "members": []}}, str(path))
    return path


def test_convert_reads_the_released_layout(tmp_path, model):
    """nori.pt -> bare, sorted, float32 safetensors."""
    from safetensors import safe_open

    from export_nori15_62m import convert

    src = _write_ckpt(tmp_path, model, "model_state_dict")
    out = tmp_path / "model.safetensors"
    assert convert.convert(src, out) == len(model.state_dict())
    with safe_open(str(out), "pt") as f:
        assert list(f.keys()) == sorted(model.state_dict())
        for name, value in model.state_dict().items():
            assert torch.equal(f.get_tensor(name), value.to(torch.float32)), name


def test_convert_refuses_a_checkpoint_with_no_weights(tmp_path):
    from export_nori15_62m import convert

    path = tmp_path / "empty.pt"
    torch.save({"model_config": {}}, str(path))
    with pytest.raises(ValueError, match="model_state_dict"):
        convert.convert(path, tmp_path / "x.safetensors")


@pytest.mark.parametrize("rows", [slice(0, 5), slice(5, 9), slice(0, 9)])
def test_the_parity_gate_refuses_a_graph_that_answers_nan(tmp_path, monkeypatch, rows):
    """max(0.0, nan) is 0.0 in Python: a NaN difference used to count as no difference."""
    import types
    import onnxruntime as ort

    out = np.zeros((1, 9, 1), dtype=np.float32)
    broken = out.copy()
    broken[:, rows] = np.nan
    monkeypatch.setattr(ort, "InferenceSession", lambda *a, **k: types.SimpleNamespace(run=lambda *a: (broken,)))
    parity = export.check_parity(tmp_path / "g.onnx", lambda x, y: torch.from_numpy(out), ((9, 1, 5),))
    assert not parity["ok"]
