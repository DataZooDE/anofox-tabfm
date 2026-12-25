"""The committed CI fixture's builder: determinism, conditioning, layout, and that the committed files match it."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re

import numpy as np
import onnx
import pytest
import torch

from export_nori15_62m import configs, fixture
from export_nori15_62m.patches import ExportWrapper

COMMITTED = pathlib.Path(__file__).resolve().parents[3] / "test" / "fixtures" / "nori15_62m"
MLX_OPS_HEADER = pathlib.Path(__file__).resolve().parents[3] / "src" / "include" / "tabfm_mlx_ops.hpp"


@pytest.fixture(scope="module")
def model():
    return fixture.seeded_model()


def test_the_seeded_model_is_deterministic():
    a, b = fixture.seeded_model(), fixture.seeded_model()
    for k, v in a.state_dict().items():
        assert torch.equal(v, b.state_dict()[k]), k


def test_the_fixture_is_the_two_phase_architecture(model):
    assert model.two_phase_config == configs.fixture().model_config["two_phase_config"]
    assert len(model.state_dict()) > 100


def test_the_fixture_is_responsive_and_well_conditioned(model):
    x, y = fixture.golden_tensors()
    fixture.assert_well_conditioned(ExportWrapper(model).eval(), model, x, y)


def test_the_default_initialisation_is_input_blind_which_is_why_the_gains_exist():
    """Without the gains a random two-phase stack decodes every row to nearly one value, so a golden test
    could not tell a right wiring from a wrong one."""
    from export_nori15_62m.patches import build_model

    plain = build_model(configs.fixture().model_config, seed=fixture.SEED_WEIGHTS)
    x, y = fixture.golden_tensors()
    problems = fixture.check_well_conditioned(ExportWrapper(plain).eval(), plain, x, y)
    assert problems, "a default-initialised model passed the conditioning guard: the gains are unnecessary"


def test_the_build_is_deterministic_and_has_the_released_layout(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    ha, hb = fixture.build(a), fixture.build(b)
    assert ha == hb, "two builds differ"
    obj = torch.load(str(a / fixture.WEIGHTS), map_location="cpu", weights_only=True)
    assert set(obj) == {"model_config", "model_state_dict", "inference_config"}, "the released file's layout"
    assert "ema_state_dict" not in obj
    assert {t.dtype for t in obj["model_state_dict"].values()} == {torch.float32}
    total = sum((a / n).stat().st_size for n in fixture.FILES)
    assert total < 5 * 1024 * 1024, total
    assert sorted(p.name for p in a.iterdir()) == sorted(fixture.FILES)


def test_the_built_graph_is_weight_free_and_inside_the_mlx_op_set(tmp_path):
    fixture.build(tmp_path)
    proto = onnx.load(str(tmp_path / "graph_nori15_62m_regression.onnx"), load_external_data=False)
    ops = {n.op_type for n in proto.graph.node}
    body = MLX_OPS_HEADER.read_text().split("MlxImplementedOps()", 1)[1].split("};", 1)[0]
    assert ops <= set(re.findall(r'"([A-Za-z0-9_]+)"', body)), sorted(ops)
    assert not (tmp_path / "graph_nori15_62m_regression.onnx.data").exists()


def test_the_manifest_declares_a_regression_only_released_fixture(tmp_path):
    fixture.build(tmp_path)
    m = json.loads((tmp_path / "manifest.json").read_text())
    assert m["id"] == "nori15-62m-fixture" and m["capabilities"] == ["regress"]
    assert m["preprocessing_profile"] == "nori_v15_raw"
    assert m["weights"]["regression"]["repo"] == "local:test/fixtures/nori15_62m"
    entry = m["weights"]["regression"]["files"][0]
    assert hashlib.sha256((tmp_path / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]


def test_the_committed_fixture_is_this_builders_output(tmp_path):
    """The committed bytes are what the builder makes (CI verifies the pinned sha256 and never regenerates;
    this is the check a human runs after touching the builder or the exporter)."""
    hashes = fixture.build(tmp_path)
    for name in fixture.FILES:
        if name != "golden_regression.json":
            assert hashlib.sha256((COMMITTED / name).read_bytes()).hexdigest() == hashes[name], name
    golden = json.loads((COMMITTED / "golden_regression.json").read_text())
    # the answers move in the last float32 digits with the thread count, so they are compared as numbers
    rebuilt = json.loads((tmp_path / "golden_regression.json").read_text())
    assert rebuilt.keys() == golden.keys()
    np.testing.assert_allclose(rebuilt["per_row"]["values"], golden["per_row"]["values"], rtol=0, atol=1e-4)
    assert golden["output_shape"] == [1, fixture.GOLDEN_SHAPE["t"], 1]
    assert len(golden["per_row"]["values"]) == fixture.GOLDEN_SHAPE["t"]
