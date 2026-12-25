"""Export configurations: ``fixture`` (tiny) and ``real`` (the released Nori 1.5 62M architecture).

``_REAL_CONFIG`` is transcribed from ``Synthefy/Nori-1-5 :: nori.pt["model_config"]`` at revision 91af7346 (run
v11.8.4, 454 tensors, 62,575,969 params). The graph is weight-free, so ``real`` builds it with RANDOM weights at those
dims. Three entries differ from the file:

* ``mask_prediction`` is False, as upstream's ``load_model`` forces it for inference;
* ``regression_quantiles`` is generated (the real-weight test proves it equal to the file's 999 levels);
* ``prompt_quantile_ple_tie_code`` is ``"ramp"``, the file says ``"random"``. A DELIBERATE deviation: "random" places a
  value that sits on a tied quantile block at a pseudo-random position hashed from the row, ``frac(row * 104729 * ...)``
  over ``frac(value * 7919 * ...)``. That amplifies the last bit of a standardised float32 value by about 1e9, so two
  backends (or two builds) that round differently get unrelated codes for every binary, integer or zero-inflated
  column. "ramp" is, in upstream's words, "this code's expectation over u", it is what nori-1-5 uses, and it is stable.
  Accuracy is the same: docs/REAL_MODELS.md has the paired comparison.
"""

from __future__ import annotations

import copy
import dataclasses

OPSET = 18
_K = 999


def _grid(k: int) -> list:
    return [(i + 1) / (k + 1) for i in range(k)]


_REAL_CONFIG = {
    "preprocess_config_x": {
        "num_features": 3, "nan_handling_enabled": True, "normalize_on_train_only": True,
        "normalize_x": True, "remove_outliers": False, "normalize_by_used_features": True,
        "prompt_quantile_ple_bins": 64,
    },
    "encoder_config_x": {
        "num_features": 3, "embedding_size": 128, "mask_embedding_size": 128, "encoder_use_bias": True,
        "numeric_embed_type": "RBF",
        "RBF_config": {
            "token_embed_dim": 16, "n_kernels": 64, "sigma": 0.5, "use_learn_sigma": False,
            "use_learn_embeddings": False, "use_original_features": False,
            "compute_dtype": "float64", "input_transform": "scientific", "use_raw_input_residual": False,
        },
        "prompt_quantile_ple_bins": 64, "prompt_quantile_ple_tie_code": "ramp",
    },
    "encoder_config_y": {"num_inputs": 1, "embedding_size": 128, "nan_handling_y_encoder": True},
    "decoder_config": {"num_reg_quantiles": _K, "regression_loss": "pinball", "regression_quantiles": _grid(_K)},
    "feature_positional_embedding_type": "none",
    "nlayers": 6, "nhead": 4, "embed_dim": 128, "hid_dim": 384, "features_per_group": 3,
    "feature_group_circular": True, "dropout": 0, "pre_norm": True, "activation": "swiglu",
    "recompute_attn": False, "layer_arch": "smf", "self_share_all_kv_heads": False,
    "cross_share_all_kv_heads": False, "seq_attn_isolated": True, "seq_attn_serial": False,
    "mask_prediction": False,
    "use_qassmax": True, "use_target_aware_embedding": True, "use_column_specific_y_aware": True,
    "omit_feature_decoder": True, "feature_positional_embedding_num_slots": 1000,
    "use_column_deepset": False, "column_deepset_hidden_dim": None,
    "two_phase_config": {
        "target_tokens": 4, "row_layers": 16, "row_heads": 8, "row_hidden_dim": 1536,
        "column_attention": "induced_v3", "column_inducing_points": 512,
        "feature_attention": "persistent_latents", "row_readback_period": 4,
        "attention_policy": {
            "qk_normalization": "renormalize", "context_label_scale": "fixed", "reference_keys": 512,
            "head_log_scale": True, "qass_mode": "within_row_gate",
        },
    },
    "norm_type": "rmsnorm", "deepnorm_alpha": 0.408248290463863,
    "use_prompt_quantile_ple": True, "prompt_quantile_ple_bins": 64,
    "use_conditional_landmarks": False, "conditional_landmark_embedding_dim": 32,
    "conditional_landmark_bins": 8, "conditional_landmark_shrinkage": 4.0,
    "conditional_landmark_dropout": 0.0,
    "qass_mode": "log_only", "use_logn_attention": False, "use_learnable_attn_temperature": False,
    "attn_n_ref": 1024.0,
}


def _fixture_config() -> dict:
    """Tiny CI-fixture dims, every structural flag as released (two row layers, the second reads the cells back)."""
    cfg = copy.deepcopy(_REAL_CONFIG)
    cfg["preprocess_config_x"]["prompt_quantile_ple_bins"] = 8
    cfg["encoder_config_x"].update(prompt_quantile_ple_bins=8, embedding_size=24, mask_embedding_size=24)
    cfg["encoder_config_x"]["RBF_config"].update(n_kernels=8, token_embed_dim=8)
    cfg["encoder_config_y"]["embedding_size"] = 24
    cfg["decoder_config"] = {"num_reg_quantiles": 19, "regression_loss": "pinball", "regression_quantiles": _grid(19)}
    cfg.update(prompt_quantile_ple_bins=8, nlayers=2, nhead=2, embed_dim=24, hid_dim=48)
    cfg["two_phase_config"].update(row_layers=2, row_heads=2, row_hidden_dim=96, row_readback_period=2,
                                   column_inducing_points=6)
    return cfg


def assert_shipped_path(cfg: dict) -> None:
    """Fail loudly if the config leaves the traced path."""
    if cfg.get("mask_prediction"):
        raise ValueError("mask_prediction=True returns the imputation dict, not the quantile bank")
    if cfg.get("task_type", "reg") != "reg":
        raise ValueError("Nori is regression-only")
    if cfg.get("feature_positional_embedding_type") != "none":
        raise ValueError("only feature_positional_embedding_type='none' is deterministic")
    if not cfg.get("feature_group_circular"):
        raise ValueError("only circular feature groups are traced (patches.py, patch 1)")
    if cfg["encoder_config_x"].get("prompt_quantile_ple_tie_code") != "ramp":
        raise ValueError("prompt_quantile_ple_tie_code must be 'ramp': the 'random' hash is not reproducible across "
                         "backends (see the module docstring)")
    two = cfg.get("two_phase_config") or {}
    if two.get("feature_attention") != "persistent_latents" or two.get("column_attention") != "induced_v3":
        raise ValueError("only the induced_v3 / persistent_latents encoder is traced; Nori 1.5 21M is tools/export_nori")
    if (two.get("attention_policy") or {}).get("context_label_scale") != "fixed":
        raise ValueError("only attention_policy context_label_scale='fixed' is traced (patches.py, patch 7)")
    dec = cfg["decoder_config"]
    k = int(dec.get("num_reg_quantiles", 1))
    if k < 2 or dec.get("regression_loss") != "pinball" or dec.get("regression_quantiles") != _grid(k):
        raise ValueError("the in-graph point estimate assumes a pinball head on the evenly spaced grid "
                         "tau_k = (k + 1) / (K + 1)")


@dataclasses.dataclass(frozen=True)
class ExportConfig:
    name: str
    model_config: dict
    dim_rows: tuple
    dim_train: tuple
    dim_features: tuple
    example: tuple           # (T, H, S) export example; parity shapes must differ
    parity_shapes: tuple     # ((T, H, S), ...)


def fixture() -> ExportConfig:
    cfg = _fixture_config()
    assert_shipped_path(cfg)
    return ExportConfig("fixture", cfg, ("rows", 4, 4096), ("train", 2, 4096), ("features", 1, 64),
                        example=(20, 6, 12), parity_shapes=((40, 7, 30), (9, 1, 5), (12, 2, 6)))


def real() -> ExportConfig:
    cfg = copy.deepcopy(_REAL_CONFIG)
    assert_shipped_path(cfg)
    return ExportConfig("real", cfg, ("rows", 4, 100_000), ("train", 2, 100_000), ("features", 1, 512),
                        example=(20, 8, 12), parity_shapes=((16, 3, 10), (60, 20, 40)))


def get(name: str) -> ExportConfig:
    return {"fixture": fixture, "real": real}[name]()
