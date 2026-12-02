"""``real`` is the ``config`` block of stable-ai/LimiX-2-1016 @ 276f3d32 without its initialisation seeds (the real-weight test
compares them); ``fixture`` shrinks the widths, the depth and the heads and changes nothing structural (upstream hard-codes the 10- and
5,000-wide heads). One model serves both
tasks, as in the checkpoint."""

from __future__ import annotations

import copy
from dataclasses import dataclass

REVISION = "276f3d3266d2c7b360ddecb04ada1552c6f15b4e"
CODE_COMMIT = "2fb28fb727859f3f3e558e6632c068491e9097b8"

_REAL = {
    "preprocess_config_x": {"num_features": 2, "nan_handling_enabled": True, "normalize_on_train_only": True, "normalize_x": True,
                            "remove_outliers": False, "normalize_by_used_features": True},
    "encoder_config_x": {"num_features": 2, "embedding_size": 256, "mask_embedding_size": 192, "encoder_use_bias": True,
                         "feature_embedding_type": "mask_embedding", "numeric_embed_type": "linear",
                         "use_feature_group_encoder": True, "feature_group_encoder_hidden_dim": 192,
                         "feature_fusion_network_type": "original", "use_feature_mask_indicator": False,
                         "mask_indicator_embed_dim": 192, "emb_mlp_hidden_dim_ratio": 0.5,
                         "mask_token_emb_type": "uniform_mask_emb_type"},
    "encoder_config_y": {"num_inputs": 1, "embedding_size": 256, "nan_handling_y_encoder": True, "max_num_classes": 10,
                         "yemb_freeze_type": None, "cls_y_encoder_type": "emby_embedding", "y_encoder_type": "none_embedding",
                         "reg_y_numeric_embed_type": "MLP_GELU_postnorm", "cls_emb_learning_scalar": False,
                         "cls_y_numeric_embed_type": "linear", "emb_mlp_hidden_dim_ratio": 0.5, "mask_indicator_embed_dim": 192,
                         "reg_y_mask_indicator_type": "linear", "mask_token_emb_type": "uniform_mask_emb_type",
                         "cls_random_mapping": False, "num_features": 2},
    "decoder_config": {"num_classes": 10},
    "feature_positional_embedding_type": "subspace", "nlayers": 24, "nhead": 8, "embed_dim": 256, "hid_dim": 1024,
    "tf_mlp_layer_type": "gated", "tf_mlp_activation_fuction": "silu", "use_gated_norm": False, "tf_mlp_use_bias": True,
    "tf_attention_layer_type": "bert", "tf_attention_use_bias": True, "tf_norm_type": "rmsnorm", "rmsnorm_impl": "triton",
    "tf_layer_norm_use_elementwise_affine": False, "enable_mask_feature_pred": True, "features_per_group": 2,
    "pre_norm": False, "all_norm": True, "activation": "gelu", "layer_recompute": True,
    "use_separate_attention": True, "separate_attn_kv_combined": False, "sample_attention_cls_token_merge": "reshape",
    "scale_y_sample_attention_heads": True, "cls_sample_attention_num_heads": 0, "cls_only_sample_attention_num_heads": 0,
    "feature_attention_cls_token_merge": "none", "num_cls_tokens": 4, "cls_only_start_layer": -1,
    "seq_att_use_softmax_scaling_mlp_for_q": True, "seq_att_use_q_norm": True,
    "sa_temp_upper_bound": 0.5, "sa_temp_lower_bound": 0.0, "sa_scale_base_bound": 5.0,
    "self_share_all_kv_heads": False, "cross_share_all_kv_heads": True, "seq_attn_isolated": False, "seq_attn_serial": False,
    "num_buckets": 5000, "flash_attention_precision": "inherit",
    "use_feature_post_adapter": True, "feature_post_adapter_pattern": "linear-64_GELU_linear-256",
    "use_cls_post_adapter": True, "cls_post_adapter_pattern": "linear-64_GELU_linear-256",
    "use_reg_post_adapter": True, "reg_post_adapter_pattern": "linear-128_GELU_linear-256",
    "decoder_hidden_dim": 1024, "cls_y_decoder_type": "Free_MLP",
    "cls_y_decoder_mlp_pattern": "linear-1024_GELU_linear-1024_GELU_linear-10", "reg_y_decoder_type": "Free_MLP",
    "reg_y_decoder_mlp_pattern": "linear-1024_GELU_linear-5000", "feature_mse_decoder_type": "MLP_GELU_innernorm",
    "feature_attention_pipeline": "decoupled", "decoupled_attn_kv_combined": False, "dsti_relation_dim": 0, "dsti_value_dim": 0,
    "dsti_num_heads": 0, "dsti_feature_interaction_mode": "sample_split", "dsti_y_token_aggregation": "concat_linear",
    "dsti_dropout": -1.0, "dsti_use_qk_norm": True, "dsti_qk_norm_eps": 1e-5, "dsti_qk_norm_elementwise_affine": True,
    "dsti_use_softmax_scaling_mlp": True, "dsti_softmax_scaling_temp_upper_bound": 0.4,
    "dsti_softmax_scaling_temp_lower_bound": 0.0, "dsti_softmax_scaling_base_bound": 1.0, "dsti_attention_backend": "auto",
    "separate_x_y_ffn": True, "feature_emb_layer": 5, "reg_y_emb_layer": 23, "cls_y_emb_layer": 23,
    "encoder_out_norm_use_affine": False, "add_task_type": True, "tf_mlp_hidden_size_ratio": 2.672,
    "tf_mlp_hidden_size_2_even": True, "tf_mlp_y_hidden_size_ratio": None, "induce_use_qk_norm": True, "induce_qk_norm_eps": 1e-5,
    "induce_qk_norm_elementwise_affine": True, "induce_use_softmax_scaling_mlp": True,
    "induce_softmax_scaling_temp_upper_bound": 0.5, "induce_softmax_scaling_temp_lower_bound": 0.0,
    "induce_softmax_scaling_base_bound": 5.0,
}


def _with_layers(cfg: dict) -> dict:
    shared = {"nhead": cfg["nhead"], "nhid_factor": 4, "arch": "smf", "activation": "gelu", "dropout": 0.0, "pre_norm": False,
              "all_norm": True}
    cfg["model_structure_config"] = {
        "global_defaults": dict(shared), "emsize": cfg["embed_dim"], "nlayers": cfg["nlayers"],
        "layers": [{"layer_idx": i, "emsize": cfg["embed_dim"], "hid_dim": cfg["hid_dim"], **shared} for i in range(cfg["nlayers"])]}
    return cfg


def _fixture() -> dict:
    cfg = copy.deepcopy(_REAL)
    cfg["encoder_config_x"]["embedding_size"] = cfg["encoder_config_y"]["embedding_size"] = 16
    cfg.update(nlayers=2, nhead=2, embed_dim=16, hid_dim=64, decoder_hidden_dim=16, feature_emb_layer=0,
               reg_y_emb_layer=1, cls_y_emb_layer=1, tf_mlp_hidden_size_ratio=2.0,
               feature_post_adapter_pattern="linear-4_GELU_linear-16", cls_post_adapter_pattern="linear-4_GELU_linear-16",
               reg_post_adapter_pattern="linear-4_GELU_linear-16",
               cls_y_decoder_mlp_pattern="linear-2_GELU_linear-2_GELU_linear-10", reg_y_decoder_mlp_pattern="linear-2_GELU_linear-5000")
    return cfg


@dataclass(frozen=True)
class ExportConfig:
    name: str
    task: str
    model: dict
    classes: int                                       # 0 for regression
    example: tuple = (24, 7, 15)                       # (T, H, S) for tracing
    # all different from `example`: odd / even H, H = 1 and 2, S close to T
    parity_shapes: tuple = ((40, 10, 25), (33, 5, 20), (17, 1, 9), (12, 2, 11), (30, 3, 2))


def get(name: str, task: str) -> ExportConfig:
    model = _with_layers({"real": lambda: copy.deepcopy(_REAL), "fixture": _fixture}[name]())
    return ExportConfig(name, task, model, model["decoder_config"]["num_classes"] if task == "classification" else 0)
