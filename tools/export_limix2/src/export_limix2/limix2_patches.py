"""LimiX-2 -> ONNX: export patches and the wrapper that pins the graph contract.

Graph contract (the split is the LENGTH of y, like limix-2m / causilo / inpriora):

    x  [1, T, H] f32   features, finite, NOT normalised (profile limix_v2_raw): the network z-scores them on the context
    y  [1, S]    f32   context labels only: dense class ids, or the RAW regression target
    -> [1, T, C]       classification: C = 10 class logits; regression: C = 1, the mean of the 5,000-bucket distribution in
                       raw target space. Rows < S are in-context fitted values: the context is presented a second time as
                       queries, so they differ from out-of-sample estimates.

The transformer is upstream's, module by module; ``LimiX2Wrapper.forward`` replaces only upstream's ``_encoder`` glue around it,
which reads tensor VALUES (``.any()``, ``.tolist()``), writes in place and branches on H, S and T:

  1. Column embedding. Upstream draws ``torch.randn((groups, 64))`` on EVERY call and projects it, so its answers depend on a
     random stream. The graph carries one fixed draw, ``column_draw()``: upstream's own with a generator seeded 0, for up to
     ``MAX_GROUPS`` groups of two features. It is generated, not a weight, and stays inline in the graph.
  2. Features: the z-score (context mean and ddof-1 std, clip at 100) and the ``sqrt(2 / used)`` scale of a pair with a
     constant member. H is padded to even with one zero column, without a branch.
  3. Missing cells have their own embedding upstream. The engine mean-imputes before the graph, so it is not exported.
  4. Labels: upstream ranks the labels among the context's distinct ones; the engine's ids are dense, where that is the identity.
  5. Regression target: upstream's predictor z-scores it (ddof 1) outside the network; the wrapper does, and inverts it.

Module patches, each the same function on this path: RMS norms decomposed (no RMSNormalization op below opset 23),
ReLU as clamp,
``SoftmaxScalingMLP``'s ``torch.tensor(n)`` of a symbolic length, and the batch-splitting decorators switched off.
"""

from __future__ import annotations

import copy
import math
import types

import torch
from torch import nn
from torch.nn import functional as F

from ldm_limix.model.v2_0 import autobatch as _autobatch
from ldm_limix.model.v2_0 import decoupled_structural_task_attention as _dsti
from ldm_limix.model.v2_0 import layer as _layer
from ldm_limix.model.v2_0 import softmax_scaling_mlp as _scaling
from ldm_limix.model.v2_0.loading import build_model as _upstream_build
from ldm_limix.model.v2_0.operators.rmsnorm import TritonQKNorm, TritonRMSNorm

MAX_GROUPS = 256
_SAVED: dict = {}


def column_draw(width: int, groups: int = MAX_GROUPS) -> torch.Tensor:
    """What upstream's ``add_embeddings`` draws from a generator seeded 0: the first G rows are its draw for G groups."""
    return torch.randn((groups, width), generator=torch.Generator().manual_seed(0))


def _rms_norm(value, weight, eps):
    out = value * torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + eps)
    return out if weight is None else out * weight


def _norm_forward(self, input, output=None):
    return _rms_norm(input, self.weight, self.eps)


def _run_qk_norm(norm, value):
    return _rms_norm(value, norm.weight, norm.eps)


def _scale_queries(self, q_BSHD, n):
    log_n = torch.ones(n, device=q_BSHD.device, dtype=torch.float32).sum().log()
    slope = _scaling._soft_clamp_range(self.scale_linear.weight, self.temp_lower_bound, self.temp_upper_bound)[:, 0]
    return q_BSHD * ((slope * log_n + 1.0) * self._clamped_direction(self.scale_linear.bias)).reshape(1, 1, -1, 1)


def _relu(self, input):
    return torch.clamp(input, min=0.0)


def _sdpa(self, q, k, v, **kwargs):
    return F.scaled_dot_product_attention(q, k, v)


_PATCHES = [
    (TritonRMSNorm, "forward", _norm_forward), (TritonQKNorm, "forward", _norm_forward),
    (_layer.AttentionQKScalingMixin, "_run_qk_norm", staticmethod(_run_qk_norm)),
    (_dsti.DecoupledStructuralTaskAttention, "_run_qk_norm", staticmethod(_run_qk_norm)),
    (_dsti.DecoupledStructuralTaskAttention, "_sdpa_attn_func_wrapper", _sdpa),
    (_scaling.SoftmaxScalingMLP, "forward", _scale_queries), (_autobatch.AutobatchConfig, "ENABLE_AUTOBATCH", False),
]


def apply() -> None:
    """Install the export patches (idempotent, process-global)."""
    if _SAVED:
        return
    for owner, name, fn in _PATCHES:
        _SAVED[(owner, name)] = vars(owner)[name]
        setattr(owner, name, fn)


class unpatched:
    """Run upstream's own functions inside the block (the parity tests compare against them)."""

    def __enter__(self):
        apply()
        for (owner, name), fn in _SAVED.items():
            setattr(owner, name, fn)

    def __exit__(self, *exc):
        for owner, name, fn in _PATCHES:
            setattr(owner, name, fn)
        return False


def normalise(x: torch.Tensor, s) -> torch.Tensor:
    """x [1, T, H] -> [1, T, ceil(H / 2), 2]: upstream's ``x_preprocess`` on finite cells, context = the first s rows."""
    t, h = x.shape[1], x.shape[2]
    groups = (h + 1) // 2
    x = torch.cat((x, torch.zeros_like(x[..., :1])), dim=-1)[..., :2 * groups]
    context = x[:, :s]
    n = torch.ones_like(context[:, :, :1]).sum()
    mean = context.mean(dim=1, keepdim=True)
    std = (((context - mean) ** 2).sum(dim=1, keepdim=True) / (n - 1).clamp(min=1.0)).sqrt() + 1e-20
    std = torch.where(n < 1.5, torch.ones_like(std), std)                                    # upstream: one context row -> 1
    z = ((x - mean) / std).clamp(-100.0, 100.0).reshape(1, t, groups, 2)
    varies = (z[:, :s] != z[:, :1]).to(z.dtype).amax(dim=1, keepdim=True)
    return z * torch.sqrt(2.0 / varies.sum(dim=-1, keepdim=True).clamp(min=1.0))


class LimiX2Wrapper(nn.Module):
    def __init__(self, model, regression: bool):
        super().__init__()
        self.m = model
        self.regression = regression
        self.register_buffer("column_draw", column_draw(model.embed_dim // 4), persistent=False)
        # mean of a half-normal tail of a given width with half its mass inside (the two outer buckets)
        self.tail = math.sqrt(2 / math.pi) / float(torch.distributions.HalfNormal(torch.tensor(1.0)).icdf(torch.tensor(0.5)))

    def bucket_mean(self, logits):
        b = self.m._reg_borders
        middle = (b[1:-2] + b[2:-1]) / 2
        centers = torch.cat((b[1:2] - self.tail * (b[1:2] - b[:1]), middle, b[-2:-1] + self.tail * (b[-1:] - b[-2:-1])))
        return torch.softmax(logits, dim=-1) @ centers.unsqueeze(-1)

    def features(self, z):
        encoder = self.m.encoder_x[0]
        cells = encoder.numeric_mlp(z.unsqueeze(-1))                                          # [1, N, G, 2, E]
        columns = self.m.feature_positional_embedding(self.column_draw[:z.shape[2]])
        return encoder.fusion_network(cells.flatten(3)) + columns

    def labels(self, y, rows):
        """[1, S] context labels -> [1, N, 4, E]; the N - S query rows get the model's own 'unknown label' vector."""
        if self.regression:
            encoder = self.m.reg_y_encoder[0]
            known, unknown = encoder.numeric_encoder(y.unsqueeze(-1)), encoder.none_embedding.weight
        else:
            encoder = self.m.cls_y_encoder[2]
            known, unknown = encoder.y_embedding(y.to(torch.int64)), encoder.y_mask.weight
        tokens = torch.cat((known, unknown.unsqueeze(0).expand(1, rows, -1)), dim=1).unflatten(-1, (self.m.y_token_k, -1))
        return tokens + self.m.add_task_info.token_type_embedding.weight[1 if self.regression else 0]

    def forward(self, x, y):
        s, t = y.shape[1], x.shape[1]
        torch._check(s <= t)
        if self.regression:
            mean = y.mean(dim=1, keepdim=True)
            n = torch.ones_like(y).sum()
            std = (((y - mean) ** 2).sum(dim=1, keepdim=True) / (n - 1).clamp(min=1.0)).sqrt()
            std = torch.where(std < 1e-12, torch.ones_like(std), std)
            y = (y - mean) / std
        z = normalise(x, s)
        state = torch.cat((self.features(torch.cat((z[:, :s], z), dim=1)), self.labels(y, t)), dim=2)
        for block in self.m.transformer_encoder.layers:
            state = block(state, eval_pos=s, feature_mask=None)[0]
        k = self.m.y_token_k
        if self.regression:
            out = self.m.reg_y_encoder_out_norm(state[:, s:, -k:]).flatten(2)
            return self.bucket_mean(self.m.reg_y_decoder(self.m.reg_post_adapter(out))) * std.unsqueeze(-1) + mean.unsqueeze(-1)
        out = self.m.cls_y_encoder_out_norm(state[:, s:, -k:]).flatten(2)
        return self.m.cls_y_decoder(self.m.cls_post_adapter(out))


def _clamp_relus(model):
    """``Relu`` is not in the MLX interpreter's op table; clamp(min=0) is the same function. Per instance, never on nn.ReLU."""
    for module in model.modules():
        if type(module) is nn.ReLU:
            module.forward = types.MethodType(_relu, module)
    return model


def build_model(config: dict, seed: int = 0):
    """Random-init model at the given dims, no checkpoint bytes. The bucket borders are placeholders upstream (the checkpoint
    fills them), so they get a strictly increasing, uneven grid."""
    apply()
    torch.manual_seed(seed)
    model = _upstream_build(copy.deepcopy(config))
    with torch.no_grad():
        u = torch.linspace(-1, 1, model.num_buckets + 1)
        model._reg_borders.copy_(4 * u + 2 * u ** 3)
        model.reg_log_widths.copy_((model._reg_borders[1:] - model._reg_borders[:-1]).log())
    return _clamp_relus(model).eval()


def load_real(config: dict, path: str):
    apply()
    model = _upstream_build(copy.deepcopy(config))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True, mmap=True)["state_dict"], assign=True)
    return _clamp_relus(model).eval()
