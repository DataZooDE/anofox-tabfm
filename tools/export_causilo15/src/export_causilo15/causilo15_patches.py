"""Causilo 1.5 -> ONNX: export patches and the wrapper that pins the graph contract.

Graph contract (that of the 1.0 graphs; the split is the LENGTH of y):

    x  [1, T, H] f32   engine-encoded, finite, UN-normalised features (profile causilo_v1_5_raw)
    y  [1, S]    f32   context labels only: class ids, or RAW regression targets
    -> [1, T, C]       classification: 10 class logits; regression: C = 1, a RAW-space estimate, the mean of 999 quantiles.
                       Rows < S are in-context fitted values: the context is presented a second time as queries.

One plain ensemble member, which is upstream's ``mode="light"``: the identity feature view, no sign flips, no class shift.
Its preprocessing is done in the graph: z-score on the context (population std + 1e-6), two-stage 4-sigma bounds, arcsinh
beyond them, and the regression target's StandardScaler and its inverse. The network's ECDF ranks are ``midranks``: ONNX has
no SearchSorted, and comparing every cell with every context row would be quadratic. Not reproduced: upstream orders the
columns canonically (nothing in the network depends on column order), sorts duplicate columns within each query row, and
adds frequency features for categories with more than 50 levels (the engine encodes categories itself).

Upstream has no ``forward``; ``predict`` is ``ModelRunner._predict_direct`` without chunking, caching and autocast, and calls
the modules. Patches, each the same function on the CPU path:

  1. ``QueryScale._length_gain``: ``math.log`` of the symbolic key count specialises the graph.
  2. ``TargetEmbedding.forward``: one-hot by equality; OneHot is not in the MLX interpreter's op table.
  3. ``scaled_attention``: the kernel selection reads tensor sizes; always SDPA.
  4. ``large_residual``: selects a CUDA kernel by element count; always False.
  5. every ``nn.RMSNorm``: decomposed (no RMSNormalization op below opset 23).
"""

from __future__ import annotations

import types

import torch
from torch import nn
from torch.nn import functional as F

from causilo.v1_5.nn import column as _column
from causilo.v1_5.nn import embeddings as _embeddings
from causilo.v1_5.nn import prediction as _prediction
from causilo.v1_5.nn import row as _row
from causilo.v1_5.nn.layers import attention as _attention
from causilo.v1_5.nn.layers import scaling as _scaling
from causilo.v1_5.nn.model import Model
from causilo.v1_5.nn.model_config import ModelConfig


def _length_gain(self, query, key_count):
    log_count = torch.ones(key_count, dtype=torch.float32, device=query.device).sum().log().reshape(1, 1)
    gain = _scaling.bounded_multiplier(self.length(log_count), _scaling.LENGTH_GAIN_LIMIT)
    return gain.view(-1, self.heads, 1, self.head_width)


def _scale_forward(self, query, key_count):
    content = _scaling.bounded_multiplier(self.content(query), _scaling.CONTENT_GAIN_LIMIT)
    return query * (self._length_gain(query, key_count) * content)


def _target_forward(self, targets):
    if self.classes:
        values = (targets.long().unsqueeze(-1) == torch.arange(self.classes, device=targets.device)).float()
    else:
        values = targets.unsqueeze(-1)
    return self.projection(values)


def _scaled_attention(q, k, v, attn_mask=None, *, full_query_count=None):
    return F.scaled_dot_product_attention(q, k, v)


def _never_large(rows, *, extra_elements=0):
    return False


def _head_forward(self, rows):
    return self.output(F.gelu(self.hidden(self.normalize(rows))))


_PATCHES = [
    (_scaling.QueryScale, "_length_gain", _length_gain), (_scaling.QueryScale, "forward", _scale_forward),
    (_embeddings.TargetEmbedding, "forward", _target_forward), (_attention, "scaled_attention", _scaled_attention),
    (_column, "large_residual", _never_large), (_row, "large_residual", _never_large),
    (_prediction.Head, "forward", _head_forward),
]
_SAVED: dict = {}


def apply() -> None:
    if not _SAVED:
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


def _decompose_rms_norms(model):
    def forward(self, value):
        return value * torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight

    for module in model.modules():
        if type(module) is nn.RMSNorm:
            module.forward = types.MethodType(forward, module)
    return model


def midranks(values: torch.Tensor, context_size) -> torch.Tensor:
    """``(#context < v + #context <= v) / (2 S)`` per cell and column: upstream's ``ecdf_ranks`` on finite values.

    ``values`` [1, N, H], the first S rows are the context. Three sorts per column, O(N log N), and no dependence on how a
    backend's sort orders ties: the first sort only yields tie-group ids (equal values share one), the other two sort the
    exact integer keys ``2 * group + flag``, in which the remaining ties are between interchangeable elements."""
    n = values.shape[1]
    is_context = (torch.arange(n, device=values.device) < context_size).to(values.dtype).view(1, n, 1).expand_as(values)
    ordered, order = torch.sort(values, dim=1)
    new_group = torch.cat((torch.zeros_like(ordered[:, :1]), (ordered[:, 1:] != ordered[:, :-1]).to(values.dtype)), dim=1)
    group = torch.zeros_like(values).scatter(1, order, new_group.cumsum(dim=1))

    def count(key):                 # context elements at or before each element in the order of `key`
        _, position = torch.sort(key, dim=1)
        return torch.zeros_like(values).scatter(1, position, is_context.gather(1, position).cumsum(dim=1))

    # Queries first within a tie group: what precedes a query is strictly smaller. Context first: smaller or equal.
    # A context row counts itself (and tied context rows in sort order) here, so its ranks come from its second copy.
    less = count(2 * group + is_context)
    less_equal = count(2 * group + (1 - is_context))
    return (less + less_equal) / (2 * is_context[:, :, :1].sum())


def _asinh(z):
    """For z >= 0; the MLX interpreter has no Asinh."""
    return torch.log(z + torch.sqrt(z * z + 1.0))


def normalise(x, s):
    """Upstream's identity view (``FeatureViews`` with one member) on finite values: statistics from the first s rows."""
    context = x[:, :s]
    n = torch.ones_like(x[:, :s, :1]).sum()
    center = context.mean(dim=1, keepdim=True)
    z = (x - center) / (((context - center) ** 2).mean(dim=1, keepdim=True).sqrt() + 1e-6)
    zc = z[:, :s]
    correction = (n > 1).to(x.dtype)

    def moments(keep):
        count = keep.sum(dim=1, keepdim=True)
        mean = (zc * keep).sum(dim=1, keepdim=True) / count.clamp(min=1.0)
        variance = (((zc - mean) * keep) ** 2).sum(dim=1, keepdim=True) / (count - correction).clamp(min=1.0)
        return mean, variance.sqrt().clamp(min=1e-6)

    mean, std = moments(torch.ones_like(zc))
    mean, std = moments(((zc >= mean - 4 * std) & (zc <= mean + 4 * std)).to(x.dtype))
    lower, upper = mean - 4 * std, mean + 4 * std
    z = torch.where(z < lower, lower - _asinh((lower - z).clamp(min=0.0)), z)
    return torch.where(z > upper, upper + _asinh((z - upper).clamp(min=0.0)), z)


def predict(model, table, ranks, targets):
    """Raw head outputs of the rows AFTER the context. table and ranks [1, S + Q, H], targets [1, S]."""
    s = targets.shape[1]

    def inject(rows, embedded):
        return torch.cat((rows[..., :s, :] + embedded, rows[..., s:, :]), dim=-2)

    embedding = model.feature_embedding
    features = embedding.project_features(table.transpose(1, 2).unsqueeze(-1), ranks.transpose(1, 2).unsqueeze(-1))
    features = inject(features, embedding.target(targets).unsqueeze(1))                    # [1, H, S + Q, W]
    latents = model.row.latents.expand(1, table.shape[1], *model.row.latents.shape)
    for column, row in zip(model.columns.layers, model.row.layers, strict=True):
        latents, rows = row(latents, column(features, s).transpose(1, 2))
        features = rows.transpose(1, 2)
    rows = inject(model.row.pool_latents(latents), model.prediction.target(targets))
    return model.prediction.head(model.prediction(rows, context_rows=s))


class ExportWrapper(nn.Module):
    def __init__(self, model: Model):
        super().__init__()
        self.m = model
        self.regression = not model.config.max_classes

    def forward(self, x, y):
        s = y.shape[1]
        torch._check(s <= x.shape[1])
        z = normalise(x, s)
        table = torch.cat((z[:, :s], z), dim=1)                     # the context, then every row as a query
        query_ranks = midranks(table, s)[:, s:]
        ranks = torch.cat((query_ranks[:, :s], query_ranks), dim=1)
        if not self.regression:
            return predict(self.m, table, ranks, y)
        mean = y.mean(dim=1, keepdim=True)
        std = ((y - mean) ** 2).mean(dim=1, keepdim=True).sqrt()
        std = torch.where(std < 10 * 1.1920929e-07, torch.ones_like(std), std)                # sklearn's constant-target rule
        point = predict(self.m, table, ranks, (y - mean) / std).mean(dim=-1, keepdim=True)
        return point * std.unsqueeze(-1) + mean.unsqueeze(-1)


def build_model(config: dict, seed: int = 0, wake_std: float = 1.0) -> Model:
    """Random-init model at the given dims, no checkpoint bytes. Upstream leaves its latents, frequencies and missing-value
    parameters as ``torch.empty`` (arbitrary memory), so they are filled."""
    apply()
    torch.manual_seed(seed)
    model = Model(ModelConfig(**config))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("latents", "frequencies", "missing")):
                nn.init.normal_(p, std=wake_std)
    return _decompose_rms_norms(model).eval()


def load_real(config: dict, path: str) -> Model:
    from safetensors.torch import load_file

    apply()
    model = Model(ModelConfig(**config))
    model.load_state_dict(load_file(path))
    return _decompose_rms_norms(model).eval()
