"""Inpriora -> ONNX: export patches and the wrapper that pins the graph contract.

Graph contract (the split is the LENGTH of y, like nori / causilo / tabicl-v2):

    x  [1, T, H] f32   ENGINE-STANDARDISED features (profile inpriora_v1_minimal)
    y  [1, S]    f32   context labels only: class ids, or the engine-standardised regression target
    -> [1, T, C]       classification: C = 10 class logits; regression: C = 1, the mean of the bucket distribution in
                       the standardised target space (the engine inverts it). Rows < S are in-context fitted values: the
                       context is presented a second time as queries, so they differ from out-of-sample estimates.

Preprocessing. Upstream's plain ensemble member (``norm_methods=["none"]``, no shuffles, no target transform) drops
constant columns, z-scores, clips to +-100 and applies the two-stage 4-sigma log1p soft clip: the engine's standardising
profile. Upstream also feeds every cell's MIDRANK within its context column, computed outside the network on the raw
values; every step above is monotone, so the ranks of the standardised values are the same and are computed in the graph.

Upstream's ``forward`` is called as it is, with these replacements (each the same function on this path):

  1. ``ops.rms_norm``: decomposed (no RMSNormalization op below opset 23), without the triton kernel.
  2. ``ops._sdpa``: upstream picks one of three kernels by tensor length and chunks big batches; always one SDPA.
  3. ``scaling._log_length``: ``math.log`` of the symbolic key count specialises the graph; ``log(sum(ones))`` does not.
  4. ``FrequencyBank._summarize``: a Python loop over 1024-row chunks of the context; one pass.
  5. ``GroupWindows.split``: pad width and window count are Python branches on H; two pad columns and a gather.
  6. ``ColumnStage._label_views`` / ``predict_standard``'s class count: read label VALUES (``.item()``); at most 10 classes
     is the exported path (the engine's class ceiling), so there is one view and every class logit is returned.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from inpriora.core import embedding as _embedding
from inpriora.core import normalize as _normalize
from inpriora.core import ops as _ops
from inpriora.core import scaling as _scaling
from inpriora.core import stages as _stages
from inpriora.core.model import InprioraModel

_SAVED: dict = {}


def _rms_norm(value, weight=None, eps=1e-6):
    out = value * torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + eps)
    return out if weight is None else out * weight


def _sdpa(query, key, value):
    return F.scaled_dot_product_attention(query, key, value)


def _log_length(n, device, dtype):
    return torch.ones(n, device=device, dtype=torch.float32).sum().log().to(dtype)


def _summarize(self, context):
    values = context.transpose(1, 2).float()
    valid = ~values.isnan()
    features = _embedding._waveforms(values.masked_fill(~valid, 0.0), self.descriptor_frequencies.float())
    return features.masked_fill(~valid.unsqueeze(-1), 0.0).sum(dim=-2), valid.sum(dim=-1)


def _split(values, padding=0.0):
    # upstream: groups = max(1, H // 2) windows of 3 with stride 2, padded on the right just enough (at most 2 columns)
    width = values.shape[-1]
    groups = torch.sym_max(1, width // 2)
    pad = torch.full_like(values[..., :1], padding)
    padded = torch.cat((values, pad, pad), dim=-1)
    index = 2 * torch.arange(groups, device=values.device).unsqueeze(-1) + torch.arange(3, device=values.device)
    return padded.index_select(-1, index.reshape(-1)).unflatten(-1, (-1, 3))


def _group_mask(values):
    return _split(torch.ones(1, values.shape[-1], device=values.device)).gt(0.5)


def _label_views(self, labels):
    return [labels]


def _predict_standard(self, representations, labels, return_probs=False, temperature=1.0, n_classes=None):
    context_size = labels.shape[1]
    output = self.stack(self._add_labels(representations, labels), context_size)
    return self.head(self.boundary_norm(output[:, context_size:]))


_PATCHES = [
    (_ops, "rms_norm", _rms_norm), (_normalize, "rms_norm", _rms_norm), (_ops, "_sdpa", _sdpa),
    (_scaling, "_log_length", _log_length), (_embedding.FrequencyBank, "_summarize", _summarize),
    (_embedding.GroupWindows, "split", staticmethod(_split)), (_embedding.GroupWindows, "mask", staticmethod(_group_mask)),
    (_stages.ColumnStage, "_label_views", _label_views), (_stages.ICLStage, "predict_standard", _predict_standard),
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


def midranks(values: torch.Tensor, context_size) -> torch.Tensor:
    """``(#context < v + #context <= v) / (2 S)`` per cell and column: upstream's ``RankReference`` on finite values.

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


class ExportWrapper(nn.Module):
    def __init__(self, model: InprioraModel):
        super().__init__()
        self.m = model
        self.regression = model.model_type == "regressor"
        # mean of a half-normal tail of a given width with half its mass inside (BucketDistribution's outer buckets)
        self.tail = math.sqrt(2 / math.pi) / float(torch.distributions.HalfNormal(torch.tensor(1.0)).icdf(torch.tensor(0.5)))

    def bucket_mean(self, logits):
        b = self.m.bucket_distribution.borders
        middle = (b[1:-2] + b[2:-1]) / 2
        centers = torch.cat((b[1:2] - self.tail * (b[1:2] - b[:1]), middle, b[-2:-1] + self.tail * (b[-1:] - b[-2:-1])))
        return torch.softmax(logits.float(), dim=-1) @ centers.unsqueeze(-1)

    def forward(self, x, y):
        s = y.shape[1]
        torch._check(s <= x.shape[1])
        table = torch.cat((x[:, :s], x), dim=1)                     # the context, then every row as a query
        query_ranks = midranks(table, s)[:, s:]                     # rows of x; a context row's rank is its second copy's
        ranks = torch.cat((query_ranks[:, :s], query_ranks), dim=1)
        logits = self.m(table, y, ranks=ranks, n_classes=1)
        return self.bucket_mean(logits) if self.regression else logits


def build_model(config: dict, seed: int = 0, wake_std: float = 0.05) -> InprioraModel:
    """Random-init model at the given dims (no checkpoint bytes). Upstream zero-initialises several projections, which
    would make a random model blind to defects behind them, so they are woken."""
    apply()
    torch.manual_seed(seed)
    model = InprioraModel(dict(config))
    with torch.no_grad():
        for p in model.parameters():
            if torch.count_nonzero(p) == 0:
                nn.init.normal_(p, std=wake_std)
    return model.eval()


def load_real(config: dict, path: str) -> InprioraModel:
    from safetensors.torch import load_file

    apply()
    model = InprioraModel(dict(config))
    model.load_state_dict(load_file(path))
    return model.eval()
