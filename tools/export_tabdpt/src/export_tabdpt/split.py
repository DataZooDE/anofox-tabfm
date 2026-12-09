"""Support statistics and per-layer KV, with the original checkpoint names."""
import json
import math
from pathlib import Path
import torch
import torch.nn.functional as F
from tabdpt.utils import maskmean, maskstd
from .tabdpt_patches import ExportWrapper, apply, y_embedding


def bounds(x, sigma):
    mask = ~torch.isnan(x)
    mean = maskmean(x, mask, dim=0)
    cutoff = sigma * maskstd(x, mask, dim=0)
    mask = mask & (cutoff >= torch.abs(x - mean))
    cutoff = sigma * maskstd(x, mask, dim=0)
    return mean - cutoff, mean + cutoff


def attend(layer, x, k, v):
    b, n, _ = x.shape
    q = layer.q_proj(layer.attn_norm(x))
    gate = torch.sigmoid(layer.q_gate(q))
    q = layer.q_norm(q.view(b, n, layer.num_heads, layer.head_dim).transpose(1, 2))
    beta = layer.get_scale_param(k.shape[2], device=q.device, dtype=q.dtype)
    a = F.scaled_dot_product_attention(q * beta, k, v,
                                      scale=1.0 / math.sqrt(layer.head_dim)).transpose(1, 2)
    a = layer.out_proj((a * gate.unsqueeze(-1)).reshape(b, n, -1))
    return x + (a + layer.ff(layer.ff_norm(x + a)))


class Base(ExportWrapper):
    def __init__(self, model, task):
        super().__init__(model, task, model.num_features, model.n_out,
                         model.regression_bin_min, model.regression_bin_max,
                         model.regression_bin_count)

    def decode(self, x, mean, std):
        out = self.m.head(x.float())
        if self.task == 'classification':
            return out[..., :self.n_out]
        weights = torch.softmax(out[..., self.n_out:].float(), dim=-1)
        point = (weights * self.bin_centres).sum(-1, keepdim=True)
        return point * std.unsqueeze(-1) + mean.unsqueeze(-1)


class Prepare(Base):
    def forward(self, x, y):
        x = F.pad(x, (0, self.num_features - x.shape[2])).transpose(0, 1)
        lo1, hi1 = bounds(x, self.m.clip_sigma)
        x = torch.clamp(x, lo1, hi1)
        mask = ~torch.isnan(x)
        mean = maskmean(x, mask, dim=0)
        std = maskstd(x, mask, dim=0) + 1e-6
        x = (x - mean) / std
        lo2, hi2 = bounds(x, self.m.clip_sigma)
        x = torch.nan_to_num(torch.clamp(x, lo2, hi2), nan=0., posinf=0., neginf=0.)
        src = self.m.enc_norm(self.m.encoder(x)).transpose(0, 1)
        nt = self.m.n_thinking_rows
        if nt:
            src = torch.cat((self.m.thinking_embed.unsqueeze(0), src), dim=1)
        ym = y.mean(1, keepdim=True)
        ys = y.std(1, keepdim=True) + 1e-6
        yy = y if self.task == 'classification' else (y - ym) / ys
        state = [lo1, hi1, mean, std, lo2, hi2]
        if self.task == 'regression':
            state += [ym, ys]
        for i, layer in enumerate(self.m.transformer_encoder):
            h = layer.attn_norm(src)
            ye = y_embedding(self.m, i, yy.transpose(0, 1), self.task == 'classification').transpose(0, 1)
            if nt:
                ye = torch.cat((ye.new_zeros(1, nt, ye.shape[-1]), ye), dim=1)
            k = layer.k_norm(layer.k_proj(h).view(1, src.shape[1], layer.num_heads, layer.head_dim).transpose(1, 2))
            v = layer.v_proj(torch.cat((h, ye), dim=-1)).view(1, src.shape[1], layer.num_heads, layer.head_dim).transpose(1, 2)
            state += [k, v]
            src = attend(layer, src, k, v)
        return (*state, self.decode(src[:, nt:], ym, ys))


class Query(Base):
    def forward(self, x, state):
        lo1, hi1, mean, std, lo2, hi2 = state[:6]
        x = F.pad(x, (0, self.num_features - x.shape[2])).transpose(0, 1)
        x = (torch.clamp(x, lo1, hi1) - mean) / std
        x = torch.nan_to_num(torch.clamp(x, lo2, hi2), nan=0., posinf=0., neginf=0.)
        src = self.m.enc_norm(self.m.encoder(x)).transpose(0, 1)
        offset = 8 if self.task == 'regression' else 6
        for i, layer in enumerate(self.m.transformer_encoder):
            src = attend(layer, src, state[offset+2*i], state[offset+2*i+1])
        ym, ys = state[6:8] if self.task == 'regression' else (None, None)
        return self.decode(src, ym, ys)


def export_pair(model, cfg, out, task, slug, exporter):
    apply()
    p, q = Prepare(model, task).eval(), Query(model, task).eval()
    t, h, s = cfg.example
    x, xq = torch.randn(1, s, h), torch.randn(1, t-s, h)
    y = torch.randint(0, cfg.max_classes, (1, s)).float()
    S = torch.export.Dim('support', min=2, max=100000)
    Q = torch.export.Dim('query', min=2, max=100000)
    H = torch.export.Dim('features', min=2, max=model.num_features)
    N = torch.export.Dim('cached_rows', min=2+model.n_thinking_rows, max=100000+model.n_thinking_rows)
    names = ['clip1_min', 'clip1_max', 'feature_mean', 'feature_std', 'clip2_min', 'clip2_max']
    if task == 'regression':
        names += ['target_mean', 'target_std']
    dims = [None] * len(names)
    for i in range(len(model.transformer_encoder)):
        names += [f'cache_k_{i}', f'cache_v_{i}']
        dims += [{2:N}, {2:N}]
    paths = [Path(out)/f'graph_{half}_{slug}_{task}.onnx' for half in ('prepare', 'query')]
    with torch.no_grad():
        state = p(x, y)[:-1]
        torch.onnx.export(p, (x, y), str(paths[0]), dynamo=True,
                          dynamic_shapes=({1:S, 2:H}, {1:S}), opset_version=18,
                          input_names=['x','y'], output_names=names+['context_logits'],
                          external_data=True, optimize=False)
        torch.onnx.export(q, (xq, state), str(paths[1]), dynamo=True,
                          dynamic_shapes=({1:Q, 2:H}, tuple(dims)), opset_version=18,
                          input_names=['x']+names, output_names=['logits'],
                          external_data=True, optimize=False)
    for path in paths:
        mp = exporter.postprocess(path, model.state_dict())
        if mp['transforms'] or any(exporter._norm_name(n) != k for n,k in mp['initializers'].items()):
            raise RuntimeError('split needs changed weights or value-based mapping; do not ship')
        exporter.write_tensor_map(path.with_name(path.name.replace('graph_', 'tensor_map_')).with_suffix('.json'),
                                  mp, task=task, safetensors_rel=f'{task}/model.safetensors')
        exporter.delete_weight_data(path)
        exporter.assert_weight_free(path, mp)
    (Path(out)/f'export_report_split_{slug}_{task}.json').write_text(json.dumps({
        'model':slug, 'task':task, 'torch':torch.__version__,
        'weights':'unchanged; name-only mapping', 'gate':'context_phase4_real required'}, indent=2)+'\n')
    return 0
