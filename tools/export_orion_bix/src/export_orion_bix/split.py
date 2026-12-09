"""Exact Orion support/query cut, shared by BiX and MSP.

Keep the original model under ``m`` so initializer names match mirrored weights.
Column ISAB hidden states AND their support-derived skip decisions cross the cut;
query-only reserved class columns must not decide a different skip mask (#37).
The row interaction is row-local, including MSP's block-sparse feature attention.
ICL attention caches projected K/V for every layer.
"""
from pathlib import Path
import json
import torch
import torch.nn.functional as F


def features(ce, x):
    return F.pad(x, (ce.reserve_cls_tokens, 0), value=-100.0).transpose(1, 2).unsqueeze(-1)


def affine(ce, f, out):
    return (f * ce.ln_w(ce.out_w(out)) + ce.ln_b(ce.out_b(out))).transpose(1, 2)


def project(block, x, part):
    a = block.attn
    w = a.in_proj_weight.chunk(3)[part]
    b = a.in_proj_bias.chunk(3)[part] if a.in_proj_bias is not None else None
    z = F.linear(block.norm1(x) if block.norm_first else x, w, b)
    return z.reshape(z.shape[0], z.shape[1], a.num_heads, z.shape[2] // a.num_heads).transpose(1, 2)


def attend(block, x, k, v):
    q = project(block, x, 0)
    z = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
    z = block.attn.out_proj(z)
    if block.norm_first:
        x = x + z
        return x + block._ff_block(block.norm2(x))
    x = block.norm1(x + z)
    return block.norm2(x + block._ff_block(x))


def decode(icl, x):
    return icl.decoder(icl.ln(x) if icl.norm_first else x)


class Prepare(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, y):
        ce = self.m.col_embedder
        f = features(ce, x)
        out = ce.in_linear(f)
        states = []
        for block in ce.tf_col.blocks:
            skip = (out == block.skip_value).all(dim=(-2, -1), keepdim=True)
            ind = block.ind_vectors.expand(*out.shape[:-2], block.num_inds, out.shape[-1])
            hidden = block.multihead_attn1(ind, out, out)
            states.extend((hidden, skip.float()))
            out = block.multihead_attn2(out, hidden, hidden)
            out = torch.where(skip, torch.full_like(out, block.skip_value), out)
        out = self.m.row_interactor(affine(ce, f, out), d=None)
        icl = self.m.icl_predictor
        out = out + icl.y_encoder(y.float())
        for block in icl.tf_icl.blocks:
            k, v = project(block, out, 1), project(block, out, 2)
            states.extend((k, v))
            out = attend(block, out, k, v)
        return (*states, decode(icl, out))


class Query(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x, states):
        ce = self.m.col_embedder
        f = features(ce, x)
        out = ce.in_linear(f)
        pos = 0
        for block in ce.tf_col.blocks:
            hidden, skip = states[pos:pos+2]
            pos += 2
            out = block.multihead_attn2(out, hidden, hidden)
            out = torch.where(skip != 0, torch.full_like(out, block.skip_value), out)
        out = self.m.row_interactor(affine(ce, f, out), d=None)
        icl = self.m.icl_predictor
        for block in icl.tf_icl.blocks:
            out = attend(block, out, states[pos], states[pos+1])
            pos += 2
        return decode(icl, out)


def export_pair(model, cfg, out, stem, exporter):
    """Export only the pair; leave the frozen combined benchmark untouched."""
    prep, query = Prepare(model).train(), Query(model).train()
    t, h, s = cfg.example
    x = torch.randn(1, s, h)
    y = torch.randint(0, model.max_classes, (1, s)).float()
    xq = torch.randn(1, max(2, t-s), h)
    S = torch.export.Dim('support', min=2, max=cfg.dim_train[2])
    Q = torch.export.Dim('query', min=2, max=cfg.dim_rows[2])
    H = torch.export.Dim('features', min=2, max=cfg.dim_features[2])
    G = H + model.col_embedder.reserve_cls_tokens
    names, dims = [], []
    for i, _ in enumerate(model.col_embedder.tf_col.blocks):
        names += [f'col_hidden_{i}', f'col_skip_{i}']
        dims += [{1: G}, {1: G}]
    for i, _ in enumerate(model.icl_predictor.tf_icl.blocks):
        names += [f'icl_k_{i}', f'icl_v_{i}']
        dims += [{2: S}, {2: S}]
    paths = [Path(out)/f'graph_{half}_{stem}_classification.onnx' for half in ('prepare', 'query')]
    with torch.no_grad():
        prepared = prep(x, y)
        torch.onnx.export(prep, (x, y), str(paths[0]), dynamo=True,
                          dynamic_shapes=({1:S, 2:H}, {1:S}), opset_version=18,
                          input_names=['x','y'], output_names=names+['context_logits'],
                          external_data=True, optimize=False)
        torch.onnx.export(query, (xq, tuple(prepared[:-1])), str(paths[1]), dynamo=True,
                          dynamic_shapes=({1:Q, 2:H}, tuple(dims)), opset_version=18,
                          input_names=['x']+names, output_names=['logits'],
                          external_data=True, optimize=False)
    for path in paths:
        mapping = exporter.postprocess(path, dict(model.state_dict()))
        # Never accept ambiguous value-based matching of zero-initialized weights.
        for name, key in mapping['initializers'].items():
            if exporter._norm_name(name) != key.removeprefix(exporter.CKPT_KEY_PREFIX):
                raise RuntimeError(f'initializer does not map by name: {name} -> {key}')
        if mapping['transforms']:
            raise RuntimeError('split requires transformed weights; do not ship')
        exporter.write_tensor_map(path.with_name(path.name.replace('graph_', 'tensor_map_')).with_suffix('.json'),
                                  mapping, task='classification', safetensors_rel='classification/model.safetensors')
        exporter.delete_weight_data(path)
        exporter.assert_weight_free(path, mapping)
    (Path(out)/f'export_report_split_{stem}.json').write_text(json.dumps({
        'config':cfg.name, 'state':names, 'weights':'unchanged; initializer names checked',
        'torch':torch.__version__, 'gate':'run frozen context_phase4_real before shipping'}, indent=2)+'\n')
    return 0
