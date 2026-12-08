"""Kumo record/replay pair using the upstream Cache API and unchanged weights.

train_size is the support shape. cat_mask and d are explicit prepare inputs,
covered by the engine's full cache key, and travel to query as float state.
All graph weights stay below the single ``m`` submodule.
"""
from pathlib import Path
import json
import torch
from sdm.cache import Cache, KVCacheEntry


def keys(model):
    return ([f'row_embedding.col_block{i}' for i in range(len(model.row_embedding.col_blocks))]
            + [f'icl_block.layer{i}' for i in range(len(model.icl_block.layers))])


def labels(m, y):
    return y.long() if m.icl_block.y_emb is not None else y


def output(m, x):
    return x.mean(-1, keepdim=True) if m.icl_block.y_emb is None else x


class Prepare(torch.nn.Module):
    def __init__(self,m):
        super().__init__();self.m=m

    def forward(self,x,y,cat_mask,d):
        cache=Cache()
        size=torch.ones((1,),device=x.device,dtype=torch.int32)*y.shape[1]
        # Functional upstream path (no inference buffer/chunk manager).
        with torch.enable_grad():
            yy=labels(self.m,y)
            z=self.m.row_embedding(x,yy,cat_mask,cache=cache,num_columns=d.to(torch.int32),train_size=size)
            z=self.m.row_project(z)
            z=self.m.icl_block(z,yy,cache=cache,train_size=size)
        state=[cache['cell_impute_mean']]
        for k in keys(self.m): state.extend(cache[k])
        return (*state,cat_mask.float(),d.float(),output(self.m,z))


class Query(torch.nn.Module):
    def __init__(self,m):
        super().__init__();self.m=m

    def forward(self,x,state):
        cache=Cache({'cell_impute_mean':state[0]})
        for i,k in enumerate(keys(self.m)):
            cache[k]=KVCacheEntry(state[1+2*i],state[2+2*i])
        cache.freeze()
        cat_mask,d=state[-2]!=0,state[-1].to(torch.int32)
        y=labels(self.m,x.new_empty((1,0)))
        with torch.enable_grad():
            z=self.m.row_embedding(x,y,cat_mask,cache=cache,num_columns=d)
            z=self.m.row_project(z)
            z=self.m.icl_block(z,y,cache=cache)
        return output(self.m,z)


def export_pair(model,cfg,out,task,exporter):
    t,h,s=cfg.example
    x=torch.randn(1,s,h);xq=torch.randn(1,t-s,h)
    y=torch.randint(0,cfg.classes,(1,s)).float() if task=='classification' else torch.randn(1,s)
    cat=torch.zeros(1,h,dtype=torch.bool);d=torch.tensor([h],dtype=torch.int64)
    p,q=Prepare(model),Query(model)
    S=torch.export.Dim('support',min=2,max=100000)
    Q=torch.export.Dim('query',min=2,max=100000)
    H=torch.export.Dim('features',min=2,max=512)
    names=['impute_mean'];dims=[{2:H}]
    for i,k in enumerate(keys(model)):
        names.extend((f'cache_k_{i}',f'cache_v_{i}'))
        dims.extend([{1:H} if k.startswith('row_embedding') else {1:S}]*2)
    names+=['context_cat_mask','context_d'];dims += [{1:H},None]
    stem='kumo_'+cfg.name
    paths=[Path(out)/f'graph_{half}_{stem}_{task}.onnx' for half in ('prepare','query')]
    prepared=p(x,y,cat,d)
    torch.onnx.export(p,(x,y,cat,d),str(paths[0]),dynamo=True,
                      dynamic_shapes=({1:S,2:H},{1:S},{1:H},None),opset_version=18,
                      input_names=['x','y','cat_mask','d'],output_names=names+['context_logits'],
                      external_data=True,optimize=False)
    torch.onnx.export(q,(xq,tuple(prepared[:-1])),str(paths[1]),dynamo=True,
                      dynamic_shapes=({1:Q,2:H},tuple(dims)),opset_version=18,
                      input_names=['x']+names,output_names=['logits'],external_data=True,optimize=False)
    return paths


def finish(model,cfg,out,task,exporter,paths):
    for path in paths:
        mp=exporter.postprocess(path,dict(model.state_dict()))
        if mp['transforms'] or any(exporter._norm_name(n)!=k for n,k in mp['initializers'].items()):
            raise RuntimeError('split requires changed weights or value-based mapping; do not ship')
        exporter.write_tensor_map(path.with_name(path.name.replace('graph_', 'tensor_map_')).with_suffix('.json'),
                                  mp,task=task,safetensors_rel=f'{cfg.name}/{task}/model.safetensors')
        exporter.delete_weight_data(path);exporter.assert_weight_free(path,mp)
    (Path(out)/f'export_report_split_kumo_{cfg.name}_{task}.json').write_text(json.dumps({
        'size':cfg.name,'task':task,'torch':torch.__version__,
        'train_size':'derived from support shape','cat_mask_d':'prepare inputs, cache key, query state',
        'weights':'unchanged; name-only mapping','gate':'frozen context_phase4_real required'},indent=2)+'\n')
    return 0
