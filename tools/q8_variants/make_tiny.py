# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5", "onnx==1.22.0"]
# ///
"""Reproducible, entirely synthetic injection checkpoint; no trained weights."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import numpy as np
import onnx
from onnx import helper, TensorProto

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'vendor/anofox-ggml-adapter/tools'))
from q8_0 import quantize_q8_0
OUT = ROOT/'test/fixtures/q8_variants/tiny'
OUT.mkdir(parents=True, exist_ok=True)
w = np.tile(np.array([[.03125, -.03125]], dtype='<f4'), (32,1))
bias = np.array([.125, -.125], dtype='<f4')
g = helper.make_graph([
    helper.make_node('MatMul',['x','w'],['mm']),
    helper.make_node('Add',['mm','bias'],['logits'])], 'q8-tiny',
    [helper.make_tensor_value_info('x',TensorProto.FLOAT,[1,'T',32])],
    [helper.make_tensor_value_info('logits',TensorProto.FLOAT,[1,'T',2])],
    initializer=[helper.make_tensor('w',TensorProto.FLOAT,[32,2],[0.0]*64),
                 helper.make_tensor('bias',TensorProto.FLOAT,[2],[0.0]*2)])
for tensor in g.initializer:
    tensor.ClearField('float_data')
    tensor.data_location = TensorProto.EXTERNAL
    tensor.external_data.add(key='location', value='model.safetensors')
p = helper.make_model(g, opset_imports=[helper.make_opsetid('',17)], ir_version=8)
(OUT/'graph.onnx').write_bytes(p.SerializeToString())

def checkpoint(mode):
    packed = mode == 'q8_0'
    data = quantize_q8_0(w.T) if packed else w.tobytes()
    metadata = {'format':'anofox-tabfm-weights-v1', 'weight_format':mode}
    for key, shape, kind, transpose in [('w',[32,2],mode,packed),('bias',[2],'f32',False)]:
        metadata['tensor:'+key] = json.dumps(dict(logical_shape=shape,ggml_type=kind,transposed=transpose),sort_keys=True,separators=(',',':'))
    header = {'__metadata__':metadata,
        'w':{'dtype':'U8' if packed else 'F32','shape':[len(data)] if packed else [32,2], 'data_offsets':[0,len(data)]},
        'bias':{'dtype':'F32','shape':[2],'data_offsets':[len(data),len(data)+bias.nbytes]}}
    raw = json.dumps(header,sort_keys=True,separators=(',',':')).encode()
    raw += b' '*(-len(raw)%8)
    directory = OUT/mode
    directory.mkdir(exist_ok=True)
    (directory/'model.safetensors').write_bytes(struct.pack('<Q',len(raw))+raw+data+bias.tobytes())
    return len(raw)+8+len(data)+bias.nbytes, hashlib.sha256(raw).hexdigest()

sizes = {mode:checkpoint(mode) for mode in ('f32','q8_0')}
for expected, actual in [('f32','f32'),('q8_0','q8_0'),('q8_0','f32'),('f32','q8_0')]:
    spec = {'model':f'tiny-{expected}-{actual}', 'task':'classification','repo':'fixture/q8', 'revision':'fixture-v1',
        'files':[{'path':f'{actual}/model.safetensors','bytes':sizes[actual][0]}],
        'graph':'graph.onnx','tensor_map':{'w':'w','bias':'bias'},
        'preprocessing_profile':'tabpfn_v2_raw', 'license':'mit',
        'weight_format':expected, 'weights_header_sha256':sizes[expected][1]}
    (OUT/f'{expected}-{actual}.json').write_text(json.dumps(spec,indent=2)+'\n')
(OUT/'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}\n'
    for p in sorted(OUT.rglob('*')) if p.is_file() and p.name != 'SHA256SUMS'))
