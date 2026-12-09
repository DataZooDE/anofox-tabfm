# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5", "onnx==1.22.0"]
# ///
"""Deterministic offline q8 candidates. No network, uploads, or source-cache writes."""
import argparse
import copy
import hashlib
import json
import mmap
from pathlib import Path
import re
import shutil
import struct
import sys
import numpy as np
import onnx
from onnx import numpy_helper
from gate import ROOT, MODELS, sources, tasks, write_json, digest
sys.path.insert(0,str(ROOT/'vendor/anofox-ggml-adapter/tools'))
from q8_0 import quantize_q8_0
REVISION = 'PENDING_Q8_UPLOAD' # Orchestrator replaces only after upload and pin validation.
POLICY = 'matmul-gemm-static-transpose-v1'


def base_specs():
    text=(ROOT/'src/tabfm_registry.cpp').read_text()
    specs=[json.loads(s) for s in re.findall(r'R"json\((.*?)\)json"',text,re.S)]
    return {s['id']:s for s in specs if s.get('id') in MODELS}


def load_arrays(graph, mapping, source):
    with source.open('rb') as f:
        raw=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        n=struct.unpack_from('<Q',raw)[0]
        header=json.loads(raw[8:8+n]); arrays={}
        for tensor in graph.graph.initializer:
            if tensor.data_type != onnx.TensorProto.FLOAT:
                continue
            key=mapping['initializers'].get(tensor.name)
            if key is not None:
                info=header[key]
                if info['dtype'] != 'F32':
                    raise ValueError(f'Unexpected source dtype: {key}')
                start,end=info['data_offsets']
                a=np.frombuffer(raw,dtype='<f4',count=(end-start)//4,offset=8+n+start).reshape(info['shape']).copy()
                if mapping.get('transforms',{}).get(tensor.name)=='transpose':
                    a=a.T
            else:
                a=numpy_helper.to_array(tensor).copy()
            if list(a.shape)!=list(tensor.dims):
                raise ValueError(f'{tensor.name}: shape mismatch {a.shape}, {list(tensor.dims)}')
            arrays[tensor.name]=np.ascontiguousarray(a,dtype='<f4').reshape(tensor.dims)
        raw.close()
    return arrays


def fold(graph, arrays):
    inits={t.name:t for t in graph.graph.initializer}
    folded={}; aliases={}; nodes=[]; count=0
    for node in graph.graph.node:
        attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
        if (node.op_type=='Transpose' and node.input[0] in arrays and
            arrays[node.input[0]].ndim==2 and attrs.get('perm',[1,0])==[1,0]):
            src=node.input[0]
            if src in folded:
                aliases[node.output[0]]=folded[src]
            else:
                folded[src]=node.output[0]
                t=copy.deepcopy(inits[src]);t.name=node.output[0];t.dims[:]=list(reversed(t.dims))
                graph.graph.initializer.append(t)
                arrays[t.name]=np.ascontiguousarray(arrays[src].T)
            count+=1
        else:
            nodes.append(node)
    # Don't remove an alias that is a graph output.
    output_names={v.name for v in graph.graph.output}
    if output_names & aliases.keys():
        raise ValueError('Static transpose alias is a graph output')
    for node in nodes:
        for i,name in enumerate(node.input):
            if name in aliases: node.input[i]=aliases[name]
    del graph.graph.node[:];graph.graph.node.extend(nodes)
    used={s for n in nodes for s in n.input}|output_names
    keep=[t for t in graph.graph.initializer if t.name in used]
    del graph.graph.initializer[:];graph.graph.initializer.extend(keep)
    return count


def layout(graph,tensor):
    if len(tensor.dims)!=2 or tensor.data_type!=onnx.TensorProto.FLOAT:
        return None
    if tensor.name in {v.name for v in (*graph.graph.input,*graph.graph.output)}:
        return None
    layouts=[]
    for node in graph.graph.node:
        attrs={a.name:onnx.helper.get_attribute_value(a) for a in node.attribute}
        for pos,name in enumerate(node.input):
            if name!=tensor.name: continue
            if node.op_type not in ('MatMul','Gemm') or pos!=1: return None
            layouts.append(node.op_type=='MatMul' or attrs.get('transB',0)==0)
    if not layouts or len(set(layouts))!=1: return None
    tr=layouts[0]
    return tr if tensor.dims[0 if tr else 1]%32==0 else None


def pack_task(spec,task,source,dest):
    gp=ROOT/'resources'/(spec['graph'][task]+'.onnx')
    mp=ROOT/'resources'/spec['graph']['tensor_map'][task]
    graph=onnx.load(gp,load_external_data=False)
    arrays=load_arrays(graph,json.loads(mp.read_text()),source)
    folded=fold(graph,arrays)
    payload={};metadata={'format':'anofox-tabfm-weights-v1','weight_format':'q8_0'}
    types={}; tensor_map={}
    for tensor in graph.graph.initializer:
        if tensor.data_type!=onnx.TensorProto.FLOAT: continue
        a=arrays[tensor.name]
        tr=layout(graph,tensor)
        kind='f32' if tr is None else 'q8_0'
        if tr is None:
            payload[tensor.name]=('F32',list(a.shape),a.tobytes())
        else:
            matrix=np.ascontiguousarray(a.T if tr else a)
            data=b''.join(quantize_q8_0(matrix[i:i+1024]) for i in range(0,len(matrix),1024))
            payload[tensor.name]=('U8',[len(data)],data)
        metadata['tensor:'+tensor.name]=json.dumps(dict(ggml_type=kind,logical_shape=list(tensor.dims),transposed=bool(tr)),sort_keys=True,separators=(',',':'))
        tensor_map[tensor.name]=tensor.name
        types[kind]=types.get(kind,0)+len(payload[tensor.name][2])
        tensor.ClearField('raw_data');tensor.ClearField('float_data');tensor.ClearField('external_data')
        tensor.data_location=onnx.TensorProto.EXTERNAL
        tensor.external_data.add(key='location',value='model.safetensors')
    dest.mkdir(parents=True,exist_ok=True)
    header={'__metadata__':metadata};offset=0
    order=sorted(payload,key=lambda k:(payload[k][0]!='F32',k))
    for name in order:
        dtype,shape,data=payload[name]
        header[name]=dict(dtype=dtype,shape=shape,data_offsets=[offset,offset+len(data)])
        offset+=len(data)
    raw=json.dumps(header,sort_keys=True,separators=(',',':')).encode();raw+=b' '*(-len(raw)%8)
    with (dest/'model.safetensors').open('wb') as f:
        f.write(struct.pack('<Q',len(raw)));f.write(raw)
        for name in order: f.write(payload[name][2])
    (dest/'graph.onnx').write_bytes(graph.SerializeToString(deterministic=True))
    write_json(dest/'tensor_map.json',dict(initializers=tensor_map,complete=True))
    return dict(source_sha256=digest(source),source_bytes=source.stat().st_size,
        source_graph_sha256=digest(gp),source_map_sha256=digest(mp),folded_transposes=folded,
        tensor_bytes=types,weights_header_sha256=hashlib.sha256(raw).hexdigest(),
        files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(dest.iterdir()) if p.is_file()})


def documents(model,dest,documents_root):
    entries=json.loads((ROOT/'tools/mirror_models/documents.json').read_text())
    prior = ''
    for e in entries:
        if e['path'].split('/')[0] != model: continue
        p=documents_root/e['path']
        if not p.is_file() or digest(p)!=e['sha256']:
            raise ValueError(f'Missing or changed pinned document: {p}')
        target=dest/Path(e['path']).relative_to(model)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        if target.name == 'NOTICE': prior = p.read_text()
    if not (dest/'LICENSE').is_file(): raise ValueError(f'No LICENSE for {model}')
    notice=dest/'NOTICE'
    notice.write_text(prior+f'\nAnofox q8_0 derivative of {model}.\nModified by DataZoo: deterministic static transpose folding and q8_0 matrix packing.\nOriginal authors, sources, licenses and notices are retained in the upstream model cards and LICENSE.\nNo endorsement by the original authors is implied.\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'hf-staging/anofox-tabfm-models')
    ap.add_argument('--source-cache',type=Path,default=Path.home()/'.cache/anofox-tabfm')
    ap.add_argument('--documents',type=Path,default=Path('/home/jr/Projects/datazoo/hf-staging/anofox-tabfm-models'))
    args=ap.parse_args()
    verified=sources(args.source_cache,MODELS); specs=base_specs()
    catalog=json.loads((ROOT/'tools/mirror_models/catalog.json').read_text())['models']
    result=dict(format_version=1,repository='datazoo/anofox-tabfm-models',hf_revision=None,
        revision_placeholder=REVISION,policy=POLICY,adapter_commit='0b29846c6e955422e71b555c01688785e43610ae',
        packer_sha256=digest(Path(__file__)),publication_status='candidates-not-approved',models={})
    for model in MODELS:
        dest=args.out/(model+'-q8'); dest.mkdir(parents=True,exist_ok=True)
        base=specs[model]; candidate=copy.deepcopy(base)
        candidate['id']=model+'-q8';candidate['display_name']='Anofox q8_0 derivative of '+base['display_name']
        candidate['license']['attribution']=base['license'].get('attribution','')+'\nAnofox q8_0 derivative; see LICENSE and NOTICE.'
        candidate['weights']={};candidate['graph']={'tensor_map':{}};candidate.pop('tensor_contract',None)
        entry=dict(license=base['license']['id'],tasks={},shipped=False)
        for task in tasks(model):
            print('packing',model,task,flush=True)
            info=pack_task(base,task,Path(verified[model+'/'+task]['path']),dest/task)
            entry['tasks'][task]=dict(info,source_repo=catalog[model]['tasks'][task]['repo'],source_revision=catalog[model]['tasks'][task]['revision'])
            candidate['weights'][task]=dict(repo='datazoo/anofox-tabfm-models',revision=REVISION,
                weight_format='q8_0',weights_header_sha256=info['weights_header_sha256'],
                files=[dict(path=task+'/model.safetensors',**info['files']['model.safetensors'])])
            candidate['graph'][task]=task+'/graph.onnx'
            candidate['graph']['tensor_map'][task]=task+'/tensor_map.json'
        write_json(dest/'model.json',candidate)
        documents(model,dest,args.documents)
        lines=['---',f"license: {base['license']['id']}",'---','', '# '+candidate['display_name'],'',
            '**Evaluation candidate — not approved for publication.**','',candidate['license']['attribution'],'',
            'Modifications: folded static matrix transposes, deduplicated aliases, q8_0 packing of eligible MatMul/Gemm right operands. Other weights remain F32.','',
            'Use only with the Anofox packed-weight loader. CPU only; activations remain float32.','',
            'LICENSE, NOTICE and original model cards accompany this derivative. No upstream endorsement is implied.','',
            'Policy: '+POLICY+'. Source and artifact digests are recorded in the root manifest.','']
        for task,info in entry['tasks'].items():
            lines.append(f"- {task}: https://huggingface.co/{info['source_repo']}/tree/{info['source_revision']}")
        (dest/'README.md').write_text('\n'.join(lines)+'\n')
        result['models'][model+'-q8']=entry
    result['files']={str(p.relative_to(args.out)):dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(args.out.rglob('*')) if p.is_file() and p!=args.out/'manifest.json'}
    write_json(args.out/'manifest.json',result)

if __name__=='__main__': main()
