#!/usr/bin/env python3
"""Compare a preserved baseline CLI with staged mirror defaults on the repo's
200-row fresh-download sample. Writes exact predictions, warm profiles, RSS and
an inventory outside staging. Run on an otherwise idle host for timing results.
"""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
from rebuild import HERE, ROOT, digest, sql


def run(binary, statements, output, affinity):
    env = dict(os.environ, DATAZOO_DISABLE_TELEMETRY='1')
    with output.open('w') as f:
        process = subprocess.Popen(['taskset', '-c', affinity, str(binary.resolve()), '-batch', '-no-init', '-json',
                                    '-c', statements], stdout=f, env=env)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, process.args)
    Path(str(output)+'.rss').write_text(str(usage.ru_maxrss)+'\n')
    Path(str(output)+'.usage.json').write_text(json.dumps({
        'user_seconds': usage.ru_utime, 'system_seconds': usage.ru_stime,
        'peak_rss_kib': usage.ru_maxrss,
    }, indent=2)+'\n')
    return usage.ru_maxrss



def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', type=Path, required=True)
    ap.add_argument('--duckdb', type=Path, required=True)
    ap.add_argument('--staging', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=ROOT/'build/mirror-validation')
    ap.add_argument('--source-cache', type=Path, default=Path.home()/'.cache/anofox-tabfm')
    ap.add_argument('--affinity', default='0-3')
    ap.add_argument('--repeats', type=int, default=5)
    ap.add_argument('--models', nargs='+', help='Optional subset for repeated measurements')
    ap.add_argument('--mirror-first', action='store_true', help='Reverse execution order to check timing drift')
    args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    cat=json.loads((HERE/'catalog.json').read_text())
    if args.models:
        unknown=set(args.models)-cat['models'].keys()
        if unknown: ap.error('unknown models: '+', '.join(sorted(unknown)))
        cat['models']={model:m for model,m in cat['models'].items() if model in args.models}
    if args.repeats < 1: ap.error('--repeats must be positive')
    env=dict(os.environ, DATAZOO_DISABLE_TELEMETRY='1')
    # Match the existing cache's filesystem: /tmp may be tmpfs, which changes
    # mmap residency/RSS and paging behavior independently of the downloader.
    with tempfile.TemporaryDirectory(prefix='tabfm-mirror-validation-', dir=args.source_cache.resolve().parent) as tmp:
        cache=Path(tmp)/'cache'
        setup=f"SET anofox_tabfm_device='cpu'; SET anofox_tabfm_threads=2; SET threads=2; SET anofox_tabfm_cache_dir={sql(cache)}; SET anofox_tabfm_model_base_url={sql('file://'+str(args.staging.resolve()))}; SET autoload_known_extensions=false; SET autoinstall_known_extensions=false; "
        calls=''.join(f"CALL tabfm_download({sql(task)}, model := {sql(model)});" for model,m in cat['models'].items() for task in m['tasks'])
        download=subprocess.run([str(args.duckdb.resolve()),'-batch','-no-init','-json','-c',setup+calls],env=env,check=True,capture_output=True,text=True)
        (args.out/'downloads.jsonl').write_text(download.stdout)
        assert not list(cache.rglob('*.ckpt')), 'Mirror download unexpectedly required a checkpoint'
        for model,m in cat['models'].items():
            for task,a in m['tasks'].items():
                p=cache/(a['repo'].replace('/','__')+'@'+a['revision'])/a['path']
                assert digest(p)==a['sha256']
                original = args.source_cache/p.relative_to(cache)
                assert digest(original)==a['sha256'], f'original compute bytes differ: {original}'
        table="""CREATE TABLE t AS SELECT i AS row_id, (i % 3)::VARCHAR AS y,
        sin(i * 0.37) + (i % 3) AS a, cos(i * 0.11) * (i % 3) AS b,
        (i * 7 % 11)::DOUBLE AS c FROM range(200) r(i);
        CREATE TABLE ctx AS SELECT * FROM t WHERE row_id < 150;
        CREATE TABLE qry AS SELECT * EXCLUDE (y) FROM t WHERE row_id >= 150;
        CREATE TABLE rctx AS SELECT row_id, 2 * a + 0.5 * c AS target, b, c,
        (row_id % 3)::DOUBLE AS k FROM t WHERE row_id < 150;
        CREATE TABLE rqry AS SELECT row_id, b, c, (row_id % 3)::DOUBLE AS k FROM t WHERE row_id >= 150;
        """
        results=[]
        for model,m in sorted(cat['models'].items()):
            for task,a in sorted(m['tasks'].items()):
                call=(f"tabfm_classify('ctx','y',test := 'qry',model := {sql(model)})" if task=='classification'
                      else f"tabfm_regress('rctx','target',test := 'rqry',model := {sql(model)})")
                outputs={}; entry={'model':model,'task':task,'unchanged_compute_bytes':True}
                lanes=[('baseline',args.baseline,args.source_cache),('mirror',args.duckdb,cache)]
                if args.mirror_first: lanes.reverse()
                for lane,binary,root in lanes:
                    prefix=f"SET anofox_tabfm_device='cpu'; SET anofox_tabfm_threads=2; SET threads=2; SET anofox_tabfm_cache_dir={sql(root)}; "
                    stem=args.out/f'{model}-{task}-{lane}'
                    # CSV preserves round-trip float precision without requiring the JSON extension.
                    statements=prefix+table+f"COPY (SELECT * FROM {call} ORDER BY row_id) TO {sql(str(stem)+'.csv')} (FORMAT CSV, HEADER true);"
                    for i in range(args.repeats):
                        profile=str(stem)+f'-{i}.profile.json'
                        statements+=f"PRAGMA enable_profiling='json'; SET profiling_output={sql(profile)}; SELECT count(*) FROM {call}; PRAGMA disable_profiling;"
                    rss=run(binary,statements,Path(str(stem)+'.stdout'),args.affinity)
                    outputs[lane]=Path(str(stem)+'.csv').read_bytes()
                    latencies=[json.loads(Path(str(stem)+f'-{i}.profile.json').read_text())['latency'] for i in range(args.repeats)]
                    entry[lane]={'peak_rss_kib':rss,'warm_seconds':latencies,'median_warm_seconds':statistics.median(latencies)}
                    entry[lane]['process_usage']=json.loads(Path(str(stem)+'.stdout.usage.json').read_text())
                if outputs['baseline']!=outputs['mirror']:
                    raise AssertionError(f'predictions differ: {model}/{task}')
                entry['identical_predictions']=True
                entry['rss_ratio']=entry['mirror']['peak_rss_kib']/entry['baseline']['peak_rss_kib']
                entry['latency_ratio']=entry['mirror']['median_warm_seconds']/entry['baseline']['median_warm_seconds']
                results.append(entry)
                (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
                print(f'{model}/{task}: exact predictions; RSS {entry["rss_ratio"]:.3f}x, warm latency {entry["latency_ratio"]:.3f}x',flush=True)
    print('All staged defaults downloaded without conversion and matched baseline predictions exactly.')

if __name__=='__main__':main()
