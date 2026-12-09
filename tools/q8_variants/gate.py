#!/usr/bin/env python3
"""Offline q8 SQL gate. Run with uv run; no weight downloads or uploads.

capture freezes original fp32 predictions; compare uses fresh interleaved SQL
processes AB/BA/AB, checks the frozen oracle and writes fail-closed verdicts.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / 'test/fixtures/q8_variants'
MODELS = ('tabdpt', 'tabdpt-v1-3', 'orion-bix', 'mitra', 'kumo-tabular-large')
CASES = (('linear', 202612081, 128), ('interaction', 202612082, 128),
         ('radial', 202612083, 1024))
QUERIES = 128
OPTS = {'context_values':'false', 'query_batch':'128', 'context_rows':'0',
        'seed':'42', 'n_estimators':'1', 'softmax_temperature':'0.9'}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def generate():
    """Independent, seeded holdout families; labels never influence packing."""
    cases = []
    for name, seed, context in CASES:
        rng = random.Random(seed)
        rows = []
        for i in range(context + QUERIES):
            x = [rng.uniform(-2, 2) for _ in range(4)]
            noise = rng.gauss(0, .15)
            if name == 'linear':
                signal = 1.7*x[0] - .8*x[1] + .4*x[2] + noise
            elif name == 'interaction':
                signal = x[0]*x[1] + .6*x[2] - .4*x[3] + noise
            else:
                signal = x[0]**2 + x[1]**2 - 2.5 + .5*x[2] + noise
            label = 'c0' if signal < -.6 else 'c1' if signal < .8 else 'c2'
            rows.append([i, *x, label, signal*3 + 7])
        path = FIXTURES / (name + '.csv')
        with path.open('w', newline='') as f:
            w = csv.writer(f, lineterminator='\n')
            w.writerow(['row_id', 'x0', 'x1', 'x2', 'x3', 'label', 'target'])
            w.writerows(rows)
        cases.append(dict(name=name, seed=seed, context=context, queries=QUERIES,
                          features=4, sha256=digest(path)))
    write_json(FIXTURES/'protocol.json', dict(version=1, cases=cases,
        models=list(MODELS), phase6_overlap=False,
        classification_query_rows=3*QUERIES, regression_query_rows=3*QUERIES,
        order=['AB', 'BA', 'AB'], threads=2, affinity='0-3',
        opts=OPTS,
        regression_max_relative_rmse_change=.001))


def protocol():
    p = json.loads((FIXTURES/'protocol.json').read_text())
    for case in p['cases']:
        assert digest(FIXTURES/(case['name']+'.csv')) == case['sha256'], 'holdout changed'
    return p


def tasks(model):
    return ('classification',) if model == 'orion-bix' else ('classification', 'regression')


def sources(cache, models):
    catalog = json.loads((ROOT/'tools/mirror_models/catalog.json').read_text())['models']
    result = {}
    for model in models:
        for task in tasks(model):
            a = catalog[model]['tasks'][task]
            path = cache / (a['repo'].replace('/', '__')+'@'+a['revision']) / a['path']
            if not path.is_file():
                raise RuntimeError(f'Missing cached weights (never downloaded): {path}')
            sha = digest(path)
            if sha != a['sha256']:
                raise RuntimeError(f'Cached source digest differs from mirror catalog: {path}')
            result[model+'/'+task] = dict(path=str(path), sha256=sha, bytes=path.stat().st_size)
    return result


def sql(case, task, model, cache, out):
    target = 'label' if task == 'classification' else 'target'
    fn = 'tabfm_classify' if task == 'classification' else 'tabfm_regress'
    probability = ", proba['c0'] AS p_c0, proba['c1'] AS p_c1, proba['c2'] AS p_c2" if task == 'classification' else ''
    options = ','.join(literal(k)+':'+literal(v) for k,v in OPTS.items())
    # Explicit features prevent row id, the other target, or held-out truth leaking in.
    return f"""SET threads=2; SET anofox_tabfm_threads=2;
SET anofox_tabfm_device='cpu'; SET anofox_tabfm_context_cache=false;
SET anofox_tabfm_cache_dir={literal(cache)};
CREATE TABLE data AS SELECT * FROM read_csv_auto({literal(FIXTURES/(case['name']+'.csv'))});
CREATE TABLE ctx AS SELECT row_id,x0,x1,x2,x3,{target} FROM data WHERE row_id < {case['context']};
CREATE TABLE qry AS SELECT row_id,x0,x1,x2,x3 FROM data WHERE row_id >= {case['context']};
COPY (SELECT row_id,yhat{probability} FROM {fn}('ctx',{literal(target)},test := 'qry',
model := {literal(model)},features := ['x0','x1','x2','x3'],keep := ['row_id'],
opts := MAP{{{options}}}) ORDER BY row_id)
TO {literal(out)} (HEADER, DELIMITER ',');"""


def run(binary, statements, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [str(binary.resolve()), '-batch', '-no-init', '-c', statements]
    if platform.system() == 'Linux':
        command = ['taskset', '-c', '0-3', *command]
    started = time.monotonic()
    with path.with_suffix('.log').open('w') as log:
        process = subprocess.Popen(command, env=dict(os.environ, DATAZOO_DISABLE_TELEMETRY='1'),
                                   stdout=log, stderr=log)
        if hasattr(os, 'wait4'):
            _, status, usage = os.wait4(process.pid, 0)
            process.returncode = os.waitstatus_to_exitcode(status)
            rss = usage.ru_maxrss * (1 if platform.system() == 'Darwin' else 1024)
        else:
            # Windows performance evidence must be collected by a native runner;
            # missing RSS is deliberately never a passing performance gate.
            process.wait()
            rss = None
    metrics = dict(seconds=time.monotonic()-started, peak_rss_bytes=rss,
                   returncode=process.returncode)
    write_json(path.with_suffix('.usage.json'), metrics)
    if process.returncode:
        raise RuntimeError(f'SQL failed ({process.returncode}); see {path.with_suffix(".log")}')
    return metrics


def predictions(path, case, task):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r['row_id']) for r in rows] == list(range(case['context'], case['context']+case['queries']))
    if task == 'classification':
        for row in rows:
            row['proba'] = {key:float(row.pop('p_'+key)) for key in ('c0','c1','c2')}
            assert set(row['proba']) == {'c0','c1','c2'}
            assert row['yhat'] in row['proba']
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in row['proba'].values())
            assert abs(sum(row['proba'].values())-1) < 1e-5
    else:
        for row in rows:
            row['yhat'] = float(row['yhat'])
            assert math.isfinite(row['yhat'])
    return rows


def quality(a, b, case, task):
    if task == 'classification':
        flips = sum(x['yhat'] != y['yhat'] for x,y in zip(a,b))
        delta = max(abs(x['proba'][k]-y['proba'][k]) for x,y in zip(a,b) for k in x['proba'])
        return dict(flips=flips, max_abs_dprob=delta, passed=flips == 0)
    with (FIXTURES/(case['name']+'.csv')).open() as f:
        truth = {r['row_id']:float(r['target']) for r in csv.DictReader(f)}
    def rmse(rows):
        return math.sqrt(statistics.mean((r['yhat']-truth[r['row_id']])**2 for r in rows))
    before, after = rmse(a), rmse(b)
    relative = abs(after-before)/before if before else (0 if after == 0 else math.inf)
    return dict(fp32_rmse=before, q8_rmse=after, relative_rmse_change=relative,
                passed=relative <= .001)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['generate', 'capture', 'compare'])
    ap.add_argument('--duckdb', type=Path, default=ROOT/'build/release/duckdb')
    ap.add_argument('--cache', type=Path, default=Path.home()/'.cache/anofox-tabfm')
    ap.add_argument('--models', nargs='+', choices=MODELS, default=list(MODELS))
    ap.add_argument('--out', type=Path, default=ROOT/'build/q8-gates')
    ap.add_argument('--candidate-root', type=Path, help='Register unshipped candidates from this verified staging tree')
    ap.add_argument('--resume', action='store_true', help='Verify and skip already captured oracles; never overwrite')
    args = ap.parse_args()
    if args.mode == 'generate':
        generate()
        return
    if os.environ.get('TABFM_Q8_REAL_WEIGHTS') != '1':
        ap.error('set TABFM_Q8_REAL_WEIGHTS=1 to run the real-weight SQL gate')
    if args.mode == 'capture':
        dirty = subprocess.check_output(['git', 'status', '--porcelain', '--',
            'src', 'resources', 'vendor', 'CMakeLists.txt'], cwd=ROOT, text=True)
        if dirty.strip():
            raise RuntimeError('Capture requires unchanged production sources:\n' + dirty)
    p = protocol()
    source = sources(args.cache, args.models)
    provenance = dict(binary_sha256=digest(args.duckdb), sources=source,
        harness_sha256=digest(Path(__file__)), python_version=platform.python_version(),
        protocol_sha256=digest(FIXTURES/'protocol.json'), platform=platform.platform(),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        adapter_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT/'vendor/anofox-ggml-adapter',text=True).strip())
    if args.candidate_root:
        candidate_manifest = args.candidate_root/'manifest.json'
        staged = json.loads(candidate_manifest.read_text())
        for name, info in staged['files'].items():
            path = args.candidate_root/name
            assert path.stat().st_size == info['bytes'] and digest(path) == info['sha256'], f'Staged artifact changed: {path}'
        provenance['candidate_manifest_sha256'] = digest(candidate_manifest)
    write_json(args.out/'provenance.json', provenance)
    results = []
    for model in args.models:
        for task in tasks(model):
            for case in p['cases']:
                key = f'{model}-{task}-{case["name"]}'
                fixture = FIXTURES/'fp32'/(key+'.csv')
                print(args.mode, key, flush=True)
                if args.mode == 'capture':
                    # No overwriting an oracle after implementation.
                    if fixture.exists():
                        if not args.resume:
                            raise RuntimeError(f'Oracle already exists: {fixture}')
                        meta = json.loads(fixture.with_suffix('.json').read_text())
                        for field in ('binary_sha256', 'source_commit', 'adapter_commit', 'protocol_sha256', 'harness_sha256'):
                            assert meta[field] == provenance[field], f'Cannot resume a different baseline: {field}'
                        assert meta['sources'][model+'/'+task] == source[model+'/'+task]
                        assert meta['output_sha256'] == digest(fixture)
                        predictions(fixture,case,task)
                        continue
                    temp = args.out/(key+'.csv')
                    metrics = run(args.duckdb, sql(case,task,model,args.cache,temp),temp)
                    predictions(temp,case,task)
                    fixture.parent.mkdir(exist_ok=True)
                    fixture.write_bytes(temp.read_bytes())
                    write_json(fixture.with_suffix('.json'),dict(provenance, metrics=metrics,
                        output_sha256=digest(fixture),case=case,model=model,task=task))
                    continue
                meta = json.loads(fixture.with_suffix('.json').read_text())
                assert meta['output_sha256'] == digest(fixture)
                assert meta['protocol_sha256'] == provenance['protocol_sha256']
                assert meta['sources'][model+'/'+task] == source[model+'/'+task]
                oracle = predictions(fixture,case,task)
                samples = {'A':[], 'B':[]}
                checks = []
                for pair, order in enumerate(p['order']):
                    for lane in order:
                        variant = model if lane == 'A' else model+'-q8'
                        dest = args.out/f'{key}-{pair}-{lane}.csv'
                        registration = ''
                        if lane == 'B' and args.candidate_root:
                            registration = f"CALL tabfm_register_model(manifest := {literal((args.candidate_root/variant/'model.json').resolve())});"
                        metrics = run(args.duckdb,registration+sql(case,task,variant,args.cache,dest),dest)
                        pred = predictions(dest,case,task)
                        if lane == 'A':
                            assert pred == oracle, f'fp32 changed from frozen oracle: {key}'
                        else:
                            checks.append(quality(oracle,pred,case,task))
                        samples[lane].append(metrics)
                medians = {lane:{k:statistics.median(s[k] for s in ss) if all(s[k] is not None for s in ss) else None
                            for k in ('seconds','peak_rss_bytes')} for lane,ss in samples.items()}
                passed = all(q['passed'] for q in checks) and all(
                    medians['B'][k] is not None and medians['B'][k] <= medians['A'][k]
                    for k in ('seconds','peak_rss_bytes'))
                results.append(dict(model=model,task=task,case=case['name'],quality=checks,
                                    samples=samples,medians=medians,passed=passed))
                write_json(args.out/'results.json',results)
    if args.mode == 'compare' and not all(r['passed'] for r in results):
        raise SystemExit('q8 gate failed; see results.json (never ship failed variants)')

if __name__ == '__main__':
    main()
