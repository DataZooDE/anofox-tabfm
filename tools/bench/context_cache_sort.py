#!/usr/bin/env python3
"""Measure the intentional caller-order -> canonical-order shift, cache disabled.

Use immutable before/after CLIs; outputs include fitted rows in caller order.
This is an accuracy probe, not a latency benchmark. No downloads are performed.
"""
import argparse
import csv
import io
import json
import statistics
import bench


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--before', required=True)
    p.add_argument('--after', required=True)
    p.add_argument('--models', required=True)
    p.add_argument('--shapes', default='12:5:4,33:9:7,375:16:10')
    args = p.parse_args()
    for model in args.models.split(','):
        tasks = ['classification'] if model.startswith('orion-') else ['classification', 'regression']
        for task in tasks:
            for shape in args.shapes.split(','):
                s, q, h = map(int, shape.split(':'))
                fields = ','.join(f'((i*{2*k+3}+{7*k})%97-48)/16.0 f{k}' for k in range(h))
                features = '['+','.join(f"'f{k}'" for k in range(h))+']'
                target = "'c'||(i%3)" if task == 'classification' else '40+(i*7%19)/4.0'
                cols = "rid,yhat,ln(proba['c0']),ln(proba['c1']),ln(proba['c2'])" if task == 'classification' else 'rid,yhat'
                fn = 'tabfm_classify' if task == 'classification' else 'tabfm_regress'
                sql = f"""LOAD anofox_tabfm;
SET threads=4; SET anofox_tabfm_threads=4;
SET anofox_tabfm_device='cpu'; SET anofox_tabfm_context_cache=false;
CREATE TABLE t AS SELECT i rid,{fields}, CASE WHEN i<{s} THEN {target} END AS target FROM range({s+q}) r(i);
SELECT {cols} FROM {fn}('t','target',keep:= ['rid'],features:={features},model:='{model}',opts:=MAP{{'output_mode':'detail'}}) ORDER BY rid;
"""
                arrays = []
                for binary in (args.before, args.after):
                    out, err, ok = bench.run_sql(binary, sql, 600)
                    if not ok:
                        raise RuntimeError(err+out)
                    arrays.append(list(csv.reader(io.StringIO(out))))
                a, b = arrays
                assert len(a) == len(b) == s+q
                result = dict(model=model, task=task, shape=[s,q,h])
                if task == 'classification':
                    result.update(label_flips=sum(x[1]!=y[1] for x,y in zip(a,b)),
                                  max_sort_logprob_diff=max(abs(float(x[i])-float(y[i])) for x,y in zip(a,b) for i in (2,3,4)))
                else:
                    delta = max(abs(float(x[1])-float(y[1])) for x,y in zip(a,b))
                    result.update(max_sort_absolute_diff=delta,
                                  max_sort_std_y_diff=delta/statistics.stdev(40+(i*7%19)/4 for i in range(s)))
                print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
