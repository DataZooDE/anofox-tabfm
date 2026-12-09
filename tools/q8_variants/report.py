"""Summarize complete Linux gates; missing platform evidence forbids publication."""
import argparse
import json
from pathlib import Path
from gate import MODELS, protocol, tasks, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('build/q8-stage2-gates/results.json'))
    parser.add_argument('--staging', type=Path, default=Path('hf-staging/anofox-tabfm-models'))
    parser.add_argument('--out', type=Path, default=Path('tools/q8_variants/evidence/stage2'))
    args = parser.parse_args()
    results = json.loads(args.results.read_text())
    manifest = json.loads((args.staging/'manifest.json').read_text())
    expected = {(m,t,c['name']) for m in MODELS for t in tasks(m) for c in protocol()['cases']}
    assert {(r['model'],r['task'],r['case']) for r in results} == expected
    assert len(results) == len(expected)
    lines = ['# Stage 2 q8 acceptance results', '',
        'Linux SQL, fresh processes in AB/BA/AB order; medians of three samples per arm.',
        'A = fp32; B = packed candidate. B includes local manifest registration.',
        'macOS arm64 and Windows amd64 evidence is unavailable: no candidate is approved.', '',
        'Each task: 384 held-out queries across linear, interaction and radial datasets;',
        'contexts 128, 128 and 1,024; seeds 202612081, 202612082 and 202612083.',
        'The corpus and fp32 predictions were committed before production changes.', '',
        '| Variant | fp32 / q8 weight bytes | Flips / 384 | Worst absolute RMSE delta % | Max dprob | Shipped |',
        '|---|---:|---:|---:|---:|---|']
    summary = {}
    for model in MODELS:
        rows = [r for r in results if r['model'] == model]
        entry = manifest['models'][model+'-q8']
        source = {t['source_sha256']:t['source_bytes'] for t in entry['tasks'].values()}
        packed = {t['files']['model.safetensors']['sha256']:t['files']['model.safetensors']['bytes'] for t in entry['tasks'].values()}
        clf = [r for r in rows if r['task'] == 'classification']
        reg = [r for r in rows if r['task'] == 'regression']
        flips = sum(max(q['flips'] for q in r['quality']) for r in clf)
        dprob = max(q['max_abs_dprob'] for r in clf for q in r['quality'])
        delta = max((q['relative_rmse_change']*100 for r in reg for q in r['quality']), default=None)
        reasons = []
        for r in rows:
            key = r['task']+'/'+r['case']
            if not all(q['passed'] for q in r['quality']): reasons.append(key+': quality')
            for metric in ('seconds','peak_rss_bytes'):
                if r['medians']['B'][metric] > r['medians']['A'][metric]: reasons.append(key+': '+metric)
        reasons.append('missing osx_arm64 and windows_amd64 execution evidence')
        summary[model+'-q8'] = dict(fp32_bytes=sum(source.values()),q8_bytes=sum(packed.values()),
            staged_bytes=sum(f['bytes'] for name,f in manifest['files'].items() if name.startswith(model+'-q8/')),
            flips=flips,max_dprob=dprob,worst_rmse_delta_percent=delta,shipped=False,reasons=reasons)
        rmse = 'n/a' if delta is None else f'{delta:.6f}'
        lines.append(f'| {model}-q8 | {sum(source.values()):,} / {sum(packed.values()):,} | {flips} | {rmse} | {dprob:.9f} | no |')
    lines += ['', 'Weight totals deduplicate identical task payloads by SHA-256. Full artifact sizes and hashes are in the staging manifest.', '',
              '| Variant | Task / dataset | RMSE fp32 → q8 | Flips | Max dprob | RSS bytes fp32 → q8 | Seconds fp32 → q8 | Linux case passes |',
              '|---|---|---|---:|---:|---:|---:|---|']
    for r in results:
        a,b = r['medians']['A'],r['medians']['B']
        q = r['quality'][0]
        rmse = f"{q['fp32_rmse']:.9g} → {q['q8_rmse']:.9g}" if 'fp32_rmse' in q else 'n/a'
        lines.append(f"| {r['model']}-q8 | {r['task']} / {r['case']} | {rmse} | {q.get('flips','n/a')} | {q.get('max_abs_dprob','n/a')} | {a['peak_rss_bytes']} → {b['peak_rss_bytes']} | {a['seconds']:.6f} → {b['seconds']:.6f} | {r['passed']} |")
    lines += ['', '## Rejection reasons', '']
    for model, result in summary.items():
        lines.append('- '+model+': '+'; '.join(result['reasons'])+'.')
    lines += ['', '## Complete staged payload sizes', '',
              'These totals also include both task graphs/maps, model manifest, cards and license/notice documents. No deduplication across files is assumed.', '']
    for model, result in summary.items():
        lines.append(f"- {model}: {result['staged_bytes']:,} bytes.")
    lines += ['', '## Upload inventory', '',
              '**No files approved for upload.** Staged candidate artifacts are retained for audit only.',
              'The staging manifest keeps `PENDING_Q8_UPLOAD`; the published fp32 mirror pin is unchanged.', '']
    args.out.mkdir(parents=True,exist_ok=True)
    write_json(args.out/'summary.json',summary)
    write_json(args.out/'results.json',results)
    (args.out/'REPORT.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
