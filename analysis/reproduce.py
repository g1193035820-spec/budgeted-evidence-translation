"""Offline replay of the paper from the frozen inputs. No reader weights required."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from src.common.common import ROOT, RESULTS, require, sha

STAGES = (
    'analysis.submission',
    'analysis.confirmatory',
    'analysis.source_alignment',
    'analysis.research_audit',
    'analysis.routing.analyze_router_audit',
    'analysis.budget.cold_frontier',
    'analysis.tables',
    'analysis.visualization.figures',
)


def check_inputs():
    manifest = json.loads((ROOT / 'data/frozen_inputs.json').read_bytes())
    for name, expected in manifest.items():
        path = ROOT / name
        require(path.is_file() and sha(path) == expected, f'Missing or modified input: {name}')
    print(f'Checked {len(manifest)} frozen files.', flush=True)


def validate(folder):
    evidence = json.loads((folder / 'evidence.json').read_bytes())
    require(sum(d['records_verified'] for d in evidence.values()) == 103680, 'Unexpected sample size')
    for model, data in evidence.items():
        require(data['tests']['equal_input']['n'] == 410, model)
        for replay in data['replay'].values():
            for budget, choices in replay.items():
                require(all(v['cost'] <= int(budget) for v in choices.values()), 'Exceeded budget')
    report_path = folder / 'confirmatory.json'
    if not report_path.is_file():
        report_path = folder / 'confirmatory_interim.json'
    report = json.loads(report_path.read_bytes())
    for family in ('H6', 'H7_gross', 'H7_gain'):
        tests = report['families'][family]
        print(f'{family}: {sum(v is not None for v in tests.values())}/{len(tests)} available')
    for i in range(1, 7):
        require((folder / 'tables' / f'table{i}.csv').stat().st_size > 0, 'Empty table')
    for i in range(1, 5):
        require((folder / 'figures' / f'fig{i}.png').stat().st_size > 0, 'Empty plot')


def main():
    if not __debug__:
        raise RuntimeError('Please run Python without -O for verification.')
    check_inputs()
    RESULTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=RESULTS, prefix='.replay-') as scratch:
        folder = Path(scratch).resolve()
        env = dict(os.environ, PILOT_RUN='val24', BET_RESULTS=str(folder),
                   OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        for stage in STAGES:
            print(stage, flush=True)
            subprocess.run([sys.executable, '-B', '-X', 'utf8', '-m', stage],
                           cwd=ROOT, env=env, check=True)
        validate(folder)
        for path in folder.rglob('*'):
            if path.is_file():
                dest = RESULTS / path.relative_to(folder)
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.replace(dest)
    print('Verified 103,680 answer and support score pairs. Six tables and four figures are ready.')


if __name__ == '__main__':
    main()
