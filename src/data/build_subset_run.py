"""Build a small stratified pilot run directory from an existing run (for fast pilot validation).

Usage: PILOT_RUN=val24 python -m src.data.build_subset_run --dst pilot130 --per-lang 10 [--langs ar bn ...]
Copies sample/labels/roles/mt/mt_q/qmt restricted to the selected qids and patches audit/mt_log SHAs
so that answer_v3.py / evaluate_v3.py work unchanged with PILOT_RUN=<dst>.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from src.common.common import ROOT, sha

DEFAULT_LANGS = ['ar', 'bn', 'el', 'fa', 'hi', 'ja', 'ko', 'ru', 'th', 'ur', 'zh', 'es', 'de']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='val24')
    ap.add_argument('--dst', required=True)
    ap.add_argument('--per-lang', type=int, default=10)
    ap.add_argument('--langs', nargs='*', default=DEFAULT_LANGS)
    args = ap.parse_args()
    src = ROOT / 'runs' / args.src
    dst = ROOT / 'runs' / args.dst
    dst.mkdir(parents=True, exist_ok=True)

    sample = json.loads((src / 'sample.json').read_bytes())
    chosen = []
    counts = Counter()
    for row in sample:
        lang = row.get('question_language')
        if lang in args.langs and counts[lang] < args.per_lang:
            chosen.append(row)
            counts[lang] += 1
    qids = [r['id'] for r in chosen]
    qset = set(qids)
    print('subset:', len(qids), dict(sorted(counts.items())))

    def dump(name, obj):
        (dst / name).write_bytes(json.dumps(obj, ensure_ascii=False).encode('utf-8'))

    dump('sample.json', chosen)
    labels = json.loads((src / 'labels.json').read_bytes())
    dump('labels.json', {q: labels[q] for q in qids})
    roles = json.loads((src / 'roles_v2.json').read_bytes())
    dump('roles_v2.json', {q: roles[q] for q in qids if q in roles})
    for name in ('mt.json', 'mt_q.json'):
        d = json.loads((src / name).read_bytes())
        dump(name, {q: d[q] for q in qids if q in d})
    qmt = json.loads((src / 'qmt.json').read_bytes())
    dump('qmt.json', {q: qmt[q] for q in qids if q in qmt})

    audit = json.loads((src / 'audit.json').read_bytes())
    audit['sample_sha'] = sha(dst / 'sample.json')
    audit['labels_sha'] = sha(dst / 'labels.json')
    audit['n_sample'] = len(qids)
    audit['subset_of'] = args.src
    dump('audit.json', audit)
    mt_log = json.loads((src / 'mt_log.json').read_bytes())
    mt_log.update(mt_sha=sha(dst / 'mt.json'), mt_q_sha=sha(dst / 'mt_q.json'), qmt_sha=sha(dst / 'qmt.json'),
                  sample_sha=sha(dst / 'sample.json'), n=len(qids), subset_of=args.src)
    dump('mt_log.json', mt_log)
    print('built', dst)


if __name__ == '__main__':
    main()
