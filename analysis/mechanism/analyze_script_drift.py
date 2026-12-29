"""Mechanism analysis: answer-language (script) drift under translation-budget policies.

For questions in non-Latin-script languages, measures whether the reader's predicted answer is written
in the question language's expected script (script match) or drifts to Latin script (typically English,
violating the "answer in the same language as the question" instruction).  Reports per-policy rates,
their relation to Ans F1, and a per-language breakdown.

Usage: PILOT_RUN=val24 python -m analysis.mechanism.analyze_script_drift --model qwen15b
"""
import argparse
import collections
import json
import unicodedata
from pathlib import Path

from src.common.common import ROOT, RUN, load, save

EXP_SCRIPT = {
    'zh': ('CJK',), 'ja': ('CJK',), 'ko': ('HANGUL',), 'ar': ('ARABIC',), 'fa': ('ARABIC',),
    'ur': ('ARABIC',), 'hi': ('DEVANAGARI',), 'bn': ('BENGALI',), 'ru': ('CYRILLIC',),
    'el': ('GREEK',), 'th': ('THAI',),
}
NON_LATIN = sorted(EXP_SCRIPT)


def script_counts(s):
    c = collections.Counter()
    for ch in s or '':
        if not ch.isalpha():
            continue
        try:
            nm = unicodedata.name(ch)
        except ValueError:
            continue
        c[nm.split()[0]] += 1
    return c


def script_stats(ans, qlang):
    sc = script_counts(ans)
    allc = sum(sc.values())
    if allc == 0:
        return None, None
    exp = EXP_SCRIPT[qlang]
    has = sum(v for k, v in sc.items() if k in exp)
    return (1.0 if has / allc >= 0.5 else 0.0), (1.0 if all(k == 'LATIN' for k in sc) else 0.0)


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float('nan')
    mx = sum(xs) / n
    my = sum(ys) / n
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    if sx < 1e-12 or sy < 1e-12:
        return float('nan')
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='qwen15b')
    ap.add_argument('--policies', nargs='*', default=None)
    args = ap.parse_args()
    sample = load('sample.json')
    labels = load('labels.json')
    qlang = {r['id']: labels[r['id']]['question_language'] for r in sample}
    nl_rows = [r for r in sample if qlang[r['id']] in EXP_SCRIPT]
    pred_dir = RUN / f'preds_v3_{args.model}'
    per_item_path = RUN / f'per_item_eval_v3_{args.model}.json'
    per_item = json.loads(per_item_path.read_bytes()) if per_item_path.is_file() else {}
    pols = args.policies or sorted(p.stem for p in pred_dir.glob('*.json'))
    pols = [p for p in pols if (pred_dir / f'{p}.json').is_file()]

    out = {'model': args.model, 'run': RUN.name, 'n_nonlatin': len(nl_rows), 'policies': {}, 'per_language': {}}
    for pol in pols:
        recs = json.loads((pred_dir / f'{pol}.json').read_bytes())['records']
        sm = []
        lo = []
        f1s = []
        for r in nl_rows:
            q = r['id']
            m, l = script_stats(recs[q]['pred_answer'], qlang[q])
            if m is None:
                continue
            sm.append(m)
            lo.append(l)
            if pol in per_item and q in per_item[pol]:
                f1s.append(per_item[pol][q]['ans_f1'])
        if not sm:
            continue
        entry = dict(
            n=len(sm),
            script_match=round(sum(sm) / len(sm), 4),
            latin_only=round(sum(lo) / len(lo), 4),
            n_empty=len(nl_rows) - len(sm),
        )
        if len(f1s) == len(sm):
            entry['ans_f1_nonlatin'] = round(sum(f1s) / len(f1s), 4)
            entry['f1_when_script_match'] = round(sum(f for f, m in zip(f1s, sm) if m > 0.5) / max(sum(sm), 1), 4)
            entry['f1_when_latin_only'] = round(sum(f for f, m in zip(f1s, lo) if m > 0.5) / max(sum(lo), 1), 4)
            entry['corr_scriptmatch_f1_item'] = round(pearson(sm, f1s), 4)
        out['policies'][pol] = entry

    for lang in NON_LATIN:
        lrows = [r for r in nl_rows if qlang[r['id']] == lang]
        if not lrows:
            continue
        d = {}
        for pol in pols:
            recs = json.loads((pred_dir / f'{pol}.json').read_bytes())['records']
            vals = [script_stats(recs[r['id']]['pred_answer'], lang) for r in lrows]
            vals = [v for v in vals if v[0] is not None]
            if vals:
                d[pol] = dict(n=len(lrows), script_match=round(sum(v[0] for v in vals) / len(vals), 4),
                              latin_only=round(sum(v[1] for v in vals) / len(vals), 4))
        out['per_language'][lang] = d

    save(f'script_drift_{args.model}.json', out)

    # Markdown section
    L = [f'## Answer-language (script) drift on non-Latin question languages (`{args.model}`, n={len(nl_rows)})', '']
    L.append('| Policy | script match | Latin-only answer | Ans F1 (non-Latin) | F1 when script match | F1 when Latin-only | item corr(script match, F1) |')
    L.append('|---|---:|---:|---:|---:|---:|---:|')
    order = sorted(out['policies'].items(), key=lambda kv: -kv[1]['script_match'])
    for pol, e in order:
        L.append('| `{}` | {:.1f}% | {:.1f}% | {:.1f}% | {:.1f}% | {:.1f}% | {:+.3f} |'.format(
            pol, 100 * e['script_match'], 100 * e['latin_only'],
            100 * e.get('ans_f1_nonlatin', float('nan')), 100 * e.get('f1_when_script_match', float('nan')),
            100 * e.get('f1_when_latin_only', float('nan')), e.get('corr_scriptmatch_f1_item', float('nan'))))
    L.append('')
    L.append('Per-language script match (selected policies):')
    L.append('')
    sel = [p for p in ('none', 'all_en', 'all_q', 'oracle_answer_en', 'oracle_answer_q', 'oracle_bridge_q',
                       'oracle_both_q', 'pred_ra_alloc') if any(p in out['per_language'][l] for l in out['per_language'])]
    L.append('| Lang | n | ' + ' | '.join(f'`{p}`' for p in sel) + ' |')
    L.append('|---|---:|' + '---:|' * len(sel))
    for lang in NON_LATIN:
        if lang not in out['per_language']:
            continue
        d = out['per_language'][lang]
        n = next(iter(d.values()))['n']
        L.append(f'| {lang} | {n} | ' + ' | '.join(
            f"{100 * d[p]['script_match']:.1f}%" if p in d else '-' for p in sel) + ' |')
    L.append('')
    (RUN / f'REPORT_SCRIPT_DRIFT_{args.model}.md').write_text('\n'.join(L), encoding='utf-8')
    print(f'Saved script_drift_{args.model}.json + REPORT_SCRIPT_DRIFT_{args.model}.md ({len(out["policies"])} policies)')
    for pol, e in order[:12]:
        print('  %-24s script_match %.1f%% latin_only %.1f%% f1 %.1f%% corr %+.3f' % (
            pol, 100 * e['script_match'], 100 * e['latin_only'], 100 * e.get('ans_f1_nonlatin', float('nan')),
            e.get('corr_scriptmatch_f1_item', float('nan'))))


if __name__ == '__main__':
    main()
