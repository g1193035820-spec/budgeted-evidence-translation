"""Symmetric Kitagawa decomposition of answer-score differences on pairs
where the output script can be classified in both conditions."""
import argparse
import json
import sys
from pathlib import Path

from src.common.common import RUN, load, save
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT, script_stats

PAIRS = [
    ('oracle_answer_q', 'oracle_answer_en'),
    ('oracle_both_q', 'oracle_both_en'),
    ('all_q', 'all_en'),
    ('pred_ra_alloc', 'pred_ra_alloc_en'),
    ('oracle_answer_sent_q', 'oracle_answer_sent_en'),
]


def decompose(model):
    sample = load('sample.json')
    labels = load('labels.json')
    qlang = {r['id']: labels[r['id']]['question_language'] for r in sample}
    nl = [r['id'] for r in sample if qlang[r['id']] in EXP_SCRIPT]
    per_item = json.loads((RUN / f'per_item_eval_v3_{model}.json').read_bytes())
    pred_dir = RUN / f'preds_v3_{model}'

    out = {'model': model, 'n_nonlatin': len(nl), 'pairs': {}}
    for a, b in PAIRS:
        pa, pb = pred_dir / f'{a}.json', pred_dir / f'{b}.json'
        if not (pa.is_file() and pb.is_file()):
            continue
        ra = json.loads(pa.read_bytes())['records']
        rb = json.loads(pb.read_bytes())['records']
        rows = []
        for q in nl:
            sa, la = script_stats(ra[q]['pred_answer'], qlang[q])
            sb, lb = script_stats(rb[q]['pred_answer'], qlang[q])
            if sa is None or sb is None:
                continue
            fa = per_item[a][q]['ans_f1']
            fb = per_item[b][q]['ans_f1']
            rows.append((fa, fb, sa, sb, la, lb))
        if not rows:
            continue
        n = len(rows)
        mean = lambda xs: sum(xs) / len(xs) if xs else float('nan')

        def cond(idx, key):
            sel = [r for r in rows if r[idx] == key]
            return len(sel), mean([r[0] for r in sel]), mean([r[1] for r in sel])

        both_match = [(r[0], r[1]) for r in rows if r[2] > 0.5 and r[3] > 0.5]
        a_match_b_not = [(r[0], r[1]) for r in rows if r[2] > 0.5 and r[3] < 0.5]
        b_match_a_not = [(r[0], r[1]) for r in rows if r[2] < 0.5 and r[3] > 0.5]
        neither = [(r[0], r[1]) for r in rows if r[2] < 0.5 and r[3] < 0.5]
        tot_a = mean([r[0] for r in rows])
        tot_b = mean([r[1] for r in rows])
        pm_a = mean([r[2] for r in rows])
        pm_b = mean([r[3] for r in rows])
        # Descriptive symmetric Kitagawa decomposition on jointly classifiable outputs.
        # E[F1] = sum_s P(s) E[F1|s] over strata s = script match / not.
        strata = {}
        for name, key in (('match', 1.0), ('nomatch', 0.0)):
            na = sum(1 for r in rows if r[2] == key)
            nb = sum(1 for r in rows if r[3] == key)
            fa_ = mean([r[0] for r in rows if r[2] == key])
            fb_ = mean([r[1] for r in rows if r[3] == key])
            strata[name] = dict(p_a=na / n, p_b=nb / n, f1_a=fa_, f1_b=fb_)
        comp_effect = ((strata['match']['p_a'] - strata['match']['p_b'])
                       * 0.5 * (strata['match']['f1_a'] + strata['match']['f1_b'])
                       + (strata['nomatch']['p_a'] - strata['nomatch']['p_b'])
                       * 0.5 * (strata['nomatch']['f1_a'] + strata['nomatch']['f1_b']))
        rate_effect = sum(0.5 * (s['p_a'] + s['p_b']) * (s['f1_a'] - s['f1_b'])
                          for s in strata.values())
        if abs(comp_effect + rate_effect - (tot_a - tot_b)) > 1e-10:
            raise ArithmeticError('Symmetric Kitagawa components must add to the observed gap')
        out['pairs'][f'{a}__vs__{b}'] = dict(
            n=n, f1_a=round(tot_a, 4), f1_b=round(tot_b, 4), delta=round(tot_a - tot_b, 4),
            script_match_a=round(pm_a, 4), script_match_b=round(pm_b, 4),
            both_match=dict(n=len(both_match), f1_a=round(mean([x[0] for x in both_match]), 4),
                            f1_b=round(mean([x[1] for x in both_match]), 4)) if both_match else None,
            a_match_b_not=dict(n=len(a_match_b_not), f1_a=round(mean([x[0] for x in a_match_b_not]), 4),
                               f1_b=round(mean([x[1] for x in a_match_b_not]), 4)) if a_match_b_not else None,
            b_match_a_not=dict(n=len(b_match_a_not), f1_a=round(mean([x[0] for x in b_match_a_not]), 4),
                               f1_b=round(mean([x[1] for x in b_match_a_not]), 4)) if b_match_a_not else None,
            neither=dict(n=len(neither), f1_a=round(mean([x[0] for x in neither]), 4),
                         f1_b=round(mean([x[1] for x in neither]), 4)) if neither else None,
            kitagawa=dict(composition=round(comp_effect, 4), within_rate=round(rate_effect, 4),
                          total=round(comp_effect + rate_effect, 4), observed=round(tot_a - tot_b, 4)),
        )

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='qwen15b')
    args = ap.parse_args()
    out = decompose(args.model)
    nl = range(out['n_nonlatin'])
    save(f'mediation_{args.model}.json', out)
    L = [f'## Script-consistency mediation of H3 (`{args.model}`, non-Latin questions n={len(nl)})', '']
    for k, v in out['pairs'].items():
        L.append(f'### `{k}`')
        L.append(f"- ΔF1 = {100 * v['delta']:+.1f} pts; script match {100 * v['script_match_a']:.1f}% vs "
                 f"{100 * v['script_match_b']:.1f}%")
        L.append(f"- Kitagawa: composition (strata share shift) = {100 * v['kitagawa']['composition']:+.1f} pts, "
                 f"within-stratum = {100 * v['kitagawa']['within_rate']:+.1f} pts")
        for key in ('both_match', 'a_match_b_not', 'b_match_a_not', 'neither'):
            if v.get(key):
                d = v[key]
                L.append(f"- {key}: n={d['n']} F1 {100 * d['f1_a']:.1f} (a) vs {100 * d['f1_b']:.1f} (b)")
        L.append('')
    (RUN / f'REPORT_MEDIATION_{args.model}.md').write_text('\n'.join(L) + '\n', encoding='utf-8')
    print(f'Saved mediation_{args.model}.json; pairs: {list(out["pairs"])}')
    for k, v in out['pairs'].items():
        print(f"  {k:52s} delta {100 * v['delta']:+5.1f}  match {100 * v['script_match_a']:5.1f} vs {100 * v['script_match_b']:5.1f}"
              f"  comp {100 * v['kitagawa']['composition']:+5.1f}  within {100 * v['kitagawa']['within_rate']:+5.1f}")


if __name__ == '__main__':
    main()
