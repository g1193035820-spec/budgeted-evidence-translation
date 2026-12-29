"""Calibrate the allocation rule of the V3 allocator (pred_ra_alloc) on TRAIN-split reader outcomes.

Reads runs/train24/preds_v3_<model>/*.json for oracle/query policies run on the train split and
writes the rule fields (target_rule, include_bridge, q_en) into ra_alloc_params.json (preserving
the learned role-scorer weights produced by train_ra_alloc.py).

Never reads validation predictions or labels.
"""
import argparse
import json
from pathlib import Path
import statistics

from src.common.common import ROOT
from src.evaluation.evaluate_v3 import score_item_v3
from src.allocation.policies_v2 import LATIN_LANGS

TRAIN_RUN = ROOT / 'runs' / 'train24'
NEEDED = ['none', 'q_en', 'oracle_answer_en', 'oracle_answer_q', 'oracle_both_en', 'oracle_both_q',
          'oracle_bridge_en', 'all_en', 'all_q']


def mean(v):
    return statistics.mean(v) if v else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='qwen15b')
    ap.add_argument('--run-dir', default=str(TRAIN_RUN))
    args = ap.parse_args()
    base = Path(args.run_dir)
    sample = json.loads((base / 'sample.json').read_bytes())
    labels = json.loads((base / 'labels.json').read_bytes())
    pred_dir = base / f'preds_v3_{args.model}'
    preds = {}
    for pol in NEEDED:
        p = pred_dir / f'{pol}.json'
        if p.is_file():
            preds[pol] = json.loads(p.read_bytes())['records']
    missing = [p for p in NEEDED if p not in preds]
    print('available policies:', sorted(preds), 'missing:', missing, flush=True)

    qids = [r['id'] for r in sample]
    qlang = {r['id']: r['question_language'] for r in sample}
    q_nonlatin = {q: (qlang[q] != 'en' and qlang[q] not in LATIN_LANGS) for q in qids}
    scores = {}
    for pol, recs in preds.items():
        scores[pol] = {}
        for q in qids:
            sc = score_item_v3(recs[q], labels[q], qlang[q])
            sc['mt_src_tokens'] = recs[q].get('mt_src_tokens', 0.0)
            scores[pol][q] = sc

    def f1(pol, subset):
        return mean([scores[pol][q]['ans_f1'] for q in subset])

    def toks(pol, subset):
        return mean([scores[pol][q]['mt_src_tokens'] for q in subset])

    subsets = {
        'all': qids,
        'nonlatin': [q for q in qids if q_nonlatin[q]],
        'latin': [q for q in qids if not q_nonlatin[q]],
    }
    out = {'model': args.model, 'n': len(qids), 'subsets': {}}
    for sn, sub in subsets.items():
        row = {}
        for pol in sorted(scores):
            row[pol] = dict(ans_f1=round(f1(pol, sub), 4), mt_src_tokens=round(toks(pol, sub), 1))
        # channel decision: oracle_answer_q vs oracle_answer_en
        if 'oracle_answer_q' in scores and 'oracle_answer_en' in scores:
            row['delta_ans_q_minus_en'] = round(f1('oracle_answer_q', sub) - f1('oracle_answer_en', sub), 4)
        if 'oracle_both_q' in scores and 'oracle_both_en' in scores:
            row['delta_both_q_minus_en'] = round(f1('oracle_both_q', sub) - f1('oracle_both_en', sub), 4)
        out['subsets'][sn] = row

    # Rule 1: target channel
    dl = out['subsets']['nonlatin'].get('delta_ans_q_minus_en', 0.0)
    dt = out['subsets']['latin'].get('delta_ans_q_minus_en', 0.0)
    use_q_nl = dl > 0.0
    use_q_lat = dt > 0.0
    if use_q_nl and use_q_lat:
        target_rule = 'q'
    elif use_q_nl:
        target_rule = 'q_if_nonlatin'
    else:
        target_rule = 'en'

    # Rule 2: include bridge paragraph (compare both vs answer on the chosen channel per subset)
    deltas = []
    for sn, sub in subsets.items():
        if sn == 'all':
            continue
        ch = 'q' if ((sn == 'nonlatin' and use_q_nl) or (sn == 'latin' and use_q_lat)) else 'en'
        if f'oracle_both_{ch}' in scores and f'oracle_answer_{ch}' in scores:
            deltas.append(f1(f'oracle_both_{ch}', sub) - f1(f'oracle_answer_{ch}', sub))
    d_bridge = mean(deltas) if deltas else 0.0
    include_bridge = d_bridge > 0.0

    # Rule 3: question translation
    dq = []
    if 'q_en' in scores and 'none' in scores:
        dq.append(f1('q_en', qids) - f1('none', qids))
    out['q_en_vs_none_delta'] = round(dq[0], 4) if dq else None
    q_en = bool(dq and dq[0] > 0.0)

    out['rule'] = dict(target_rule=target_rule, include_bridge=include_bridge, q_en=q_en,
                       delta_answer_q_minus_en_nonlatin=round(dl, 4),
                       delta_answer_q_minus_en_latin=round(dt, 4),
                       delta_bridge_mean=round(d_bridge, 4))
    (ROOT / 'models/routing/ra_alloc_calibration.json').write_text(json.dumps(out, indent=1), encoding='utf-8')

    params_path = ROOT / 'configs/allocation/ra_alloc_params.json'
    params = json.loads(params_path.read_bytes()) if params_path.is_file() else {}
    params.update(dict(target_rule=target_rule, include_bridge=include_bridge, q_en=q_en,
                       calibration=out['rule'], calibration_source=str(base.relative_to(ROOT)),
                       calibration_model=args.model))
    params_path.write_text(json.dumps(params, indent=1), encoding='utf-8')
    print(json.dumps(out['rule'], indent=1))
    print('Updated', params_path)


if __name__ == '__main__':
    main()
