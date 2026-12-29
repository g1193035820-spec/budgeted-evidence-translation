"""Materialize the drift-triggered cascade as synthetic prediction files (exact offline replay).

For each non-Latin question-language item whose pass-1 (`none`) predicted answer violates the expected
script (script_stats match < 0.5), take the pass-2 policy's record (and its per-item mt_src_tokens);
otherwise keep the pass-1 record.  Pass-2 prompts are identical to the cached pass-2 policy prompts, so
this replay equals running the two-pass pipeline.

Usage: PILOT_RUN=val24 python -m src.inference.build_cascade_preds --model qwen15b --pass2 pred_ra_alloc oracle_answer_q ...
Writes preds_v3_<model>/cascade_<pass2>.json (requires policy names cascade_<pass2> in POLICY_SPECS_V3).
"""
import argparse
from src.allocation.accounting import include_first_pass
import json
from src.common.common import RUN, load, save, sha
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT, script_stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='qwen15b')
    ap.add_argument('--pass2', nargs='+', default=['pred_ra_alloc', 'oracle_answer_q', 'oracle_answer_sent_q', 'oracle_both_q'])
    args = ap.parse_args()
    pdir = RUN / f'preds_v3_{args.model}'
    none_obj = json.loads((pdir / 'none.json').read_bytes())
    base = none_obj['records']
    languages = {row['id']: row['question_language'] for row in load('sample.json')}
    triggered = {}
    for q, r in base.items():
        ql = languages[q]
        if ql in EXP_SCRIPT:
            m, _ = script_stats(r.get('pred_answer', '') or '', ql)
            if m is None or m < 0.5:
                triggered[q] = True
    print(f'triggered {len(triggered)} / {len(base)}')
    for p2 in args.pass2:
        f = pdir / f'{p2}.json'
        if not f.is_file():
            print('skip (missing)', p2); continue
        o2 = json.loads(f.read_bytes())
        r2 = o2['records']
        recs = {}
        for q, r in base.items():
            recs[q] = include_first_pass(r, r2[q]) if q in triggered else r
        out = dict(none_obj)
        out['policy'] = f'cascade_{p2}'
        out['category'] = 'deployable_method' if not p2.startswith('oracle_') else 'oracle_diagnostic'
        out['description'] = f'Replay: drift-triggered cascade, pass-2={p2}'
        out['records'] = recs
        out['parse_ok_count'] = sum(x['parse_ok'] for x in recs.values())
        out['qa_capped_count'] = sum(x['qa_capped'] for x in recs.values())
        out['max_prompt_tokens'] = max(x['prompt_tokens'] for x in recs.values())
        out['wall_seconds'] = None
        out['replay_inputs'] = {'none': sha(pdir / 'none.json'), p2: sha(f)}
        out['cache_hits'] = 0
        out['cache_misses'] = 0
        save(f'preds_v3_{args.model}/cascade_{p2}.json', out)
        print('wrote', f'preds_v3_{args.model}/cascade_{p2}.json')


if __name__ == '__main__':
    main()
