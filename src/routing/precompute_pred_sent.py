"""Precompute label-free sentence-level rankings inside RALA's predicted answer paragraph (val24).

Uses frozen train-only RALA scorer (`ra_alloc_model.pkl`) to pick the predicted answer paragraph
`a_pid` (ZERO val24 labels), then ranks sentences inside `a_pid` by cosine similarity with the
question using `intfloat/multilingual-e5-small`.

Writes `runs/val24/pred_ra_sent_units.json` storing top-1, top-2, top-3 sentence unit IDs and
reports (purely diagnostically) gold supporting sentence recall and average MT token cost.
"""
import json
import pickle
import time
from pathlib import Path
import numpy as np

from src.common.common import ROOT, RUN, load, save
from src.common.models import open_model
from src.routing.ra_features import build_candidate_features
from src.routing.roles import encode_texts


def main():
    t0 = time.perf_counter()
    sample = load('sample.json')
    roles = load('roles_v2.json')
    mt_q = load('mt_q.json')
    mt = load('mt.json')
    labels = load('labels.json')

    with open(ROOT / 'models/routing/ra_alloc_model.pkl', 'rb') as fh:
        mdl = pickle.load(fh)
    etok, emodel = open_model('e5')

    out = {}
    stats = {k: dict(toks=[], gold_any=0, gold_all=0, para_hit=0) for k in (1, 2, 3)}
    for idx, row in enumerate(sample, 1):
        qid = row['id']
        qlang = row['question_language']
        pmap = {p['paragraph_id']: p for p in row['candidates']}
        role = roles.get(qid)
        pids_c, X = build_candidate_features(row, role)
        sa = mdl['answer'].predict_proba(np.asarray(X, dtype=np.float64))[:, 1].tolist()
        ia = max(range(len(pids_c)), key=lambda i: (sa[i], -i))
        a_pid = pids_c[ia]
        para = pmap[a_pid]
        sents = para.get('sentences') or []
        bank = mt[qid] if qlang == 'en' else mt_q[qid]

        if sents:
            t_s = time.perf_counter()
            texts = [f"query: {row['question']}"] + [f"passage: {s}" for s in sents]
            embs = encode_texts(etok, emodel, texts)
            q_emb = embs[0]
            s_embs = embs[1:]
            sims = [float(np.dot(q_emb, se)) for se in s_embs]
            e5_sent_ms = round((time.perf_counter() - t_s) * 1000.0, 2)
            order = sorted(range(len(sents)), key=lambda j: (-sims[j], j))
        else:
            sims, order, e5_sent_ms = [], [], 0.0

        ranked_units = [f'{a_pid}.{j}' for j in order if f'{a_pid}.{j}' in bank]
        out[qid] = dict(
            a_pid=a_pid,
            ranked_units=ranked_units,
            top1=ranked_units[:1],
            top2=ranked_units[:2],
            top3=ranked_units[:3],
            e5_sent_ms=e5_sent_ms,
        )

        # Diagnostic only (never used for selection)
        lab = labels[qid]
        gold_ans_sents = {u for u in lab['support'] if u.split('.')[0] == lab['answer_doc']}
        for k in (1, 2, 3):
            chosen = set(ranked_units[:k])
            tok = sum(bank[u]['src'] for u in chosen if u in bank)
            stats[k]['toks'].append(tok)
            if a_pid == lab['answer_doc']:
                stats[k]['para_hit'] += 1
            if chosen & gold_ans_sents:
                stats[k]['gold_any'] += 1
            if gold_ans_sents and gold_ans_sents.issubset(chosen):
                stats[k]['gold_all'] += 1

        if idx % 200 == 0 or idx == len(sample):
            print(f'  {idx}/{len(sample)} ({time.perf_counter()-t0:.1f}s)', flush=True)

    save('pred_ra_sent_units.json', out)
    n = len(sample)
    print(f'Saved runs/{RUN.name}/pred_ra_sent_units.json (n={n}, wall={time.perf_counter()-t0:.1f}s)')
    for k in (1, 2, 3):
        s = stats[k]
        print(f'  top-{k}: avg_mt_src_tok={np.mean(s["toks"]):.1f} | para_hit={100*s["para_hit"]/n:.1f}% '
              f'| gold_sent_any={100*s["gold_any"]/n:.1f}% | gold_sent_all={100*s["gold_all"]/n:.1f}%')


if __name__ == '__main__':
    main()
