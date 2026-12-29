"""Training gains, held-out routing scores and cost/utility hulls for budget replay."""
import pickle
import numpy as np
from analysis.submission import VAL, read as load_json
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT, script_stats
from src.common.common import ROOT
from src.routing.ra_features import build_candidate_features

TRN = ROOT / 'runs' / 'train24'


def get_drift_map(run_dir, model):
    none_recs = load_json(run_dir / f'preds_v3_{model}' / 'none.json')['records']
    sample = {r['id']: r for r in load_json(run_dir / 'sample.json')}
    drift = {}
    nl = {}
    for qid, rec in none_recs.items():
        ql = sample[qid]['question_language']
        is_nl = ql in EXP_SCRIPT
        nl[qid] = is_nl
        if is_nl:
            m, _ = script_stats(rec.get('pred_answer', '') or '', ql)
            drift[qid] = 1 if (m is None or m < 0.5) else 0
        else:
            drift[qid] = 0
    nl_qids = [q for q, v in nl.items() if v]
    r_drift = float(np.mean([drift[q] for q in nl_qids])) if nl_qids else 0.0
    return drift, nl, r_drift


def calibrate_train_gains():
    """Estimate expected marginal F1 gains on train24 ONLY, stratified by (is_nonlatin, drifted_on_none)."""
    pe = load_json(TRN / 'per_item_eval_v3_qwen15b.json')
    drift, nl, r_trn = get_drift_map(TRN, 'qwen15b')
    qids = sorted(pe['none'].keys())
    strata = {}
    for key_nl in (False, True):
        for key_d in (0, 1):
            if not key_nl and key_d == 1:
                continue
            sub = [q for q in qids if nl[q] == key_nl and drift[q] == key_d]
            if not sub:
                continue
            g_ans = float(np.mean([pe['oracle_answer_q'][q]['ans_f1'] - pe['none'][q]['ans_f1'] for q in sub]))
            g_both = float(np.mean([pe['oracle_both_q'][q]['ans_f1'] - pe['none'][q]['ans_f1'] for q in sub]))
            g_brg = max(0.005, g_both - g_ans)
            strata[(key_nl, key_d)] = dict(n=len(sub), g_ans=max(0.01, g_ans), g_brg=g_brg, g_both=max(0.015, g_both))
    all_ans = float(np.mean([pe['oracle_answer_q'][q]['ans_f1'] - pe['none'][q]['ans_f1'] for q in qids]))
    all_both = float(np.mean([pe['oracle_both_q'][q]['ans_f1'] - pe['none'][q]['ans_f1'] for q in qids]))
    all_brg = max(0.005, all_both - all_ans)
    g_d1 = strata[(True, 1)]['g_ans']
    g_d0 = float(np.mean([pe['oracle_answer_q'][q]['ans_f1'] - pe['none'][q]['ans_f1'] for q in qids if drift[q] == 0]))
    gamma = max(0.0, (g_d1 / max(g_d0, 1e-4)) - 1.0)
    return dict(
        train_drift_rate=round(r_trn, 4),
        strata={f'nl{int(k[0])}_d{k[1]}': v for k, v in strata.items()},
        strata_raw=strata,
        mean_ans=all_ans,
        mean_brg=all_brg,
        mean_both=all_both,
        gamma_drift=round(gamma, 3),
    )


def compute_rala_probs_val24():
    """Score val24 candidates using the frozen train-only HGB scorer (no val24 labels)."""
    sample = load_json(VAL / 'sample.json')
    roles = load_json(VAL / 'roles_v2.json')
    with open(ROOT / 'models/routing/ra_alloc_model.pkl', 'rb') as fh:
        mdl = pickle.load(fh)
    probs = {}
    for row in sample:
        qid = row['id']
        role = roles.get(qid)
        if role is None:
            probs[qid] = dict(p_ans=0.5, p_brg=0.25)
            continue
        pids_c, X = build_candidate_features(row, role)
        Xn = np.asarray(X, dtype=np.float64)
        sa = mdl['answer'].predict_proba(Xn)[:, 1].tolist()
        sb = mdl['bridge'].predict_proba(Xn)[:, 1].tolist()
        ia = max(range(len(pids_c)), key=lambda i: (sa[i], -i))
        rem = [i for i in range(len(pids_c)) if i != ia]
        ib = max(rem, key=lambda i: (sb[i], -i)) if rem else ia
        # Candidate-normalized probabilities (calibrated to [0, 1] posterior)
        pa = float(sa[ia] / max(sum(sa), 1e-6))
        pb = float(sb[ib] / max(sum(sb), 1e-6))
        probs[qid] = dict(p_ans=pa, p_brg=pb, raw_ans=float(sa[ia]), raw_brg=float(sb[ib]))
    return probs


def _item_hull(pts):
    pts = sorted(pts, key=lambda x: (x['cost'], -x['score']))
    clean = [pts[0]]
    for pt in pts[1:]:
        if pt['cost'] <= clean[-1]['cost'] + 1e-9:
            continue
        if pt['score'] <= clean[-1]['score'] + 1e-12:
            continue
        clean.append(pt)
    hull = []
    for pt in clean:
        while len(hull) >= 2:
            p0, p1 = hull[-2], hull[-1]
            s1 = (p1['score'] - p0['score']) / max(p1['cost'] - p0['cost'], 1e-9)
            s2 = (pt['score'] - p1['score']) / max(pt['cost'] - p1['cost'], 1e-9)
            if s2 >= s1:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull
