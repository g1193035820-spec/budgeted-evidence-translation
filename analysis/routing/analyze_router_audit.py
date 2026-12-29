"""RALA Router Audit: stratified recall, posterior calibration (ECE/AUC), and feature-group importance on val24.

Pure CPU (uses sklearn/numpy only; zero GPU contention).
Reads: ra_alloc_model.pkl, runs/val24/{sample.json, labels.json, roles_v2.json}.
Writes results/router_audit.json.
"""
import json
import pickle
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from src.common.common import ROOT, RUN, load
from src.routing.ra_features import FEATURE_NAMES, build_candidate_features
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT

FEATURE_GROUPS = {
    '1-hop E5 Query-Para Sim': [
        'sim_q', 'sim_q_centered', 'sim_q_script_prior',
        'z_sim_q', 'z_sim_q_centered', 'z_sim_q_script_prior',
        'rk_sim_q', 'rk_sim_q_centered', 'rk_sim_q_script_prior',
        'is_pred_centered_hop1', 'is_pred_script_top1', 'is_pred_hop1',
        'ix_centered_x_nonlatin', 'ix_simq_x_nonlatin',
    ],
    '2-hop Entity Chain & Joint': [
        'sim_h2_orig_joint', 'sim_h2_dyn_joint',
        'ent_orig_cent', 'ent_orig_raw', 'ent_mt_cent', 'ent_mt_raw',
        'z_sim_h2_orig_joint', 'z_sim_h2_dyn_joint',
        'z_ent_orig_cent', 'z_ent_orig_raw', 'z_ent_mt_cent', 'z_ent_mt_raw',
        'rk_sim_h2_orig_joint', 'rk_sim_h2_dyn_joint',
        'rk_ent_orig_cent', 'rk_ent_orig_raw', 'rk_ent_mt_cent', 'rk_ent_mt_raw',
        'is_ent_mt_best_centered', 'is_ent_mt_best_script_prior',
        'is_ent_orig_best_centered', 'is_pred_hop2_dyn_joint',
        'ix_entmt_x_nonlatin',
    ],
    'Bridge Entity Title Match': ['title_bonus_orig', 'title_bonus_mt'],
    'Language & Script Prior': ['is_latin', 'eq_q_lang', 'q_nonlatin', 'log_q_chars', 'n_non_en', 'n_non_latin_cand'],
    'LUAR PPL & Fertility': ['z_nll_per_char', 'z_tok_fertility'],
}

RESOURCE_TIERS = {
    'High-resource (10 langs)': {'zh', 'ja', 'ru', 'de', 'es', 'fr', 'it', 'pt', 'nl', 'pl'},
    'Mid-resource (10 langs)': {'ar', 'ko', 'tr', 'vi', 'id', 'sv', 'hi', 'fa', 'el', 'th'},
    'Low-resource (3 langs: bn,ur,sw)': {'bn', 'ur', 'sw'},
    'English (en)': {'en'},
    'Chinese spotlight (zh)': {'zh'},
}


def compute_ece(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if np.any(m):
            ece += (np.sum(m) / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return float(ece)


def eval_routing(items, sa_all, sb_all):
    ans1 = brg1 = ans_p = brg_p = both_p = 0
    top_pa, top_ya = [], []
    top_pb, top_yb = [], []
    n = len(items)
    for it, sa, sb in zip(items, sa_all, sb_all):
        pids = it['pids']
        ia = int(np.argmax(sa))
        rem = [i for i in range(len(pids)) if i != ia]
        ib = max(rem, key=lambda i: (sb[i], -i)) if rem else ia
        pa_pid, pb_pid = pids[ia], pids[ib]
        pair = {pa_pid, pb_pid}
        a_gold, b_gold = it['a_gold'], it['b_gold']
        ans1 += int(pa_pid == a_gold)
        brg1 += int(pb_pid == b_gold)
        ans_p += int(a_gold in pair)
        brg_p += int(b_gold in pair)
        both_p += int(a_gold in pair and b_gold in pair)
        pa_norm = float(sa[ia] / max(float(np.sum(sa)), 1e-9))
        pb_norm = float(sb[ib] / max(float(np.sum(sb)), 1e-9))
        top_pa.append(pa_norm)
        top_ya.append(1.0 if pa_pid == a_gold else 0.0)
        top_pb.append(pb_norm)
        top_yb.append(1.0 if pb_pid == b_gold else 0.0)
    return dict(
        n=n,
        ans_top1=round(100.0 * ans1 / n, 2),
        brg_top1=round(100.0 * brg1 / n, 2),
        ans_in_pair=round(100.0 * ans_p / n, 2),
        brg_in_pair=round(100.0 * brg_p / n, 2),
        both_in_pair=round(100.0 * both_p / n, 2),
        top1_pa=top_pa, top1_ya=top_ya, top1_pb=top_pb, top1_yb=top_yb,
    )


def main():
    sample = load('sample.json')
    labels = load('labels.json')
    roles = load('roles_v2.json')
    with open(ROOT / 'models/routing/ra_alloc_model.pkl', 'rb') as fh:
        mdl = pickle.load(fh)

    items = []
    X_rows = []
    ya_flat, yb_flat = [], []
    slices = []
    offset = 0
    for row in sample:
        qid = row['id']
        role = roles.get(qid)
        if role is None:
            continue
        pids, X = build_candidate_features(row, role)
        if not pids:
            continue
        lab = labels[qid]
        items.append(dict(
            qid=qid, qlang=row['question_language'],
            is_nl=(row['question_language'] in EXP_SCRIPT),
            pids=pids, a_gold=lab['answer_doc'], b_gold=lab['bridge_doc'],
        ))
        X_rows.extend(X)
        for pid in pids:
            ya_flat.append(1 if pid == lab['answer_doc'] else 0)
            yb_flat.append(1 if pid == lab['bridge_doc'] else 0)
        slices.append((offset, offset + len(pids)))
        offset += len(pids)

    X_mat = np.asarray(X_rows, dtype=np.float64)
    ya_flat = np.asarray(ya_flat, dtype=np.int32)
    yb_flat = np.asarray(yb_flat, dtype=np.int32)

    pa_raw = mdl['answer'].predict_proba(X_mat)[:, 1]
    pb_raw = mdl['bridge'].predict_proba(X_mat)[:, 1]
    sa_all = [pa_raw[lo:hi] for lo, hi in slices]
    sb_all = [pb_raw[lo:hi] for lo, hi in slices]

    # Normalized candidate posteriors (exact B-RALA posterior formula)
    pa_norm_flat = np.concatenate([s / max(float(np.sum(s)), 1e-9) for s in sa_all])
    pb_norm_flat = np.concatenate([s / max(float(np.sum(s)), 1e-9) for s in sb_all])

    overall = eval_routing(items, sa_all, sb_all)

    # Calibration & discrimination metrics
    calib = dict(
        answer_raw_auc=round(float(roc_auc_score(ya_flat, pa_raw)), 4),
        answer_norm_auc=round(float(roc_auc_score(ya_flat, pa_norm_flat)), 4),
        answer_norm_ap=round(float(average_precision_score(ya_flat, pa_norm_flat)), 4),
        answer_raw_ece=round(compute_ece(ya_flat, pa_raw), 4),
        answer_norm_ece=round(compute_ece(ya_flat, pa_norm_flat), 4),
        answer_raw_brier=round(float(brier_score_loss(ya_flat, pa_raw)), 4),
        answer_norm_brier=round(float(brier_score_loss(ya_flat, pa_norm_flat)), 4),
        bridge_norm_auc=round(float(roc_auc_score(yb_flat, pb_norm_flat)), 4),
        bridge_norm_ece=round(compute_ece(yb_flat, pb_norm_flat), 4),
        top1_answer_ece=round(compute_ece(overall['top1_ya'], overall['top1_pa']), 4),
        top1_bridge_ece=round(compute_ece(overall['top1_yb'], overall['top1_pb']), 4),
    )

    # Quartile monotonicity check on top-1 normalized posterior p_hat_ans (drives B-RALA ranking!)
    pa_arr = np.asarray(overall['top1_pa'])
    ya_arr = np.asarray(overall['top1_ya'])
    q_edges = np.quantile(pa_arr, [0.0, 0.25, 0.5, 0.75, 1.0])
    quartiles = []
    for qi in range(4):
        lo, hi = q_edges[qi], q_edges[qi + 1]
        m = (pa_arr >= lo) & (pa_arr < hi if qi < 3 else pa_arr <= hi)
        quartiles.append(dict(
            quartile=f'Q{qi+1}',
            n=int(np.sum(m)),
            mean_p_hat=round(float(np.mean(pa_arr[m])), 3),
            emp_ans_top1=round(100.0 * float(np.mean(ya_arr[m])), 1),
        ))

    # Stratified recall
    strat = {}
    for name, pred in [
        ('All val24', lambda it: True),
        ('Non-Latin (11 langs)', lambda it: it['is_nl']),
        ('Latin non-EN (12 langs)', lambda it: (not it['is_nl']) and it['qlang'] != 'en'),
    ]:
        idxs = [i for i, it in enumerate(items) if pred(it)]
        r = eval_routing([items[i] for i in idxs], [sa_all[i] for i in idxs], [sb_all[i] for i in idxs])
        strat[name] = {k: v for k, v in r.items() if not k.startswith('top1_')}
    for tname, langs in RESOURCE_TIERS.items():
        idxs = [i for i, it in enumerate(items) if it['qlang'] in langs]
        if idxs:
            r = eval_routing([items[i] for i in idxs], [sa_all[i] for i in idxs], [sb_all[i] for i in idxs])
            strat[tname] = {k: v for k, v in r.items() if not k.startswith('top1_')}

    # Permutation feature-group importance on val24 (drop in ans_top1 / brg_top1 / AUC when permuting feature group)
    rng = np.random.default_rng(42)
    fidx = {f: i for i, f in enumerate(FEATURE_NAMES)}
    group_imp = {}
    for gname, flist in FEATURE_GROUPS.items():
        cols = [fidx[f] for f in flist]
        da1, db1, dauca, daucb = [], [], [], []
        for rep in range(5):
            Xp = X_mat.copy()
            perm = rng.permutation(len(Xp))
            for c in cols:
                Xp[:, c] = Xp[perm, c]
            pa_p = mdl['answer'].predict_proba(Xp)[:, 1]
            pb_p = mdl['bridge'].predict_proba(Xp)[:, 1]
            rp = eval_routing(items, [pa_p[lo:hi] for lo, hi in slices], [pb_p[lo:hi] for lo, hi in slices])
            da1.append(overall['ans_top1'] - rp['ans_top1'])
            db1.append(overall['brg_top1'] - rp['brg_top1'])
            dauca.append(calib['answer_raw_auc'] - float(roc_auc_score(ya_flat, pa_p)))
            daucb.append(float(roc_auc_score(yb_flat, pb_raw)) - float(roc_auc_score(yb_flat, pb_p)))
        group_imp[gname] = dict(
            n_feats=len(cols),
            drop_ans_top1=round(float(np.mean(da1)), 2),
            drop_brg_top1=round(float(np.mean(db1)), 2),
            drop_ans_auc=round(float(np.mean(dauca)), 4),
            drop_brg_auc=round(float(np.mean(daucb)), 4),
        )

    # Top individual features by permutation AUC drop (3 repeats each)
    indiv_ans, indiv_brg = [], []
    base_auca = float(roc_auc_score(ya_flat, pa_raw))
    base_aucb = float(roc_auc_score(yb_flat, pb_raw))
    for fname, c in fidx.items():
        da, db = [], []
        for _ in range(3):
            Xp = X_mat.copy()
            Xp[:, c] = Xp[rng.permutation(len(Xp)), c]
            da.append(base_auca - float(roc_auc_score(ya_flat, mdl['answer'].predict_proba(Xp)[:, 1])))
            db.append(base_aucb - float(roc_auc_score(yb_flat, mdl['bridge'].predict_proba(Xp)[:, 1])))
        indiv_ans.append((fname, round(float(np.mean(da)), 4)))
        indiv_brg.append((fname, round(float(np.mean(db)), 4)))
    indiv_ans.sort(key=lambda x: -x[1])
    indiv_brg.sort(key=lambda x: -x[1])

    out = dict(
        overall={k: v for k, v in overall.items() if not k.startswith('top1_')},
        calibration=calib,
        posterior_quartiles=quartiles,
        stratified=strat,
        group_importance=group_imp,
        top10_answer_features=indiv_ans[:10],
        top10_bridge_features=indiv_brg[:10],
    )
    from analysis.submission import OUT, write
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / 'router_audit.json', out)
    print('Router audit:', out['overall'])


if __name__ == '__main__':
    main()
