"""Candidate-level features for the V3 role- and language-aware translation-budget allocator.

Shared by the offline trainer (`train_ra_alloc.py`, train split only) and the deployable policy
(`policies_v3._select_ra_alloc`).  Uses ONLY public sample fields and the label-free role dict
(roles_v2.json).  Never reads labels.
"""
import math
import statistics

from src.allocation.policies_v2 import LATIN_LANGS

FEATURE_NAMES = [
    # raw-ish similarity signals
    'sim_q', 'sim_q_centered', 'sim_q_script_prior',
    'sim_h2_orig_joint', 'sim_h2_dyn_joint',
    'ent_orig_cent', 'ent_orig_raw', 'ent_mt_cent', 'ent_mt_raw',
    'title_bonus_orig', 'title_bonus_mt',
    # within-question z-scored signals
    'z_sim_q', 'z_sim_q_centered', 'z_sim_q_script_prior',
    'z_sim_h2_orig_joint', 'z_sim_h2_dyn_joint',
    'z_ent_orig_cent', 'z_ent_orig_raw', 'z_ent_mt_cent', 'z_ent_mt_raw',
    'z_nll_per_char', 'z_tok_fertility',
    # rank-normalised (0 = best among non-en candidates)
    'rk_sim_q', 'rk_sim_q_centered', 'rk_sim_q_script_prior',
    'rk_sim_h2_orig_joint', 'rk_sim_h2_dyn_joint',
    'rk_ent_orig_cent', 'rk_ent_orig_raw', 'rk_ent_mt_cent', 'rk_ent_mt_raw',
    # script / language match
    'is_latin', 'eq_q_lang',
    # router indicators
    'is_pred_centered_hop1', 'is_pred_script_top1', 'is_pred_hop1',
    'is_ent_mt_best_centered', 'is_ent_mt_best_script_prior',
    'is_ent_orig_best_centered', 'is_pred_hop2_dyn_joint',
    # question-level context
    'q_nonlatin', 'log_q_chars', 'n_non_en', 'n_non_latin_cand',
    # interactions
    'ix_centered_x_nonlatin', 'ix_entmt_x_nonlatin', 'ix_simq_x_nonlatin',
]


def _norm_text(s):
    import re
    import unicodedata
    s = unicodedata.normalize('NFKC', s or '').casefold()
    return ' '.join(re.findall(r'\w+', s))


def title_match_bonus(entity, title):
    ne = _norm_text(entity)
    nt = _norm_text(title)
    if len(ne) < 3 or len(nt) < 3:
        return 0.0
    if ne == nt:
        return 0.12
    if ne in nt or nt in ne:
        return 0.08
    et = set(ne.split())
    tt = set(nt.split())
    if et and tt:
        ov = len(et & tt) / min(len(et), len(tt))
        if ov >= 0.6:
            return 0.05
    return 0.0


def _z(vals):
    if len(vals) < 2:
        return [0.0] * len(vals)
    mu = statistics.mean(vals)
    sd = statistics.pstdev(vals)
    if sd < 1e-8:
        return [0.0] * len(vals)
    return [(v - mu) / sd for v in vals]


def _rank_norm(vals):
    n = len(vals)
    if n <= 1:
        return [0.0] * n
    order = sorted(range(n), key=lambda i: (-vals[i], i))
    out = [0.0] * n
    for pos, idx in enumerate(order):
        out[idx] = pos / (n - 1)
    return out


def build_candidate_features(row, role, pids=None):
    """Returns (pids, X) where X is a list of feature lists aligned with pids."""
    cands = row['candidates']
    pmap = {p['paragraph_id']: p for p in cands}
    if pids is None:
        pids = [p['paragraph_id'] for p in cands if p['language_code'] != 'en']
    qlang = row.get('question_language', 'en')
    q_nonlatin = 1.0 if (qlang != 'en' and qlang not in LATIN_LANGS) else 0.0

    def g(d, pid, default=0.0):
        if isinstance(d, dict):
            v = d.get(pid, default)
            try:
                return float(v)
            except Exception:
                return default
        return default

    sim_q = [g(role.get('sim_q'), pid) for pid in pids]
    sim_qc = [g(role.get('sim_q_centered'), pid) for pid in pids]
    sim_qsp = [g(role.get('sim_q_script_prior'), pid) for pid in pids]
    h2o = [g(role.get('sim_h2_orig_joint'), pid) for pid in pids]
    h2d = [g(role.get('sim_h2_dyn_joint'), pid) for pid in pids]
    ent_mt = role.get('ent_h2_from_cent1_mt') or {}
    ent_or = role.get('ent_h2_from_cent1_orig') or {}
    eoc = [g(ent_or.get('scores_centered'), pid) for pid in pids]
    eor = [g(ent_or.get('scores_raw'), pid) for pid in pids]
    emc = [g(ent_mt.get('scores_centered'), pid) for pid in pids]
    emr = [g(ent_mt.get('scores_raw'), pid) for pid in pids]
    luar = role.get('luar_ppl') or {}
    nllc = [float((luar.get(pid) or {}).get('nll_per_char', 0.0)) for pid in pids]
    fert = [float((luar.get(pid) or {}).get('tok_fertility', 0.0)) for pid in pids]
    be_or = (role.get('ent_cent1_orig') or {}).get('bridge_entity', '')
    be_mt = (role.get('ent_cent1_mt') or {}).get('bridge_entity', '')
    tbo = [title_match_bonus(be_or, pmap[pid].get('title', '')) for pid in pids]
    tbm = [title_match_bonus(be_mt, pmap[pid].get('title', '')) for pid in pids]

    zs = {
        'sim_q': _z(sim_q), 'sim_q_centered': _z(sim_qc), 'sim_q_script_prior': _z(sim_qsp),
        'h2o': _z(h2o), 'h2d': _z(h2d),
        'eoc': _z(eoc), 'eor': _z(eor), 'emc': _z(emc), 'emr': _z(emr),
        'nllc': _z(nllc), 'fert': _z(fert),
    }
    rk = {
        'sim_q': _rank_norm(sim_q), 'sim_q_centered': _rank_norm(sim_qc), 'sim_q_script_prior': _rank_norm(sim_qsp),
        'h2o': _rank_norm(h2o), 'h2d': _rank_norm(h2d),
        'eoc': _rank_norm(eoc), 'eor': _rank_norm(eor), 'emc': _rank_norm(emc), 'emr': _rank_norm(emr),
    }
    n_non_latin = sum(1 for pid in pids if pmap[pid]['language_code'] not in LATIN_LANGS)
    log_q = math.log1p(len(row.get('question', '')))

    X = []
    for i, pid in enumerate(pids):
        p = pmap[pid]
        is_lat = 1.0 if p['language_code'] in LATIN_LANGS else 0.0
        eq_q = 1.0 if p['language_code'] == qlang else 0.0
        feat = [
            sim_q[i], sim_qc[i], sim_qsp[i], h2o[i], h2d[i],
            eoc[i], eor[i], emc[i], emr[i], tbo[i], tbm[i],
            zs['sim_q'][i], zs['sim_q_centered'][i], zs['sim_q_script_prior'][i],
            zs['h2o'][i], zs['h2d'][i], zs['eoc'][i], zs['eor'][i], zs['emc'][i], zs['emr'][i],
            zs['nllc'][i], zs['fert'][i],
            rk['sim_q'][i], rk['sim_q_centered'][i], rk['sim_q_script_prior'][i],
            rk['h2o'][i], rk['h2d'][i], rk['eoc'][i], rk['eor'][i], rk['emc'][i], rk['emr'][i],
            is_lat, eq_q,
            1.0 if pid == role.get('pred_centered_hop1') else 0.0,
            1.0 if pid == role.get('pred_script_top1') else 0.0,
            1.0 if pid == role.get('pred_hop1') else 0.0,
            1.0 if pid == ent_mt.get('best_centered') else 0.0,
            1.0 if pid == ent_mt.get('best_script_prior') else 0.0,
            1.0 if pid == ent_or.get('best_centered') else 0.0,
            1.0 if pid == role.get('pred_hop2_dyn_joint') else 0.0,
            q_nonlatin, log_q, float(len(pids)), float(n_non_latin),
            zs['sim_q_centered'][i] * q_nonlatin,
            zs['emc'][i] * q_nonlatin,
            zs['sim_q'][i] * q_nonlatin,
        ]
        assert len(feat) == len(FEATURE_NAMES), (len(feat), len(FEATURE_NAMES))
        X.append(feat)
    return pids, X
