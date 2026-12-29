"""V3 Multilingual translation-budget allocation policies (24 question languages).

Channels:
  'en' : candidate units translated into English (mt.json)
  'q'  : candidate units translated into the question language L (mt_q.json; for L=en identical to 'en')
  q_en : question translated into English (qmt.json; non-English questions only)

Strict separation:
- Deployable / control / ceiling / random-paragraph / query_side policies NEVER receive labels.json.
- Oracle / token-matched / granularity / interference / query_evidence policies receive labels.json
  ONLY for unit selection (never in the QA prompt).
"""
from src.common.common import SEED, digest, require
from src.allocation.policies import para_unit_keys, para_src_tokens, select_token_matched_random, summarize_mt_cost
from src.allocation.policies_v2 import LATIN_LANGS

POLICY_SPECS_V3 = [
    # Controls & ceilings
    ('none', 'control', 'No translation'),
    ('all_en', 'ceiling', 'Translate all non-English paragraphs into English'),
    ('all_q', 'ceiling', 'Translate all paragraphs not already in question language L into L'),
    # Oracle role diagnostics (English target)
    ('oracle_bridge_en', 'oracle_diagnostic', 'Oracle: translate bridge_doc into English'),
    ('oracle_answer_en', 'oracle_diagnostic', 'Oracle: translate answer_doc into English'),
    ('oracle_both_en', 'oracle_diagnostic', 'Oracle: translate bridge_doc + answer_doc into English'),
    # Oracle target-language alignment
    ('oracle_answer_q', 'oracle_diagnostic', 'Oracle: translate answer_doc into question language L'),
    ('oracle_bridge_q', 'oracle_diagnostic', 'Exploratory: translate bridge_doc into question language L'),
    ('oracle_both_q', 'oracle_diagnostic', 'Oracle: translate bridge_doc + answer_doc into question language L'),
    # Query-side translation
    ('q_en', 'query_side', 'Translate question into English only (non-English questions)'),
    ('q_en_oracle_answer_en', 'query_evidence', 'Question->EN + oracle answer_doc->EN'),
    ('q_en_oracle_both_en', 'query_evidence', 'Question->EN + oracle both gold docs->EN'),
    # Granularity
    ('oracle_answer_sent_en', 'granularity', 'Oracle: translate gold supporting sentence(s) of answer_doc into EN'),
    ('oracle_answer_title_en', 'granularity', 'Oracle: translate title of answer_doc into EN'),
    ('oracle_answer_sent_q', 'granularity', 'Exploratory: translate gold supporting sentence(s) of answer_doc into question language L'),
    ('oracle_both_sents_en', 'granularity', 'Oracle: translate gold supporting sentences of both docs into EN'),
    ('oracle_answer_nonsupport_en', 'granularity_exploratory', 'Exploratory: translate answer_doc except its gold supporting sentence(s) into EN'),
    ('oracle_bridge_sent_en', 'granularity_exploratory', 'Exploratory: translate gold supporting sentence(s) of bridge_doc into EN'),
    ('oracle_answer_sent_title_en', 'granularity_exploratory', 'Exploratory: gold supporting sentence(s) + title of answer_doc into EN'),
    # Interference / dose-response
    ('oracle_both_plus_dist1_en', 'interference', 'Both gold + top-1 E5 non-gold distractor into EN'),
    ('oracle_both_plus_dist3_en', 'interference', 'Both gold + top-3 E5 non-gold distractors into EN'),
    ('all_minus_gold_en', 'interference', 'All non-English paragraphs except the two gold docs into EN'),
    ('oracle_both_plus_dist1_q', 'interference', 'Exploratory: both gold + top-1 E5 non-gold distractor into question language L'),
    ('all_minus_gold_q', 'interference', 'Exploratory: all paragraphs not in L except the two gold docs into L'),
    # Token-matched random controls
    ('random_tok_answer_en', 'random_token_matched', 'Random unit subset matching oracle_answer_en source tokens'),
    ('random_tok_bridge_en', 'random_token_matched', 'Random unit subset matching oracle_bridge_en source tokens'),
    # Random baseline
    ('random_2p', 'random_baseline', 'Randomly translate 2 non-English paragraphs into EN'),
    # Deployable baselines
    ('pred_script_top2', 'deployable_2p', 'Script-prior static E5 top-2 into EN'),
    ('pred_2hop_dyn', 'deployable_2p', 'Dynamic 2-hop E5 (V2) into EN'),
    ('pred_ent_script_2hop', 'deployable_2p', 'Explicit bridge-entity + script-prior 2-hop (V2) into EN'),
    # Proposed method (trained only on train split)
    ('pred_ra_alloc', 'deployable_method', 'Role- and language-aware budget allocator (trained on train split only)'),
    # Exploratory: label-free deployable policies in the aligned (question-language) channel
    ('pred_script_top2_q', 'deployable_2p_q', 'Exploratory: script-prior static E5 top-2 into question language L'),
    ('pred_2hop_dyn_q', 'deployable_2p_q', 'Exploratory: dynamic 2-hop E5 (V2) into question language L'),
    ('pred_ent_script_2hop_q', 'deployable_2p_q', 'Exploratory: explicit bridge-entity + script-prior 2-hop into question language L'),
    # Exploratory ablations of the proposed allocator (same learned scorer; one component removed)
    ('pred_ra_alloc_en', 'deployable_method_ablation', 'Ablation: allocator scorer but forced EN channel'),
    ('pred_ra_alloc_ans_q', 'deployable_method_ablation', 'Ablation: allocator scorer, answer paragraph only (no bridge)'),
    ('pred_ra_alloc_ans_en', 'deployable_method_ablation', 'Ablation: allocator scorer, answer paragraph only, forced EN channel'),
    ('pred_ra_alloc_v2', 'deployable_method', 'Allocator with joint pair rule (sa_i*sb_j + sa_j*sb_i), chosen by train-split CV'),
    # Mechanism: instruction language (system/user instructions translated into question language L; schema kept in EN)
    ('instrL_none', 'control', 'Mechanism: no evidence MT, instructions in question language L'),
    ('instrL_oracle_answer_q', 'oracle_diagnostic', 'Mechanism: oracle answer_doc->L + instructions in L'),
    ('instrL_oracle_both_q', 'oracle_diagnostic', 'Mechanism: oracle both gold->L + instructions in L'),
    ('instrL_pred_ra_alloc', 'deployable_method', 'Mechanism: RALA allocations + instructions in L'),
    ('self_support_q', 'deployable_method', 'Reader-guided two-pass: translate pass-1 cited support sentences to L'),
    ('self_support_en', 'deployable_method_ablation', 'Reader-guided two-pass: translate pass-1 cited support sentences to EN'),
    ('self_para_q', 'deployable_method', 'Reader-guided two-pass: translate paragraphs cited in pass-1 support to L'),
    ('self_para_en', 'deployable_method_ablation', 'Reader-guided two-pass: translate paragraphs cited in pass-1 support to EN'),
    # Replay (exact offline simulation) of the drift-triggered cascade: pass-1 none; on non-Latin questions
    # whose pass-1 answer violates the expected script, re-ask with pass-2 policy.
    ('cascade_pred_ra_alloc', 'deployable_method', 'Replay: drift-triggered cascade, pass-2 = pred_ra_alloc'),
    ('cascade_self_para_q', 'deployable_method', 'Replay: drift-triggered cascade, pass-2 = self_para_q (training-free)'),
    ('cascade_q_en', 'deployable_method', 'Replay: drift-triggered cascade, pass-2 = q_en (question-only translation)'),
    ('cascade_oracle_answer_q', 'oracle_diagnostic', 'Replay: drift-triggered cascade, pass-2 = oracle_answer_q'),
    ('cascade_oracle_answer_sent_q', 'oracle_diagnostic', 'Replay: drift-triggered cascade, pass-2 = oracle_answer_sent_q'),
    ('cascade_oracle_both_q', 'oracle_diagnostic', 'Replay: drift-triggered cascade, pass-2 = oracle_both_q'),
    ('instrL_oracle_answer_en', 'oracle_diagnostic', 'Mechanism: oracle answer_doc->EN + instructions in L'),
    ('instrL_oracle_both_en', 'oracle_diagnostic', 'Mechanism: oracle both gold->EN + instructions in L'),
    ('pred_ra_sent_q', 'deployable_method', 'Deployable sentence-level RALA: top-2 E5 sentences of predicted answer paragraph -> L'),
    ('cascade_pred_ra_sent_q', 'deployable_method', 'Replay: drift-triggered cascade, pass-2 = pred_ra_sent_q'),
]

CORE_POLICIES_V3 = [
    'none', 'all_en', 'all_q',
    'oracle_bridge_en', 'oracle_answer_en', 'oracle_both_en',
    'oracle_answer_q', 'oracle_bridge_q', 'oracle_both_q',
    'q_en', 'oracle_answer_sent_en', 'oracle_both_plus_dist1_en',
    'random_tok_answer_en', 'random_2p', 'pred_script_top2', 'pred_ent_script_2hop',
    'pred_ra_alloc',
]

ORACLE_CATEGORIES_V3 = {
    'oracle_diagnostic', 'random_token_matched', 'granularity', 'granularity_exploratory', 'interference', 'query_evidence',
}
DEPLOYABLE_CATEGORIES_V3 = {
    'control', 'ceiling', 'random_baseline', 'query_side', 'deployable_2p', 'deployable_2p_q', 'deployable_method',
    'deployable_method_ablation',
}


def bank_for(row, mt, mt_q, channel):
    qid = row['id']
    if channel == 'q' and row['question_language'] != 'en':
        return mt_q.get(qid, {})
    return mt[qid]


def _units_for_pids(pids, pmap, bank):
    units = set()
    for pid in pids:
        require(pid in pmap, f'Bad pid {pid}')
        units.update(para_unit_keys(pmap[pid], bank))
    return units


def _oracle_selection(policy, row, label, role, mt, mt_q):
    qid = row['id']
    qlang = row['question_language']
    pmap = {p['paragraph_id']: p for p in row['candidates']}
    b_pid, a_pid = label['bridge_doc'], label['answer_doc']
    res = dict(channel='en', q_en=False, router_ms=0.0)

    if policy in ('oracle_bridge_en', 'oracle_answer_en', 'oracle_both_en'):
        bank = mt[qid]
        if policy == 'oracle_bridge_en':
            pids = [b_pid]
        elif policy == 'oracle_answer_en':
            pids = [a_pid]
        else:
            pids = [b_pid, a_pid]
        return dict(res, units=_units_for_pids(pids, pmap, bank), pids=pids)

    if policy in ('oracle_answer_q', 'oracle_bridge_q', 'oracle_both_q'):
        channel = 'q' if qlang != 'en' else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        if policy == 'oracle_answer_q':
            pids = [a_pid]
        elif policy == 'oracle_bridge_q':
            pids = [b_pid]
        else:
            pids = [b_pid, a_pid]
        return dict(res, channel=channel, units=_units_for_pids(pids, pmap, bank), pids=pids)

    if policy in ('q_en_oracle_answer_en', 'q_en_oracle_both_en'):
        pids = [a_pid] if policy == 'q_en_oracle_answer_en' else [b_pid, a_pid]
        q_en = qlang != 'en'
        return dict(res, q_en=q_en, units=_units_for_pids(pids, pmap, mt[qid]), pids=pids)

    if policy == 'oracle_answer_sent_en':
        bank = mt[qid]
        units = {u for u in label['support'] if u.split('.')[0] == a_pid and u in bank}
        return dict(res, units=units, pids=sorted({u.split('.')[0] for u in units}))
    if policy == 'oracle_answer_sent_q':
        channel = 'q' if qlang != 'en' else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        units = {u for u in label['support'] if u.split('.')[0] == a_pid and u in bank}
        return dict(res, channel=channel, units=units, pids=sorted({u.split('.')[0] for u in units}))
    if policy == 'oracle_answer_title_en':
        bank = mt[qid]
        key = f'{a_pid}.title'
        units = {key} if key in bank else set()
        return dict(res, units=units, pids=sorted({u.split('.')[0] for u in units}))
    if policy == 'oracle_both_sents_en':
        bank = mt[qid]
        units = {u for u in label['support'] if u in bank}
        return dict(res, units=units, pids=sorted({u.split('.')[0] for u in units}))
    if policy == 'oracle_answer_nonsupport_en':
        bank = mt[qid]
        sup = {u for u in label['support'] if u.split('.')[0] == a_pid}
        units = {u for u in para_unit_keys(pmap[a_pid], bank) if u not in sup}
        return dict(res, units=units, pids=sorted({u.split('.')[0] for u in units}))
    if policy == 'oracle_bridge_sent_en':
        bank = mt[qid]
        units = {u for u in label['support'] if u.split('.')[0] == b_pid and u in bank}
        return dict(res, units=units, pids=sorted({u.split('.')[0] for u in units}))
    if policy == 'oracle_answer_sent_title_en':
        bank = mt[qid]
        units = {u for u in label['support'] if u.split('.')[0] == a_pid and u in bank}
        tk = f'{a_pid}.title'
        if tk in bank:
            units.add(tk)
        return dict(res, units=units, pids=sorted({u.split('.')[0] for u in units}))

    if policy in ('oracle_both_plus_dist1_en', 'oracle_both_plus_dist3_en'):
        bank = mt[qid]
        k = 1 if policy == 'oracle_both_plus_dist1_en' else 3
        dist = [pid for pid in role['ranked_non_en'] if pid not in (b_pid, a_pid)][:k]
        pids = [b_pid, a_pid] + dist
        return dict(res, units=_units_for_pids(pids, pmap, bank), pids=pids)
    if policy == 'oracle_both_plus_dist1_q':
        channel = 'q' if qlang != 'en' else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        dist = [pid for pid in role['ranked_non_en'] if pid not in (b_pid, a_pid)][:1]
        pids = [b_pid, a_pid] + dist
        return dict(res, channel=channel, units=_units_for_pids(pids, pmap, bank), pids=pids)
    if policy == 'all_minus_gold_q':
        channel = 'q' if qlang != 'en' else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        pids = [p['paragraph_id'] for p in row['candidates']
                if p['language_code'] != qlang and p['paragraph_id'] not in (b_pid, a_pid)]
        return dict(res, channel=channel, units=_units_for_pids(pids, pmap, bank), pids=pids)

    if policy == 'all_minus_gold_en':
        bank = mt[qid]
        pids = [p['paragraph_id'] for p in row['candidates']
                if p['language_code'] != 'en' and p['paragraph_id'] not in (b_pid, a_pid)]
        return dict(res, units=_units_for_pids(pids, pmap, bank), pids=pids)

    if policy in ('random_tok_answer_en', 'random_tok_bridge_en'):
        bank = mt[qid]
        gold_pid = a_pid if policy == 'random_tok_answer_en' else b_pid
        budget = para_src_tokens(pmap[gold_pid], bank)
        units = select_token_matched_random(row, bank, budget, policy)
        return dict(res, units=units, pids=sorted({u.split('.')[0] for u in units}))

    raise ValueError(f'Unknown oracle V3 policy: {policy}')


def _ra_alloc_params():
    """Load frozen allocator parameters (produced ONLY from train-split data)."""
    import json
    from src.common.common import ROOT
    path = ROOT / 'configs/allocation/ra_alloc_params.json'
    if path.is_file():
        return json.loads(path.read_bytes())
    return None


def _select_ra_alloc(row, role, mt, mt_q, params):
    """Role- and language-aware translation-budget allocator (H7).

    With frozen learned parameters (`ra_alloc_params.json`, trained on the train split only):
      * listwise linear scorers select the predicted answer paragraph (argmax P(answer)) and the
        predicted bridge paragraph (argmax P(bridge) among the remaining candidates);
      * the allocation rule (channel: English pivot vs question language L; whether to include the
        bridge paragraph; whether to translate the question) is calibrated on train-split reader
        outcomes (see calibrate_ra_alloc.py).
    Without parameters it falls back to the heuristic script-prior role rule.
    """
    qid = row['id']
    qlang = row['question_language']
    pmap = {p['paragraph_id']: p for p in row['candidates']}
    p = params or {}

    if p.get('mode') in ('learned_linear', 'learned_hgb') and role is not None:
        import numpy as np
        from src.common.common import ROOT
        from src.routing.ra_features import build_candidate_features
        pids_c, X = build_candidate_features(row, role)
        if p.get('mode') == 'learned_linear':
            mean = np.asarray(p['mean']); std = np.asarray(p['std'])
            wa = np.asarray(p['w_answer']); wb = np.asarray(p['w_bridge'])
            Xn = (np.asarray(X, dtype=np.float64) - mean) / std
            sa = (Xn @ wa).tolist()
            sb = (Xn @ wb).tolist()
        else:
            import pickle
            with open(ROOT / 'models/routing' / p.get('model_file', 'ra_alloc_model.pkl'), 'rb') as fh:
                m = pickle.load(fh)
            Xn = np.asarray(X, dtype=np.float64)
            sa = m['answer'].predict_proba(Xn)[:, 1].tolist()
            sb = m['bridge'].predict_proba(Xn)[:, 1].tolist()
        ia = max(range(len(pids_c)), key=lambda i: (sa[i], -i))
        a_pid = pids_c[ia]
        rem = [i for i in range(len(pids_c)) if i != ia]
        b_pid = pids_c[max(rem, key=lambda i: (sb[i], -i))] if rem else a_pid
        if p.get('pair_rule') == 'joint_prod' and len(pids_c) >= 2:
            # pair (i, j) maximising sa_i*sb_j + sa_j*sb_i (selected by train-split grouped CV,
            # see compare_pair_rules_cv.py / pair_rule_cv_report.json)
            k = len(pids_c)
            best, bi, bj = -1.0, 0, 1
            for i in range(k):
                for j in range(k):
                    if i == j:
                        continue
                    v = sa[i] * sb[j] + sa[j] * sb[i]
                    if v > best:
                        best, bi, bj = v, i, j
            if sa[bi] >= sa[bj]:
                a_pid, b_pid = pids_c[bi], pids_c[bj]
            else:
                a_pid, b_pid = pids_c[bj], pids_c[bi]
        router_ms = (
            role.get('e5_ms_static', 0.0) + role.get('e5_ms_titles', 0.0)
            + (role.get('ent_cent1_orig') or {}).get('ms', 0.0) + (role.get('ent_cent1_mt') or {}).get('ms', 0.0)
            + (role.get('ent_h2_from_cent1_orig') or {}).get('e5_ms', 0.0) + (role.get('ent_h2_from_cent1_mt') or {}).get('e5_ms', 0.0)
            + role.get('luar_ppl_ms', 0.0)
        )
    else:
        a_pid = role['ent_h2_from_cent1_mt']['best_script_prior']
        b_pid = role['pred_centered_hop1']
        router_ms = role.get('e5_ms_static', 0.0)

    include_bridge = p.get('include_bridge', True)
    q_translate = p.get('q_en', False) and qlang != 'en'
    target_rule = p.get('target_rule', 'en')

    if target_rule == 'q_if_nonlatin' and qlang != 'en' and qlang not in LATIN_LANGS:
        channel = 'q'
    elif target_rule == 'q' and qlang != 'en':
        channel = 'q'
    else:
        channel = 'en'
    bank = bank_for(row, mt, mt_q, channel)

    pids = [a_pid]
    if include_bridge and b_pid != a_pid:
        pids.append(b_pid)
    units = _units_for_pids(pids, pmap, bank)
    return dict(units=units, pids=pids, channel=channel, q_en=q_translate, router_ms=router_ms)


ORACLE_POLICY_NAMES = {
    'oracle_bridge_en', 'oracle_answer_en', 'oracle_both_en',
    'oracle_answer_q', 'oracle_bridge_q', 'oracle_both_q',
    'q_en_oracle_answer_en', 'q_en_oracle_both_en',
    'oracle_answer_sent_en', 'oracle_answer_sent_q', 'oracle_answer_title_en', 'oracle_both_sents_en',
    'oracle_answer_nonsupport_en', 'oracle_bridge_sent_en', 'oracle_answer_sent_title_en',
    'oracle_both_plus_dist1_en', 'oracle_both_plus_dist3_en', 'all_minus_gold_en',
    'oracle_both_plus_dist1_q', 'all_minus_gold_q',
    'random_tok_answer_en', 'random_tok_bridge_en',
}


def select_units_v3(policy, row, role, mt, mt_q, label=None, params=None):
    """Returns dict(units, pids, channel, q_en, router_ms)."""
    qid = row['id']
    qlang = row['question_language']
    pmap = {p['paragraph_id']: p for p in row['candidates']}
    non_en = [p['paragraph_id'] for p in row['candidates'] if p['language_code'] != 'en']

    if policy.startswith('instrL_'):
        sel = dict(select_units_v3(policy[len('instrL_'):], row, role, mt, mt_q, label=label, params=params))
        sel['instr_l'] = True
        return sel

    if policy in ORACLE_POLICY_NAMES:
        require(label is not None, f'Policy {policy} requires labels for unit selection')
        return _oracle_selection(policy, row, label, role, mt, mt_q)
    if policy == 'none':
        return dict(units=set(), pids=[], channel='en', q_en=False, router_ms=0.0)
    if policy == 'all_en':
        return dict(units=_units_for_pids(non_en, pmap, mt[qid]), pids=list(non_en), channel='en', q_en=False, router_ms=0.0)
    if policy == 'all_q':
        channel = 'q' if qlang != 'en' else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        pids = [p['paragraph_id'] for p in row['candidates'] if p['language_code'] != qlang]
        return dict(units=_units_for_pids(pids, pmap, bank), pids=pids, channel=channel, q_en=False, router_ms=0.0)
    if policy == 'q_en':
        return dict(units=set(), pids=[], channel='en', q_en=(qlang != 'en'), router_ms=0.0)
    if policy == 'random_2p':
        order = sorted(non_en, key=lambda pid: digest(f'{SEED}/random_2p/{qid}/{pid}'))
        pids = order[:2]
        return dict(units=_units_for_pids(pids, pmap, mt[qid]), pids=pids, channel='en', q_en=False, router_ms=0.0)
    if policy == 'pred_native_q':
        channel = 'q' if qlang != 'en' else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        choice = params['native_choices'][qid]
        pids = choice['pids']
        return dict(units=_units_for_pids(pids, pmap, bank), pids=pids, channel=channel,
                    q_en=False, router_ms=choice['router_ms'])
    if policy == 'pred_script_top2':
        pids = list(role['pred_script_top2'])
        return dict(units=_units_for_pids(pids, pmap, mt[qid]), pids=pids, channel='en', q_en=False,
                    router_ms=role['e5_ms_static'])
    if policy == 'pred_2hop_dyn':
        pids = [role['pred_hop1'], role['pred_hop2_dyn_joint']]
        return dict(units=_units_for_pids(pids, pmap, mt[qid]), pids=pids, channel='en', q_en=False,
                    router_ms=role['e5_ms_h2_dyn'])
    if policy == 'pred_ent_script_2hop':
        pids = [role['pred_centered_hop1'], role['ent_h2_from_cent1_mt']['best_script_prior']]
        return dict(units=_units_for_pids(pids, pmap, mt[qid]), pids=pids, channel='en', q_en=False,
                    router_ms=role['e5_ms_static'] + role['e5_ms_titles']
                    + role['ent_cent1_mt']['ms'] + role['ent_h2_from_cent1_mt']['e5_ms'])
    if policy in ('pred_ra_alloc', 'pred_ra_alloc_en', 'pred_ra_alloc_ans_q', 'pred_ra_alloc_ans_en',
                  'pred_ra_alloc_v2'):
        p = dict(params or {})
        if policy.endswith('_en'):
            p['target_rule'] = 'en'
        if '_ans_' in policy:
            p['include_bridge'] = False
        if policy == 'pred_ra_alloc_v2':
            p['pair_rule'] = 'joint_prod'
        return _select_ra_alloc(row, role, mt, mt_q, p)
    if policy == 'pred_ra_sent_q':
        import json as _json
        from src.common.common import RUN as _RUN
        if not hasattr(_select_ra_alloc, '_sent_cache'):
            sp = _RUN / 'pred_ra_sent_units.json'
            _select_ra_alloc._sent_cache = _json.loads(sp.read_bytes()) if sp.is_file() else {}
        sc = _select_ra_alloc._sent_cache.get(qid)
        channel = 'q' if qlang != 'en' else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        if sc:
            units = {u for u in sc.get('top2', []) if u in bank}
            pids = [sc['a_pid']] if units else []
            rms = float(sc.get('e5_sent_ms', 0.0)) + role.get('e5_ms_static', 0.0) if role else 0.0
            return dict(units=units, pids=pids, channel=channel, q_en=False, router_ms=rms)
        # Fallback if precomputed file absent: answer paragraph
        p = dict(params or {}, include_bridge=False)
        return _select_ra_alloc(row, role, mt, mt_q, p)
    if policy in ('self_para_q', 'self_para_en'):
        # Two-pass reader-guided paragraph translation: translate the full paragraphs whose sentence IDs
        # the reader cited in its pass-1 answer (at most 2 paragraphs), into L / EN.
        p1 = (params or {}).get('_p1') or {}
        sup = p1.get(qid) or []
        if isinstance(sup, str):
            import ast
            try:
                sup = ast.literal_eval(sup)
            except Exception:
                sup = []
        channel = 'q' if (policy.endswith('_q') and qlang != 'en') else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        pids = []
        for u in sup:
            pid = str(u).split('.')[0]
            if pid in pmap and pid not in pids:
                pids.append(pid)
        pids = pids[:2]
        router_ms = 0.0
        if not pids:
            a_pid = role.get('pred_centered_hop1') if role else None
            if a_pid is not None and a_pid in pmap:
                pids = [a_pid]
                router_ms = role.get('e5_ms_static', 0.0)
        units = _units_for_pids(pids, pmap, bank) if pids else set()
        return dict(units=units, pids=pids, channel=channel, q_en=False, router_ms=router_ms)
    if policy in ('self_support_q', 'self_support_en'):
        # Two-pass reader-guided sentence translation: translate only the sentences the reader itself
        # cited as support in its pass-1 (no-translation) answer (`_p1` injected by answer_v3 from
        # preds_v3_<model>/none.json; no labels, no extra training).
        p1 = (params or {}).get('_p1') or {}
        sup = p1.get(qid) or []
        if isinstance(sup, str):
            import ast
            try:
                sup = ast.literal_eval(sup)
            except Exception:
                sup = []
        channel = 'q' if (policy.endswith('_q') and qlang != 'en') else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        units = {u for u in sup if isinstance(u, str) and u in bank}
        if not units:
            a_pid = role.get('pred_centered_hop1') if role else None
            if a_pid is None and role and role.get('pred_script_top2'):
                a_pid = role['pred_script_top2'][0]
            if a_pid is not None:
                units = _units_for_pids([a_pid], pmap, bank)
        pids = sorted({u.split('.')[0] for u in units})
        return dict(units=units, pids=pids, channel=channel, q_en=False, router_ms=0.0)
    if policy in ('pred_script_top2_q', 'pred_2hop_dyn_q', 'pred_ent_script_2hop_q'):
        base = policy[:-2]
        channel = 'q' if qlang != 'en' else 'en'
        bank = bank_for(row, mt, mt_q, channel)
        if base == 'pred_script_top2':
            pids = list(role['pred_script_top2']); rms = role['e5_ms_static']
        elif base == 'pred_2hop_dyn':
            pids = [role['pred_hop1'], role['pred_hop2_dyn_joint']]; rms = role['e5_ms_h2_dyn']
        else:
            pids = [role['pred_centered_hop1'], role['ent_h2_from_cent1_mt']['best_script_prior']]
            rms = role['e5_ms_static'] + role['e5_ms_titles'] + role['ent_cent1_mt']['ms'] + role['ent_h2_from_cent1_mt']['e5_ms']
        return dict(units=_units_for_pids(pids, pmap, bank), pids=pids, channel=channel, q_en=False, router_ms=rms)
    raise ValueError(f'Unknown deployable V3 policy: {policy}')


def summarize_mt_cost_v3(sel, row, mt, mt_q, qmt):
    bank = bank_for(row, mt, mt_q, sel['channel'])
    cost = summarize_mt_cost(sel['units'], bank)
    q_rec = qmt.get(row['id']) if sel['q_en'] else None
    q_src = q_rec['src'] if q_rec else 0
    q_out = q_rec['out'] if q_rec else 0
    q_ms = q_rec['ms'] if q_rec else 0.0
    cost['q_mt_src_tokens'] = q_src
    cost['q_translated'] = bool(sel['q_en'])
    cost['mt_src_tokens'] = cost['mt_src_tokens'] + q_src
    cost['mt_out_tokens'] = cost['mt_out_tokens'] + q_out
    cost['mt_ms'] = round(cost['mt_ms'] + q_ms, 3)
    return cost
