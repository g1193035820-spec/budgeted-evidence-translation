"""V2 Translation budget allocation policies (strict separation of oracle vs deployable).

Includes all 13 pilot01 policies PLUS:
- oracle_bridge_plus_dist: Paired causal probe for the English-translated distractor salience trap.
- pred_script_top1 / pred_centered_top2 / pred_script_top2: Script-debiased & script-prior baselines.
- luar_ppl_top2: LUAR-style reader native comprehension perplexity + E5 relevance baseline.
- pred_ent_hop2_1p: 1-para explicit bridge-entity hop-2 (zero-MT hop-1 extraction -> MT hop-2).
- pred_ent_2hop: 2-para explicit bridge-entity 2-hop (MT hop-1 -> entity extraction -> MT hop-2).
- pred_ent_script_2hop: Role + Script-aware 2-hop (Latin-skip on hop-1 + script-prior entity hop-2).

Instance-level LUAR uncertainty-triggered policies (luar_uncert_*) are evaluated without extra QA calls
using none-pass token logprob/entropy calibrated strictly on pilot01.
"""
from src.common.common import SEED, digest, require
from src.allocation.policies import build_context, para_src_tokens, para_unit_keys, select_token_matched_random, summarize_mt_cost

LATIN_LANGS = {'de', 'es', 'fr', 'id', 'it', 'nl', 'pl', 'pt', 'sv', 'sw', 'tr', 'vi', 'en'}

POLICY_SPECS_V2 = [
    # Controls & ceiling
    ('none', 'control', 'No translation (0 paragraphs)'),
    ('all', 'ceiling', 'Translate all non-English candidate paragraphs'),
    # Oracle diagnostics & causal probes
    ('oracle_bridge', 'oracle_diagnostic', 'Oracle diagnostic: translate proxy bridge_doc only (1 para)'),
    ('oracle_answer', 'oracle_diagnostic', 'Oracle diagnostic: translate proxy answer_doc only (1 para)'),
    ('oracle_both', 'oracle_diagnostic', 'Oracle diagnostic: translate both bridge_doc and answer_doc (2 paras)'),
    ('oracle_bridge_plus_dist', 'oracle_diagnostic', 'Causal probe: translate bridge_doc + top-1 E5 non-gold distractor (2 paras; answer_doc untranslated)'),
    # Random baselines
    ('random_1p', 'random_baseline', 'Randomly translate 1 non-English paragraph'),
    ('random_tok_bridge', 'random_token_matched', 'Random unit subset matching oracle_bridge MT source tokens'),
    ('random_tok_answer', 'random_token_matched', 'Random unit subset matching oracle_answer MT source tokens'),
    ('random_2p', 'random_baseline', 'Randomly translate 2 non-English paragraphs'),
    # Deployable 1-paragraph budget
    ('pred_hop1', 'deployable_1p', 'Static raw E5 top-1 paragraph (pilot01 baseline, 1 para)'),
    ('pred_script_top1', 'deployable_1p', 'Script-prior static E5 top-1 paragraph (1 para)'),
    ('pred_ent_hop2_1p', 'deployable_1p', 'Zero-MT explicit bridge-entity extraction -> translate predicted hop-2 only (1 para)'),
    # Deployable 2-paragraph (or <=2-para) budget
    ('pred_top2', 'deployable_2p', 'Static raw E5 top-2 paragraphs (pilot01 baseline, 2 paras)'),
    ('pred_2hop_dyn', 'deployable_2p', 'Old whole-passage dynamic 2-hop E5 (pilot01 baseline, 2 paras)'),
    ('pred_centered_top2', 'deployable_2p', 'Zero-hyperparameter within-script centered static E5 top-2 (2 paras)'),
    ('pred_script_top2', 'deployable_2p', 'Script-prior static E5 top-2 (non-Latin prioritized, 2 paras)'),
    ('luar_ppl_top2', 'deployable_2p', 'LUAR passage-level reader comprehension difficulty + E5 top-2 (2 paras)'),
    ('pred_ent_2hop', 'deployable_2p', 'Explicit bridge-entity 2-hop (zero-hyperparam centered): MT hop-1 -> entity -> MT hop-2 (2 paras)'),
    ('pred_ent_script_2hop', 'deployable_2p', 'Role + Script-prior 2-hop: MT hop-1 -> explicit entity -> script-prior hop-2 (2 paras)'),
    ('pred_ent_latinskip', 'deployable_2p', 'Frugal Role + Script 2-hop: skip MT on Latin hop-1, MT script-prior hop-2 (~1.3 paras)'),
]

DEPLOYABLE_CATEGORIES = {'control', 'ceiling', 'random_baseline', 'deployable_1p', 'deployable_2p'}
ORACLE_CATEGORIES = {'oracle_diagnostic', 'random_token_matched'}


def select_units_deployable_v2(policy, row, role, q_mt):
    """Select translated unit IDs WITHOUT any access to labels.json.

    Returns (units_set, selected_pids, router_ms).
    """
    qid = row['id']
    non_en_pids = [p['paragraph_id'] for p in row['candidates'] if p['language_code'] != 'en']
    pmap = {p['paragraph_id']: p for p in row['candidates']}

    if policy == 'none':
        return set(), [], 0.0
    if policy == 'all':
        pids = list(non_en_pids)
        router_ms = 0.0
    elif policy == 'random_1p':
        order = sorted(non_en_pids, key=lambda pid: digest(f'{SEED}/random_1p/{qid}/{pid}'))
        pids = order[:1]
        router_ms = 0.0
    elif policy == 'random_2p':
        order = sorted(non_en_pids, key=lambda pid: digest(f'{SEED}/random_2p/{qid}/{pid}'))
        pids = order[:2]
        router_ms = 0.0
    elif policy == 'pred_hop1':
        pids = [role['pred_hop1']]
        router_ms = role['e5_ms_static']
    elif policy == 'pred_script_top1':
        pids = [role['pred_script_top1']]
        router_ms = role['e5_ms_static']
    elif policy == 'pred_ent_hop2_1p':
        pids = [role['pred_ent_cent_hop2_orig']]
        router_ms = (
            role['e5_ms_static']
            + role['e5_ms_titles']
            + role['ent_cent1_orig']['ms']
            + role['ent_h2_from_cent1_orig']['e5_ms']
        )
    elif policy == 'pred_top2':
        pids = list(role['pred_top2'])
        router_ms = role['e5_ms_static']
    elif policy == 'pred_2hop_dyn':
        pids = [role['pred_hop1'], role['pred_hop2_dyn_joint']]
        router_ms = role['e5_ms_h2_dyn']
    elif policy == 'pred_centered_top2':
        pids = list(role['pred_centered_top2'])
        router_ms = role['e5_ms_static']
    elif policy == 'pred_script_top2':
        pids = list(role['pred_script_top2'])
        router_ms = role['e5_ms_static']
    elif policy == 'luar_ppl_top2':
        pids = list(role['luar_ppl_top2'])
        router_ms = role['e5_ms_static'] + role['luar_ppl_ms']
    elif policy == 'pred_ent_2hop':
        h1 = role['pred_centered_hop1']
        h2 = role['pred_ent_cent_hop2_mt']
        pids = [h1, h2]
        router_ms = (
            role['e5_ms_static']
            + role['e5_ms_titles']
            + role['ent_cent1_mt']['ms']
            + role['ent_h2_from_cent1_mt']['e5_ms']
        )
    elif policy == 'pred_ent_script_2hop':
        h1 = role['pred_centered_hop1']
        h2 = role['ent_h2_from_cent1_mt']['best_script_prior']
        pids = [h1, h2]
        router_ms = (
            role['e5_ms_static']
            + role['e5_ms_titles']
            + role['ent_cent1_mt']['ms']
            + role['ent_h2_from_cent1_mt']['e5_ms']
        )
    elif policy == 'pred_ent_latinskip':
        h1 = role['pred_centered_hop1']
        h1_is_latin = pmap[h1]['language_code'] in LATIN_LANGS
        if h1_is_latin:
            h2 = role['ent_h2_from_cent1_orig']['best_script_prior']
            pids = [h2]
            router_ms = (
                role['e5_ms_static']
                + role['e5_ms_titles']
                + role['ent_cent1_orig']['ms']
                + role['ent_h2_from_cent1_orig']['e5_ms']
            )
        else:
            h2 = role['ent_h2_from_cent1_mt']['best_script_prior']
            pids = [h1, h2]
            router_ms = (
                role['e5_ms_static']
                + role['e5_ms_titles']
                + role['ent_cent1_mt']['ms']
                + role['ent_h2_from_cent1_mt']['e5_ms']
            )
    else:
        raise ValueError(f'Unknown deployable policy: {policy}')

    pids = list(dict.fromkeys(pids))
    units = set()
    for pid in pids:
        require(pid in pmap and pmap[pid]['language_code'] != 'en', f'Bad pid {pid} for {policy}/{qid}')
        units.update(para_unit_keys(pmap[pid], q_mt))
    return units, pids, round(router_ms, 3)


def select_units_oracle_v2(policy, row, label, role, q_mt):
    """Select translated unit IDs for oracle diagnostic upper bounds or token-matched controls."""
    pmap = {p['paragraph_id']: p for p in row['candidates']}
    b_pid, a_pid = label['bridge_doc'], label['answer_doc']

    if policy == 'oracle_bridge':
        pids = [b_pid]
        return set(para_unit_keys(pmap[b_pid], q_mt)), pids, 0.0
    if policy == 'oracle_answer':
        pids = [a_pid]
        return set(para_unit_keys(pmap[a_pid], q_mt)), pids, 0.0
    if policy == 'oracle_both':
        pids = [b_pid, a_pid]
        units = set(para_unit_keys(pmap[b_pid], q_mt)) | set(para_unit_keys(pmap[a_pid], q_mt))
        return units, pids, 0.0
    if policy == 'oracle_bridge_plus_dist':
        # Highest E5-similarity non-EN distractor (strictly neither bridge_doc nor answer_doc)
        dist_cands = [pid for pid in role['ranked_non_en'] if pid not in (b_pid, a_pid)]
        if not dist_cands:
            # Rare edge case where all distractors are already English
            pids = [b_pid]
            return set(para_unit_keys(pmap[b_pid], q_mt)), pids, 0.0
        d_pid = dist_cands[0]
        pids = [b_pid, d_pid]
        units = set(para_unit_keys(pmap[b_pid], q_mt)) | set(para_unit_keys(pmap[d_pid], q_mt))
        return units, pids, 0.0
    if policy == 'random_tok_bridge':
        budget = para_src_tokens(pmap[b_pid], q_mt)
        units = select_token_matched_random(row, q_mt, budget, 'random_tok_bridge')
        pids = sorted({u.split('.')[0] for u in units})
        return units, pids, 0.0
    if policy == 'random_tok_answer':
        budget = para_src_tokens(pmap[a_pid], q_mt)
        units = select_token_matched_random(row, q_mt, budget, 'random_tok_answer')
        pids = sorted({u.split('.')[0] for u in units})
        return units, pids, 0.0
    raise ValueError(f'Unknown oracle/matched policy: {policy}')
