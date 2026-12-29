"""Translation budget allocation policies with strict separation of oracle vs deployable methods.

- Oracle policies are diagnostic upper bounds only and explicitly labeled as oracle.
- Deployable policies receive ONLY sample.json, roles.json, and mt.json — NEVER labels.json.
"""
from src.common.common import SEED, digest, require

POLICY_SPECS = [
    ('none', 'control', 'No translation (0 paragraphs)'),
    ('all', 'ceiling', 'Translate all non-English candidate paragraphs'),
    ('oracle_bridge', 'oracle_diagnostic', 'Diagnostic upper bound: translate proxy bridge_doc only (1 para)'),
    ('oracle_answer', 'oracle_diagnostic', 'Diagnostic upper bound: translate proxy answer_doc only (1 para)'),
    ('oracle_both', 'oracle_diagnostic', 'Diagnostic upper bound: translate both bridge_doc and answer_doc (2 paras)'),
    ('random_1p', 'random_baseline', 'Randomly translate 1 non-English paragraph'),
    ('random_tok_bridge', 'random_token_matched', 'Random sentence/title subset matching oracle_bridge MT source tokens'),
    ('random_tok_answer', 'random_token_matched', 'Random sentence/title subset matching oracle_answer MT source tokens'),
    ('random_2p', 'random_baseline', 'Randomly translate 2 non-English paragraphs'),
    ('pred_hop1', 'deployable', 'Non-oracle E5 top-1 predicted hop-1 (bridge) paragraph (1 para)'),
    ('pred_hop2', 'deployable', 'Non-oracle E5 predicted hop-2 (answer) paragraph without hop-1 MT (1 para)'),
    ('pred_top2', 'deployable', 'Non-oracle E5 static top-2 paragraphs by question similarity (2 paras)'),
    ('pred_2hop_dyn', 'deployable', 'Non-oracle dynamic 2-hop: MT hop-1 -> E5 re-rank -> MT hop-2 (2 paras)'),
]


def para_unit_keys(p, q_mt):
    pid = p['paragraph_id']
    keys = []
    if f'{pid}.title' in q_mt:
        keys.append(f'{pid}.title')
    for i, s in enumerate(p['sentences']):
        if s.strip() and f'{pid}.{i}' in q_mt:
            keys.append(f'{pid}.{i}')
    return keys


def para_src_tokens(p, q_mt):
    return sum(q_mt[k]['src'] for k in para_unit_keys(p, q_mt))


def select_token_matched_random(row, q_mt, target_tokens, tag):
    """Select a deterministic random subset of non-English units matching target_tokens as closely as possible."""
    qid = row['id']
    all_units = []
    for p in row['candidates']:
        if p['language_code'] == 'en':
            continue
        for k in para_unit_keys(p, q_mt):
            all_units.append((k, q_mt[k]['src']))
    # Deterministic per-(tag, qid, unit) shuffle
    all_units.sort(key=lambda item: digest(f'{SEED}/{tag}/{qid}/{item[0]}'))
    chosen = set()
    used = 0
    for k, tok_len in all_units:
        if used >= target_tokens:
            break
        # Include unit if adding it moves closer to target_tokens than stopping now
        if abs((used + tok_len) - target_tokens) <= abs(used - target_tokens):
            chosen.add(k)
            used += tok_len
    return chosen


def select_units_deployable(policy, row, role, q_mt):
    """Select translated unit IDs WITHOUT any access to labels.json."""
    qid = row['id']
    non_en_pids = [p['paragraph_id'] for p in row['candidates'] if p['language_code'] != 'en']
    pmap = {p['paragraph_id']: p for p in row['candidates']}

    if policy == 'none':
        return set(), [], 0.0
    if policy == 'all':
        pids = list(non_en_pids)
        e5_ms = 0.0
    elif policy == 'random_1p':
        order = sorted(non_en_pids, key=lambda pid: digest(f'{SEED}/random_1p/{qid}/{pid}'))
        pids = order[:1]
        e5_ms = 0.0
    elif policy == 'random_2p':
        order = sorted(non_en_pids, key=lambda pid: digest(f'{SEED}/random_2p/{qid}/{pid}'))
        pids = order[:2]
        e5_ms = 0.0
    elif policy == 'pred_hop1':
        pids = [role['pred_hop1']]
        e5_ms = role['e5_ms_static']
    elif policy == 'pred_hop2':
        pids = [role['pred_hop2_orig_joint']]
        e5_ms = role['e5_ms_h2_orig']
    elif policy == 'pred_top2':
        pids = list(role['pred_top2'])
        e5_ms = role['e5_ms_static']
    elif policy == 'pred_2hop_dyn':
        pids = [role['pred_hop1'], role['pred_hop2_dyn_joint']]
        e5_ms = role['e5_ms_h2_dyn']
    else:
        raise ValueError(f'Unknown deployable policy: {policy}')

    units = set()
    for pid in pids:
        require(pid in pmap and pmap[pid]['language_code'] != 'en', f'Bad pid {pid} for {policy}/{qid}')
        units.update(para_unit_keys(pmap[pid], q_mt))
    return units, pids, e5_ms


def select_units_oracle(policy, row, label, q_mt):
    """Select translated unit IDs for oracle diagnostic upper bounds or token-budget-matched random controls."""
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


def build_context(row, q_mt, translated_units):
    """Render all 10 candidate paragraphs in fixed canonical order with sentence IDs."""
    lines = []
    for p in row['candidates']:
        pid = p['paragraph_id']
        t_key = f'{pid}.title'
        if t_key in translated_units and t_key in q_mt:
            title = q_mt[t_key]['text']
        else:
            title = (p.get('title') or '').strip()
        lines.append(f'[{pid}] {title}')
        for i, s in enumerate(p['sentences']):
            s_key = f'{pid}.{i}'
            if s_key in translated_units and s_key in q_mt:
                text = q_mt[s_key]['text']
            else:
                text = s.strip()
            if text:
                lines.append(f'[{s_key}] {text}')
    return '\n'.join(lines)


def summarize_mt_cost(translated_units, q_mt):
    src_tok = sum(q_mt[u]['src'] for u in translated_units)
    out_tok = sum(q_mt[u]['out'] for u in translated_units)
    mt_ms = sum(q_mt[u]['ms'] for u in translated_units)
    n_sents = sum(1 for u in translated_units if not u.endswith('.title'))
    n_titles = sum(1 for u in translated_units if u.endswith('.title'))
    n_paras = len({u.split('.')[0] for u in translated_units})
    return dict(
        mt_src_tokens=src_tok,
        mt_out_tokens=out_tok,
        mt_ms=round(mt_ms, 3),
        mt_sentences=n_sents,
        mt_titles=n_titles,
        mt_paragraphs=n_paras,
    )
