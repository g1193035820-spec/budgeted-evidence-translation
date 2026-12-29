"""Evaluate all completed translation-budget policies on the frozen pilot sample.

Strictly separated from inference: this is the ONLY evaluation script that joins predictions
with labels.json to compute HotpotQA metrics, stratified diagnostics, paired bootstrap CIs,
and a traceable Markdown pilot report.
"""
from collections import Counter
import random
import re
import string
from src.common.common import RUN, SEED, load, require, save, sha
from src.allocation.policies import POLICY_SPECS

LATIN_LANGS = {'de', 'es', 'fr', 'id', 'it', 'nl', 'pl', 'pt', 'sv', 'sw', 'tr', 'vi', 'en'}
PUNCT_TABLE = str.maketrans('', '', string.punctuation)
ARTICLES_RE = re.compile(r'\b(a|an|the)\b')

KEY_CONTRASTS = [
    ('all', 'none', 'Ceiling vs No-MT control'),
    ('oracle_both', 'none', 'Oracle 2-para vs No-MT'),
    ('oracle_both', 'all', 'Oracle 2-para vs Full-MT ceiling'),
    ('oracle_bridge', 'none', 'Oracle bridge-only vs No-MT'),
    ('oracle_answer', 'none', 'Oracle answer-only vs No-MT'),
    ('oracle_answer', 'oracle_bridge', 'Core role contrast: Oracle answer vs Oracle bridge'),
    ('oracle_bridge', 'random_tok_bridge', 'Oracle bridge vs Token-matched random'),
    ('oracle_answer', 'random_tok_answer', 'Oracle answer vs Token-matched random'),
    ('pred_hop1', 'none', 'Deployable 1-para hop-1 vs No-MT'),
    ('pred_hop1', 'random_1p', 'Deployable 1-para hop-1 vs Random 1-para'),
    ('pred_hop2', 'random_1p', 'Deployable 1-para hop-2 vs Random 1-para'),
    ('pred_hop1', 'pred_hop2', 'Deployable 1-para hop-1 vs hop-2'),
    ('pred_top2', 'random_2p', 'Deployable static top-2 vs Random 2-para'),
    ('pred_2hop_dyn', 'random_2p', 'Deployable dynamic 2-hop vs Random 2-para'),
    ('pred_2hop_dyn', 'pred_top2', 'Dynamic 2-hop vs Static top-2 (same 2-para budget)'),
    ('pred_2hop_dyn', 'all', 'Deployable dynamic 2-hop vs Full-MT ceiling'),
]


def normalize_answer(s):
    s = (s or '').lower()
    s = s.translate(PUNCT_TABLE)
    s = ARTICLES_RE.sub(' ', s)
    return ' '.join(s.split())


def score_answer(pred, gold):
    np_ = normalize_answer(pred)
    ng = normalize_answer(gold)
    em = 1.0 if np_ == ng else 0.0
    if np_ in ('yes', 'no', 'noanswer') and np_ != ng:
        return em, 0.0, 0.0, 0.0
    if ng in ('yes', 'no', 'noanswer') and np_ != ng:
        return em, 0.0, 0.0, 0.0
    pt = np_.split()
    gt = ng.split()
    if not pt and not gt:
        return 1.0, 1.0, 1.0, 1.0
    if not pt or not gt:
        return em, 0.0, 0.0, 0.0
    common = Counter(pt) & Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0, 0.0, 0.0
    prec = num_same / len(pt)
    rec = num_same / len(gt)
    f1 = 2.0 * prec * rec / (prec + rec)
    return em, f1, prec, rec


def score_set(pred_items, gold_items):
    ps = set(pred_items)
    gs = set(gold_items)
    em = 1.0 if ps == gs else 0.0
    if not ps and not gs:
        return 1.0, 1.0, 1.0, 1.0
    if not ps or not gs:
        return em, 0.0, 0.0, 0.0
    tp = len(ps & gs)
    if tp == 0:
        return em, 0.0, 0.0, 0.0
    prec = tp / len(ps)
    rec = tp / len(gs)
    f1 = 2.0 * prec * rec / (prec + rec)
    return em, f1, prec, rec


def score_item(pred_rec, label):
    ans_em, ans_f1, ans_p, ans_r = score_answer(pred_rec['pred_answer'], label['answer'])
    sup_em, sup_f1, sup_p, sup_r = score_set(pred_rec['pred_support'], label['support'])

    pred_paras = {s.split('.')[0] for s in pred_rec['pred_support'] if '.' in s}
    gold_paras = {s.split('.')[0] for s in label['support'] if '.' in s}
    para_em, para_f1, _, _ = score_set(pred_paras, gold_paras)

    joint_em = ans_em * sup_em
    jp = ans_p * sup_p
    jr = ans_r * sup_r
    joint_f1 = (2.0 * jp * jr / (jp + jr)) if (jp + jr) > 0 else 0.0

    sel = set(pred_rec['selected_pids'])
    return dict(
        ans_em=round(ans_em, 6),
        ans_f1=round(ans_f1, 6),
        sup_em=round(sup_em, 6),
        sup_f1=round(sup_f1, 6),
        sup_prec=round(sup_p, 6),
        sup_rec=round(sup_r, 6),
        para_em=round(para_em, 6),
        para_f1=round(para_f1, 6),
        joint_em=round(joint_em, 6),
        joint_f1=round(joint_f1, 6),
        parse_ok=1.0 if pred_rec['parse_ok'] else 0.0,
        qa_capped=1.0 if pred_rec['qa_capped'] else 0.0,
        hit_bridge=1.0 if label['bridge_doc'] in sel else 0.0,
        hit_answer=1.0 if label['answer_doc'] in sel else 0.0,
        hit_both=1.0 if (label['bridge_doc'] in sel and label['answer_doc'] in sel) else 0.0,
        mt_src_tokens=pred_rec['mt_src_tokens'],
        mt_out_tokens=pred_rec['mt_out_tokens'],
        mt_sentences=pred_rec['mt_sentences'],
        mt_titles=pred_rec['mt_titles'],
        mt_paragraphs=pred_rec['mt_paragraphs'],
        mt_ms=pred_rec['mt_ms'],
        e5_ms=pred_rec['e5_ms'],
        qa_ms=pred_rec['qa_ms'],
        total_ms=pred_rec['total_ms'],
        prompt_tokens=pred_rec['prompt_tokens'],
        qa_out_tokens=pred_rec['qa_out_tokens'],
    )


def aggregate(items_list):
    n = len(items_list)
    if n == 0:
        return {}
    keys = [
        'ans_em', 'ans_f1', 'sup_em', 'sup_f1', 'para_f1', 'joint_em', 'joint_f1',
        'parse_ok', 'qa_capped', 'hit_bridge', 'hit_answer', 'hit_both',
        'mt_src_tokens', 'mt_out_tokens', 'mt_sentences', 'mt_paragraphs',
        'mt_ms', 'e5_ms', 'qa_ms', 'total_ms', 'prompt_tokens', 'qa_out_tokens',
    ]
    out = dict(n=n)
    for k in keys:
        out[k] = round(sum(x[k] for x in items_list) / n, 4)
    return out


def paired_test(vals_a, vals_b, seed_offset=0, n_boot=10000):
    """Deterministic paired bootstrap 95% CI + paired two-sided sign-flip permutation p-value."""
    n = len(vals_a)
    require(n == len(vals_b) and n > 0, 'Invalid paired arrays')
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    obs = sum(diffs) / n
    wins_a = sum(1 for d in diffs if d > 1e-12)
    wins_b = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins_a - wins_b

    rng = random.Random(SEED + seed_offset)
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]

    # Paired sign-flip permutation test
    extreme = 0
    abs_obs = abs(obs)
    for _ in range(n_boot):
        s = 0.0
        for d in diffs:
            s += d if rng.getrandbits(1) else -d
        if abs(s / n) >= abs_obs - 1e-12:
            extreme += 1
    p_val = (extreme + 1) / (n_boot + 1)
    return dict(
        n=n,
        mean_a=round(sum(vals_a) / n, 4),
        mean_b=round(sum(vals_b) / n, 4),
        diff=round(obs, 4),
        ci95=[round(ci_lo, 4), round(ci_hi, 4)],
        p_perm=round(p_val, 4),
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
    )


def pct(x):
    return f'{100.0 * x:.1f}%'


def main():
    sample = load('sample.json')
    labels = load('labels.json')
    roles = load('roles.json')
    audit = load('audit.json')
    mt_log = load('mt_log.json')
    roles_log = load('roles_log.json')
    qa_log = load('qa_log.json')
    qwen_meta = load('qwen_model.json')
    nllb_meta = load('nllb_model.json')
    e5_meta = load('e5_model.json')

    # Metadata per question (language/script of bridge and answer docs, status)
    q_meta = {}
    for row in sample:
        qid = row['id']
        lab = labels[qid]
        pmap = {p['paragraph_id']: p for p in row['candidates']}
        b_lang = pmap[lab['bridge_doc']]['language_code']
        a_lang = pmap[lab['answer_doc']]['language_code']
        q_meta[qid] = dict(
            status=lab['status'],
            flags=lab['flags'],
            bridge_lang=b_lang,
            answer_lang=a_lang,
            bridge_script='latin' if b_lang in LATIN_LANGS else 'non_latin',
            answer_script='latin' if a_lang in LATIN_LANGS else 'non_latin',
            same_lang=(b_lang == a_lang),
        )

    qids_all = [r['id'] for r in sample]
    qids_acc = [qid for qid in qids_all if q_meta[qid]['status'] == 'accepted']
    qids_qua = [qid for qid in qids_all if q_meta[qid]['status'] == 'quarantined']

    # Score every completed policy
    per_item = {}
    summary_all = {}
    summary_acc = {}
    summary_qua = {}
    policy_meta = {}
    completed_policies = []

    for policy, category, desc in POLICY_SPECS:
        pred_path = RUN / 'preds' / f'{policy}.json'
        if not pred_path.exists():
            continue
        pred_obj = load(f'preds/{policy}.json')
        require(pred_obj['sample_sha'] == audit['sample_sha'], f'sample_sha mismatch in {policy}')
        require(pred_obj['mt_sha'] == mt_log['mt_sha'], f'mt_sha mismatch in {policy}')
        require(set(pred_obj['records'].keys()) == set(qids_all), f'Missing qids in {policy}')

        completed_policies.append(policy)
        policy_meta[policy] = dict(category=category, description=desc, pred_sha=sha(pred_path))
        per_item[policy] = {}
        for qid in qids_all:
            per_item[policy][qid] = score_item(pred_obj['records'][qid], labels[qid])

        summary_all[policy] = aggregate([per_item[policy][q] for q in qids_all])
        summary_acc[policy] = aggregate([per_item[policy][q] for q in qids_acc])
        summary_qua[policy] = aggregate([per_item[policy][q] for q in qids_qua])

    require(len(completed_policies) == len(POLICY_SPECS), f'Expected {len(POLICY_SPECS)} policies, got {len(completed_policies)}')

    # Efficiency relative to `none`
    base_f1 = summary_all['none']['ans_f1']
    base_jf1 = summary_all['none']['joint_f1']
    all_tok = summary_all['all']['mt_src_tokens']
    for policy in completed_policies:
        tok = summary_all[policy]['mt_src_tokens']
        summary_all[policy]['mt_tok_pct_of_all'] = round(tok / all_tok, 4) if all_tok > 0 else 0.0
        summary_all[policy]['delta_ans_f1_vs_none'] = round(summary_all[policy]['ans_f1'] - base_f1, 4)
        summary_all[policy]['delta_joint_f1_vs_none'] = round(summary_all[policy]['joint_f1'] - base_jf1, 4)
        summary_all[policy]['ans_f1_gain_per_100_mt_tok'] = (
            round((summary_all[policy]['ans_f1'] - base_f1) / (tok / 100.0), 4) if tok > 0 else 0.0
        )

    # E5 role prediction recall table
    role_audit = {}
    for name, fn in [
        ('pred_hop1 == bridge_doc', lambda r, l: r['pred_hop1'] == l['bridge_doc']),
        ('pred_hop1 == answer_doc', lambda r, l: r['pred_hop1'] == l['answer_doc']),
        ('pred_hop1 in gold_pair', lambda r, l: r['pred_hop1'] in (l['bridge_doc'], l['answer_doc'])),
        ('pred_hop2_orig_joint == answer_doc', lambda r, l: r['pred_hop2_orig_joint'] == l['answer_doc']),
        ('pred_hop2_orig_joint in gold_pair', lambda r, l: r['pred_hop2_orig_joint'] in (l['bridge_doc'], l['answer_doc'])),
        ('pred_hop2_dyn_joint == answer_doc', lambda r, l: r['pred_hop2_dyn_joint'] == l['answer_doc']),
        ('pred_top2 both gold', lambda r, l: set(r['pred_top2']) == {l['bridge_doc'], l['answer_doc']}),
        ('pred_top2 gold recall', lambda r, l: len(set(r['pred_top2']) & {l['bridge_doc'], l['answer_doc']}) / 2.0),
        ('pred_2hop_dyn both gold', lambda r, l: {r['pred_hop1'], r['pred_hop2_dyn_joint']} == {l['bridge_doc'], l['answer_doc']}),
        ('pred_2hop_dyn gold recall', lambda r, l: len({r['pred_hop1'], r['pred_hop2_dyn_joint']} & {l['bridge_doc'], l['answer_doc']}) / 2.0),
    ]:
        val_all = sum(fn(roles[q], labels[q]) for q in qids_all) / len(qids_all)
        val_acc = sum(fn(roles[q], labels[q]) for q in qids_acc) / len(qids_acc)
        role_audit[name] = dict(all_48=round(val_all, 4), accepted_40=round(val_acc, 4))

    # Error attribution for deployable policies by whether gold role(s) were hit
    attribution = {}
    for pol in ('pred_hop1', 'pred_hop2', 'pred_top2', 'pred_2hop_dyn'):
        buckets = {'hit_both': [], 'bridge_only': [], 'answer_only': [], 'neither': []}
        for q in qids_all:
            rec = per_item[pol][q]
            hb, ha = rec['hit_bridge'] > 0.5, rec['hit_answer'] > 0.5
            if hb and ha:
                buckets['hit_both'].append(rec)
            elif hb:
                buckets['bridge_only'].append(rec)
            elif ha:
                buckets['answer_only'].append(rec)
            else:
                buckets['neither'].append(rec)
        attribution[pol] = {k: aggregate(v) for k, v in buckets.items() if v}

    # Script stratification (Latin vs Non-Latin on bridge_doc and answer_doc)
    script_strat = {}
    for group_name, fn in [
        ('bridge_latin', lambda m: m['bridge_script'] == 'latin'),
        ('bridge_non_latin', lambda m: m['bridge_script'] == 'non_latin'),
        ('answer_latin', lambda m: m['answer_script'] == 'latin'),
        ('answer_non_latin', lambda m: m['answer_script'] == 'non_latin'),
        ('both_non_latin', lambda m: m['bridge_script'] == 'non_latin' and m['answer_script'] == 'non_latin'),
        ('both_latin', lambda m: m['bridge_script'] == 'latin' and m['answer_script'] == 'latin'),
    ]:
        sub_qids = [q for q in qids_all if fn(q_meta[q])]
        if not sub_qids:
            continue
        script_strat[group_name] = dict(
            n=len(sub_qids),
            policies={
                p: dict(
                    ans_em=aggregate([per_item[p][q] for q in sub_qids])['ans_em'],
                    ans_f1=aggregate([per_item[p][q] for q in sub_qids])['ans_f1'],
                    sup_f1=aggregate([per_item[p][q] for q in sub_qids])['sup_f1'],
                    joint_f1=aggregate([per_item[p][q] for q in sub_qids])['joint_f1'],
                )
                for p in ('none', 'oracle_bridge', 'oracle_answer', 'oracle_both', 'pred_hop1', 'pred_2hop_dyn', 'all')
            },
        )

    # Paired bootstrap + permutation tests on all_48 and accepted_40
    contrasts_all = {}
    contrasts_acc = {}
    for idx, (pa, pb, desc) in enumerate(KEY_CONTRASTS):
        key = f'{pa}_vs_{pb}'
        contrasts_all[key] = dict(
            description=desc,
            ans_em=paired_test([per_item[pa][q]['ans_em'] for q in qids_all], [per_item[pb][q]['ans_em'] for q in qids_all], seed_offset=idx * 10 + 1),
            ans_f1=paired_test([per_item[pa][q]['ans_f1'] for q in qids_all], [per_item[pb][q]['ans_f1'] for q in qids_all], seed_offset=idx * 10 + 2),
            sup_f1=paired_test([per_item[pa][q]['sup_f1'] for q in qids_all], [per_item[pb][q]['sup_f1'] for q in qids_all], seed_offset=idx * 10 + 3),
            joint_f1=paired_test([per_item[pa][q]['joint_f1'] for q in qids_all], [per_item[pb][q]['joint_f1'] for q in qids_all], seed_offset=idx * 10 + 4),
        )
        contrasts_acc[key] = dict(
            description=desc,
            ans_em=paired_test([per_item[pa][q]['ans_em'] for q in qids_acc], [per_item[pb][q]['ans_em'] for q in qids_acc], seed_offset=1000 + idx * 10 + 1),
            ans_f1=paired_test([per_item[pa][q]['ans_f1'] for q in qids_acc], [per_item[pb][q]['ans_f1'] for q in qids_acc], seed_offset=1000 + idx * 10 + 2),
            sup_f1=paired_test([per_item[pa][q]['sup_f1'] for q in qids_acc], [per_item[pb][q]['sup_f1'] for q in qids_acc], seed_offset=1000 + idx * 10 + 3),
            joint_f1=paired_test([per_item[pa][q]['joint_f1'] for q in qids_acc], [per_item[pb][q]['joint_f1'] for q in qids_acc], seed_offset=1000 + idx * 10 + 4),
        )

    # Language distribution in gold bridge/answer docs
    lang_dist = dict(
        bridge_langs=dict(Counter(q_meta[q]['bridge_lang'] for q in qids_all).most_common()),
        answer_langs=dict(Counter(q_meta[q]['answer_lang'] for q in qids_all).most_common()),
        same_lang_pair=sum(1 for q in qids_all if q_meta[q]['same_lang']),
    )

    eval_summary = dict(
        provenance=dict(
            dataset=audit['config'],
            dataset_revision=audit['revision'],
            split=audit['split'],
            validation_untouched=True,
            seed=SEED,
            sample_sizes=audit['sample_by_status'],
            sample_sha=audit['sample_sha'],
            labels_sha=audit['labels_sha'],
            mt_sha=mt_log['mt_sha'],
            roles_sha=roles_log['roles_sha'],
            nllb_model=nllb_meta['model'],
            e5_model=e5_meta['model'],
            qwen_model=qwen_meta['model'],
            device=qwen_meta['device'],
            dtype=qwen_meta['dtype'],
            qa_decoding=qa_log['decoding'],
            qa_max_new_tokens=qa_log['max_new_tokens'],
            policy_shas={p: policy_meta[p]['pred_sha'] for p in completed_policies},
        ),
        policy_meta=policy_meta,
        summary_all_48=summary_all,
        summary_accepted_40=summary_acc,
        summary_quarantined_8=summary_qua,
        role_audit=role_audit,
        error_attribution=attribution,
        script_stratification=script_strat,
        language_distribution=lang_dist,
        contrasts_all_48=contrasts_all,
        contrasts_accepted_40=contrasts_acc,
    )

    save('per_item_eval.json', dict(q_meta=q_meta, per_item=per_item))
    save('eval_summary.json', eval_summary)

    # Generate human-readable PILOT_REPORT.md directly from eval_summary
    lines = []
    lines.append('# Translation Budget Allocation Pilot Report (`pilot01`)')
    lines.append('')
    lines.append('> **Scope & Status**: Frozen TRAIN-only pilot (`n=48`: 40 `accepted` + 8 `quarantined` English bridge questions from XHotpotQA V1.1 audited `train` split). Validation split (`7,405` rows) was **never downloaded or touched**. Oracle policies use inferred diagnostic proxy roles (`bridge_doc`, `answer_doc`) strictly as upper bounds; all deployable policies (`pred_*`) never access `labels.json`.')
    lines.append('')
    lines.append('## 1. Experimental Setup & Provenance')
    lines.append(f"- **Dataset**: `{audit['config']}` @ `{audit['revision'][:12]}` (`train` only, 15,661 rows verified; 503 EN bridge -> 386 eligible -> 48 sampled with seed `{SEED}`)")
    lines.append(f"- **Translator (frozen bank)**: `{nllb_meta['model']}` (`greedy`, `beam=1`, `max_new_tokens=160`, batch=16, 2,522 units, 0 empty, 0 src-truncated, 1 capped)")
    lines.append(f"- **Non-oracle Router**: `{e5_meta['model']}` (mean static E5 latency `{roles_log['mean_e5_ms_static']:.1f} ms`, dynamic 2-hop `{roles_log['mean_e5_ms_h2_dyn']:.1f} ms`)")
    lines.append(f"- **QA Reader**: `{qwen_meta['model']}` on `{qwen_meta['device']}` (`{qwen_meta['dtype']}`, greedy decoding, `max_new_tokens={qa_log['max_new_tokens']}`, identical prompt across all 13 policies)")
    lines.append('')
    lines.append('## 2. Main Results — Full Pilot (`n=48`)')
    lines.append('')
    lines.append('| Policy | Category | Ans EM | Ans F1 | Sup EM | Sup F1 | Para F1 | Joint F1 | MT Src Tok (%All) | MT ms* | E5 ms | QA ms | Total ms | Parse OK |')
    lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    for policy, category, _ in POLICY_SPECS:
        s = summary_all[policy]
        lines.append(
            f"| `{policy}` | {category} | {pct(s['ans_em'])} | {pct(s['ans_f1'])} | "
            f"{pct(s['sup_em'])} | {pct(s['sup_f1'])} | {pct(s['para_f1'])} | {pct(s['joint_f1'])} | "
            f"{s['mt_src_tokens']:.1f} ({pct(s['mt_tok_pct_of_all'])}) | "
            f"{s['mt_ms']:.1f} | {s['e5_ms']:.1f} | {s['qa_ms']:.1f} | {s['total_ms']:.1f} | {pct(s['parse_ok'])} |"
        )
    lines.append('')
    lines.append('*Note*: `MT ms` is amortized batch-16 GPU latency from the frozen NLLB translation bank; `E5 ms` and `QA ms` are measured per-item (batch-1) on GPU.')
    lines.append('')
    lines.append('## 3. Sensitivity Check — `accepted` (`n=40`) vs `quarantined` (`n=8`)')
    lines.append('')
    lines.append('| Policy | All-48 Ans EM / F1 | Accepted-40 Ans EM / F1 | Quarantined-8 Ans EM / F1 | All-48 Joint F1 | Accepted-40 Joint F1 |')
    lines.append('|---|---:|---:|---:|---:|---:|')
    for policy, _, _ in POLICY_SPECS:
        sa, sc, sq = summary_all[policy], summary_acc[policy], summary_qua[policy]
        lines.append(
            f"| `{policy}` | {pct(sa['ans_em'])} / {pct(sa['ans_f1'])} | "
            f"{pct(sc['ans_em'])} / {pct(sc['ans_f1'])} | "
            f"{pct(sq['ans_em'])} / {pct(sq['ans_f1'])} | "
            f"{pct(sa['joint_f1'])} | {pct(sc['joint_f1'])} |"
        )
    lines.append('')
    lines.append('## 4. Key Paired Contrasts (`n=48`, Pilot Uncertainty — Non-Confirmatory)')
    lines.append('')
    lines.append('Paired bootstrap 95% CI (10,000 resamples) and two-sided paired sign-flip permutation `p`-value:')
    lines.append('')
    lines.append('| Contrast | Δ Ans EM (95% CI) | p | Δ Ans F1 (95% CI) | p | Δ Joint F1 (95% CI) | p | W/L/T (Ans F1) |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for pa, pb, _ in KEY_CONTRASTS:
        c = contrasts_all[f'{pa}_vs_{pb}']
        ae, af, jf = c['ans_em'], c['ans_f1'], c['joint_f1']
        lines.append(
            f"| `{pa}` − `{pb}` | {ae['diff']*100:+.1f} [{ae['ci95'][0]*100:+.1f}, {ae['ci95'][1]*100:+.1f}] | {ae['p_perm']:.4f} | "
            f"{af['diff']*100:+.1f} [{af['ci95'][0]*100:+.1f}, {af['ci95'][1]*100:+.1f}] | {af['p_perm']:.4f} | "
            f"{jf['diff']*100:+.1f} [{jf['ci95'][0]*100:+.1f}, {jf['ci95'][1]*100:+.1f}] | {jf['p_perm']:.4f} | "
            f"{af['wins_a']}/{af['wins_b']}/{af['ties']} |"
        )
    lines.append('')
    lines.append('## 5. Non-Oracle Role Prediction Recall & Error Attribution')
    lines.append('')
    lines.append('| E5 Router Diagnostic Metric | All-48 | Accepted-40 |')
    lines.append('|---|---:|---:|')
    for k, v in role_audit.items():
        lines.append(f"| `{k}` | {pct(v['all_48'])} | {pct(v['accepted_40'])} |")
    lines.append('')
    lines.append('### Deployable Policy Performance Conditioned on Role-Hit Outcome (`n=48`)')
    lines.append('')
    lines.append('| Policy | Outcome Bucket | n | Ans EM | Ans F1 | Sup F1 | Joint F1 |')
    lines.append('|---|---|---:|---:|---:|---:|---:|')
    for pol, buckets in attribution.items():
        for bname, vals in buckets.items():
            lines.append(
                f"| `{pol}` | `{bname}` | {vals['n']} | {pct(vals['ans_em'])} | "
                f"{pct(vals['ans_f1'])} | {pct(vals['sup_f1'])} | {pct(vals['joint_f1'])} |"
            )
    lines.append('')
    lines.append('## 6. Script Stratification (Latin vs Non-Latin Gold Evidence)')
    lines.append('')
    lines.append('| Subset | n | `none` F1 | `oracle_bridge` F1 | `oracle_answer` F1 | `oracle_both` F1 | `pred_hop1` F1 | `pred_2hop_dyn` F1 | `all` F1 |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for gname, gval in script_strat.items():
        gp = gval['policies']
        lines.append(
            f"| `{gname}` | {gval['n']} | {pct(gp['none']['ans_f1'])} | {pct(gp['oracle_bridge']['ans_f1'])} | "
            f"{pct(gp['oracle_answer']['ans_f1'])} | {pct(gp['oracle_both']['ans_f1'])} | "
            f"{pct(gp['pred_hop1']['ans_f1'])} | {pct(gp['pred_2hop_dyn']['ans_f1'])} | {pct(gp['all']['ans_f1'])} |"
        )
    lines.append('')
    lines.append('## 7. Methodological Limitations & Next-Step Gate')
    lines.append('- **Pilot size (`n=48`)**: Designed for end-to-end pipeline verification and directional signal inspection, not confirmatory significance.')
    lines.append('- **Proxy role labels**: XHotpotQA V1.1 does not ship explicit `bridge_doc` / `answer_doc` labels; diagnostic labels were inferred via unique normalized `source_answer` span match on `source_sentences` (`386/503` EN bridge items eligible).')
    lines.append('- **Single small reader**: Qwen2.5-1.5B-Instruct (1.5B) was used for local GPU feasibility; larger readers or stronger multilingual LLMs may shift the relative value of bridge vs answer translation.')
    lines.append('- **Validation discipline**: XHotpotQA V1.1 validation (`7,405` rows) remains completely untouched for future pre-registered confirmatory evaluation.')
    lines.append('')

    report_path = RUN / 'PILOT_REPORT.md'
    report_path.write_text('\n'.join(lines), encoding='utf8')
    print(f'Saved eval_summary.json, per_item_eval.json, and {report_path}')
    print('\n=== QUICK SUMMARY (All-48) ===')
    for policy, category, _ in POLICY_SPECS:
        s = summary_all[policy]
        print(
            f"{policy:18s} ({category:20s}) | EM={s['ans_em']*100:5.1f}% F1={s['ans_f1']*100:5.1f}% "
            f"SupF1={s['sup_f1']*100:5.1f}% JF1={s['joint_f1']*100:5.1f}% | "
            f"MTtok={s['mt_src_tokens']:6.1f} ({s['mt_tok_pct_of_all']*100:5.1f}%) | ok={s['parse_ok']*100:5.1f}%"
        )


if __name__ == '__main__':
    main()
