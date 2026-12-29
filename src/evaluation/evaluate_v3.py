"""V3 Evaluation for the multilingual val24/train24 runs (24 question languages).

- Multilingual-aware HotpotQA scoring: NFKC + casefold; Unicode punctuation/symbols stripped;
  English articles stripped for `en` only; whitespace tokens for spaced scripts and character-level
  tokens for zh / ja / th.
- Paired bootstrap 95% CI + two-sided sign-flip permutation p-values, Holm-Bonferroni within
  pre-registered hypothesis families.
- Report: runs/<RUN>/REPORT_V3_<model>.md and eval_v3_summary_<model>.json
"""
import argparse
from collections import Counter
import json
import random
import re
import unicodedata
from src.common.common import ROOT, RUN, SEED, digest, load, require, save, sha
from src.evaluation.evaluate import paired_test, score_set
from src.allocation.policies_v3 import POLICY_SPECS_V3

LATIN_LANGS = {'de', 'es', 'fr', 'id', 'it', 'nl', 'pl', 'pt', 'sv', 'sw', 'tr', 'vi', 'en'}
NO_SPACE_LANGS = {'zh', 'ja', 'th'}
ARTICLES_RE = re.compile(r'\b(a|an|the)\b')

KEY_CONTRASTS_V3 = [
    ('all_en', 'none', 'Ceiling (all EN) vs No-MT control'),
    ('oracle_answer_en', 'none', 'Oracle answer_doc->EN vs No-MT'),
    ('oracle_bridge_en', 'none', 'Oracle bridge_doc->EN vs No-MT'),
    ('oracle_both_en', 'none', 'Oracle both gold->EN vs No-MT'),
    ('oracle_answer_en', 'oracle_bridge_en', 'H1 CORE ROLE CONTRAST: oracle answer vs oracle bridge (EN)'),
    ('oracle_answer_en', 'random_tok_answer_en', 'H1 oracle answer vs token-matched random'),
    ('oracle_bridge_en', 'random_tok_bridge_en', 'H1 oracle bridge vs token-matched random'),
    ('oracle_both_en', 'all_en', 'H2 oracle both vs full-MT ceiling'),
    ('oracle_both_en', 'oracle_both_plus_dist1_en', 'H2 interference: both gold vs +1 distractor'),
    ('oracle_both_en', 'oracle_both_plus_dist3_en', 'H2 interference: both gold vs +3 distractors'),
    ('all_minus_gold_en', 'none', 'H2 translated distractors only vs no MT'),
    ('oracle_both_q', 'oracle_both_plus_dist1_q', 'Exploratory H2 (L channel): both gold vs +1 translated distractor'),
    ('all_minus_gold_q', 'none', 'Exploratory H2 (L channel): translated distractors only vs no MT'),
    ('all_minus_gold_q', 'all_q', 'Exploratory H2 (L channel): all minus gold vs full-MT ceiling'),
    ('oracle_answer_q', 'oracle_answer_en', 'H3 target-language: answer_doc->L vs ->EN'),
    ('oracle_answer_q', 'none', 'Oracle answer_doc->L vs No-MT'),
    ('oracle_both_q', 'none', 'Oracle both gold->L vs No-MT'),
    ('oracle_both_q', 'all_q', 'H2 (L channel) oracle both gold->L vs full-MT ceiling'),
    ('oracle_answer_q', 'all_q', 'Efficiency: oracle answer_doc->L (1 para) vs full-MT ceiling (L channel)'),
    ('oracle_answer_q', 'oracle_bridge_q', 'Exploratory H1 role contrast in L channel: oracle answer->L vs oracle bridge->L'),
    ('oracle_bridge_q', 'none', 'Exploratory: oracle bridge->L vs No-MT'),
    ('oracle_both_q', 'oracle_answer_q', 'Exploratory: adding bridge_doc in L channel'),
    ('oracle_both_q', 'oracle_both_en', 'H3 target-language: both->L vs ->EN'),
    ('all_q', 'all_en', 'H3 target-language: all->L vs ->EN'),
    ('q_en', 'none', 'H4 query translation only vs no MT'),
    ('q_en_oracle_answer_en', 'oracle_answer_en', 'H4 query translation + answer vs answer alone'),
    ('q_en_oracle_both_en', 'oracle_both_en', 'H4 query translation + both vs both alone'),
    ('oracle_answer_sent_en', 'none', 'H5 gold answer sentence(s) vs no MT'),
    ('oracle_answer_sent_en', 'oracle_answer_en', 'H5 gold sentence(s) vs whole answer paragraph'),
    ('oracle_answer_title_en', 'none', 'H5 answer title only vs no MT'),
    ('oracle_both_sents_en', 'oracle_both_en', 'H5 gold sentences (both) vs both paragraphs'),
    ('oracle_answer_sent_q', 'none', 'Exploratory: gold answer sentence(s)->L vs no MT'),
    ('oracle_answer_sent_q', 'oracle_answer_q', 'Exploratory: gold sentence(s)->L vs whole answer paragraph->L'),
    ('oracle_answer_sent_q', 'oracle_answer_sent_en', 'Exploratory: gold sentence(s)->L vs ->EN'),
    ('oracle_answer_nonsupport_en', 'none', 'Exploratory: answer_doc non-support content vs no MT'),
    ('oracle_answer_sent_en', 'oracle_answer_nonsupport_en', 'Exploratory: gold answer sentence(s) vs rest of answer_doc'),
    ('oracle_bridge_sent_en', 'none', 'Exploratory: gold bridge sentence(s) vs no MT'),
    ('oracle_answer_sent_title_en', 'oracle_answer_en', 'Exploratory: gold sentence(s)+title vs whole answer_doc'),
    ('pred_ra_alloc', 'random_2p', 'H7 proposed allocator vs random 2p'),
    ('pred_ra_alloc', 'pred_script_top2', 'H7 proposed allocator vs script-prior E5 top-2'),
    ('pred_ra_alloc', 'pred_ent_script_2hop', 'H7 proposed allocator vs role+script 2-hop'),
    ('pred_ra_alloc', 'none', 'H7 proposed allocator vs no MT'),
    ('pred_ra_alloc', 'all_en', 'H7 proposed allocator vs full-MT ceiling'),
    ('pred_ent_script_2hop', 'pred_script_top2', 'Deployable: role+script 2-hop vs script top-2'),
    ('pred_script_top2', 'random_2p', 'Deployable: script top-2 vs random 2p'),
    ('pred_script_top2_q', 'none', 'Exploratory deployable (L channel): script top-2 vs no MT'),
    ('pred_ent_script_2hop_q', 'none', 'Exploratory deployable (L channel): role+script 2-hop vs no MT'),
    ('pred_ent_script_2hop_q', 'pred_script_top2_q', 'Exploratory deployable (L channel): role+script 2-hop vs script top-2'),
    ('pred_script_top2_q', 'pred_script_top2', 'Exploratory deployable: script top-2 L vs EN channel'),
    ('pred_ent_script_2hop_q', 'pred_ent_script_2hop', 'Exploratory deployable: role+script 2-hop L vs EN channel'),
    ('pred_ent_script_2hop_q', 'oracle_both_q', 'Exploratory deployable (L channel): role+script 2-hop vs oracle both'),
    ('pred_2hop_dyn_q', 'none', 'Exploratory deployable (L channel): dynamic 2-hop vs no MT'),
    ('pred_2hop_dyn_q', 'pred_2hop_dyn', 'Exploratory deployable: dynamic 2-hop L vs EN channel'),
    ('pred_ra_alloc', 'pred_ra_alloc_en', 'H7 ablation: allocator with calibrated channel vs forced EN channel'),
    ('pred_ra_alloc', 'pred_ra_alloc_ans_q', 'H7 ablation: allocator answer+bridge vs answer only'),
    ('pred_ra_alloc', 'pred_ent_script_2hop_q', 'H7 ablation: learned scorer vs heuristic router (same channel)'),
    ('pred_ra_alloc', 'oracle_both_q', 'H7 gap: allocator vs oracle both (L channel)'),
    ('pred_ra_alloc', 'all_q', 'H7: allocator vs full-MT ceiling (L channel)'),
    ('pred_ra_alloc', 'pred_script_top2_q', 'H7: allocator vs script top-2 (L channel)'),
    ('pred_ra_alloc_ans_q', 'pred_ra_alloc_ans_en', 'H7 ablation: answer-only allocator L vs EN channel'),
    ('pred_ra_alloc_v2', 'pred_ra_alloc', 'H7 pair rule: joint pair vs sequential top-1'),
    ('pred_ra_alloc_v2', 'none', 'H7 v2 allocator vs no MT'),
    ('pred_ra_alloc_v2', 'oracle_both_q', 'H7 v2 gap: joint-pair allocator vs oracle both (L channel)'),
    ('pred_ra_alloc_v2', 'all_q', 'H7 v2: allocator vs full-MT ceiling (L channel)'),
    ('pred_ra_alloc_v2', 'pred_ent_script_2hop_q', 'H7 v2: learned joint allocator vs heuristic router'),
    ('instrL_none', 'none', 'Mechanism: instructions in L vs EN (no evidence MT)'),
    ('instrL_oracle_answer_q', 'oracle_answer_q', 'Mechanism: instructions in L vs EN (oracle answer_doc->L)'),
    ('instrL_oracle_both_q', 'oracle_both_q', 'Mechanism: instructions in L vs EN (oracle both->L)'),
    ('instrL_pred_ra_alloc', 'pred_ra_alloc', 'Mechanism: instructions in L vs EN (RALA allocations)'),
    ('instrL_oracle_answer_en', 'oracle_answer_en', 'Mechanism: instructions in L vs EN (oracle answer_doc->EN)'),
    ('instrL_oracle_answer_en', 'oracle_answer_q', 'Mechanism 2x2: L-instructions+EN-evidence vs EN-instructions+L-evidence'),
    ('instrL_oracle_answer_en', 'instrL_oracle_answer_q', 'Mechanism: EN vs L evidence under L instructions'),
    ('instrL_oracle_both_en', 'oracle_both_en', 'Mechanism: instructions in L vs EN (oracle both->EN)'),
    ('self_para_q', 'none', 'Self-routing: reader-guided two-pass paragraph translation ->L vs no MT'),
    ('self_para_q', 'self_para_en', 'Self-routing: ->L vs ->EN channel'),
    ('self_para_q', 'pred_ra_alloc', 'Self-routing (training-free) vs RALA learned allocator'),
    ('self_para_q', 'pred_ent_script_2hop_q', 'Self-routing vs heuristic router'),
    ('self_para_en', 'none', 'Self-routing: ->EN vs no MT'),
    ('self_support_q', 'none', 'Self-routing: cited-sentence translation ->L vs no MT'),
    ('self_support_q', 'self_support_en', 'Self-routing (sentence): ->L vs ->EN'),
    ('cascade_pred_ra_alloc', 'none', 'Cascade: drift-triggered pass-2 RALA vs no MT'),
    ('cascade_pred_ra_alloc', 'pred_ra_alloc', 'Cascade (pass-1 drift trigger) vs always-translate RALA'),
    ('cascade_oracle_answer_q', 'none', 'Cascade: drift-triggered oracle answer_q vs no MT'),
    ('cascade_oracle_answer_sent_q', 'none', 'Cascade: drift-triggered oracle answer_sent_q vs no MT'),
    ('cascade_oracle_both_q', 'none', 'Cascade: drift-triggered oracle both_q vs no MT'),
    ('cascade_oracle_both_q', 'oracle_both_q', 'Cascade oracle both vs always-translate oracle both'),
    ('cascade_self_para_q', 'none', 'Cascade: drift-triggered pass-2 self_para_q (training-free) vs no MT'),
    ('cascade_self_para_q', 'self_para_q', 'Cascade self_para vs always-translate self_para'),
    ('cascade_self_para_q', 'pred_ra_alloc', 'Cascade self_para (training-free) vs RALA'),
    ('cascade_q_en', 'none', 'Mirror cascade: drift-triggered pass-2 q_en vs no MT'),
    ('cascade_q_en', 'q_en', 'Mirror cascade: drift-triggered q_en vs always q_en'),
    ('q_en', 'all_q', 'Mirror setting: question->EN vs all evidence->L'),
    ('q_en', 'oracle_answer_q', 'Mirror setting: question->EN vs oracle answer_doc->L'),
    ('q_en', 'oracle_both_q', 'Mirror setting: question->EN vs oracle both->L'),
    ('all_q', 'none', 'Mirror setting: all evidence->L vs no MT'),
    ('pred_ra_sent_q', 'none', 'Deployable sentence-level RALA (top-2 E5 sents -> L) vs no MT'),
    ('pred_ra_sent_q', 'pred_ra_alloc', 'Deployable sentence-level RALA vs full-para RALA'),
    ('pred_ra_sent_q', 'pred_ra_alloc_ans_q', 'Deployable sentence-level RALA vs answer-para RALA'),
    ('pred_ra_sent_q', 'oracle_answer_sent_q', 'Deployable sentence-level RALA vs oracle answer sentence'),
    ('cascade_pred_ra_sent_q', 'none', 'Cascade: drift-triggered pred_ra_sent_q vs no MT'),
]

FAMILIES = {
    'H1_role': [('oracle_answer_en', 'oracle_bridge_en'), ('oracle_answer_en', 'random_tok_answer_en'),
                ('oracle_bridge_en', 'random_tok_bridge_en'), ('oracle_answer_en', 'none'), ('oracle_bridge_en', 'none')],
    'H2_interference': [('oracle_both_en', 'all_en'), ('oracle_both_en', 'oracle_both_plus_dist1_en'),
                        ('oracle_both_en', 'oracle_both_plus_dist3_en'), ('all_minus_gold_en', 'none'),
                        ('oracle_both_en', 'none')],
    'H3_target_language': [('oracle_answer_q', 'oracle_answer_en'), ('oracle_both_q', 'oracle_both_en'),
                           ('all_q', 'all_en')],
    'EXP_H1_role_q': [('oracle_answer_q', 'oracle_bridge_q'), ('oracle_bridge_q', 'none'), ('oracle_both_q', 'oracle_answer_q')],
    'EXP_interference_q': [('oracle_both_q', 'oracle_both_plus_dist1_q'), ('all_minus_gold_q', 'none'), ('all_minus_gold_q', 'all_q')],
    'EXP_granularity_q': [('oracle_answer_sent_q', 'none'), ('oracle_answer_sent_q', 'oracle_answer_q'), ('oracle_answer_sent_q', 'oracle_answer_sent_en')],
    'EXP_efficiency_q': [('oracle_both_q', 'all_q'), ('oracle_answer_q', 'none'), ('oracle_both_q', 'none'), ('oracle_answer_q', 'all_q')],
    'H4_query_side': [('q_en', 'none'), ('q_en_oracle_answer_en', 'oracle_answer_en'),
                      ('q_en_oracle_both_en', 'oracle_both_en')],
    'H5_granularity': [('oracle_answer_sent_en', 'none'), ('oracle_answer_sent_en', 'oracle_answer_en'),
                       ('oracle_answer_title_en', 'none'), ('oracle_both_sents_en', 'oracle_both_en')],
    'H7_method': [('pred_ra_alloc', 'random_2p'), ('pred_ra_alloc', 'pred_script_top2'),
                  ('pred_ra_alloc', 'pred_ent_script_2hop'), ('pred_ra_alloc', 'none'),
                  ('pred_ra_alloc', 'all_en')],
    'EXP_deployable_q': [('pred_script_top2_q', 'none'), ('pred_ent_script_2hop_q', 'none'),
                         ('pred_ent_script_2hop_q', 'pred_script_top2_q'),
                         ('pred_script_top2_q', 'pred_script_top2'),
                         ('pred_ent_script_2hop_q', 'pred_ent_script_2hop'),
                         ('pred_ent_script_2hop_q', 'oracle_both_q'),
                         ('pred_2hop_dyn_q', 'none'), ('pred_2hop_dyn_q', 'pred_2hop_dyn')],
    'H7_ablation': [('pred_ra_alloc', 'pred_ra_alloc_en'), ('pred_ra_alloc', 'pred_ra_alloc_ans_q'),
                    ('pred_ra_alloc', 'pred_ent_script_2hop_q'), ('pred_ra_alloc', 'oracle_both_q'),
                    ('pred_ra_alloc_ans_q', 'pred_ra_alloc_ans_en')],
    'H7_pair_rule': [('pred_ra_alloc_v2', 'pred_ra_alloc'), ('pred_ra_alloc_v2', 'none'),
                     ('pred_ra_alloc_v2', 'oracle_both_q'), ('pred_ra_alloc_v2', 'pred_ent_script_2hop_q')],
    'EXP_instr_lang': [('instrL_none', 'none'), ('instrL_oracle_answer_q', 'oracle_answer_q'),
                       ('instrL_oracle_both_q', 'oracle_both_q'), ('instrL_pred_ra_alloc', 'pred_ra_alloc'),
                       ('instrL_oracle_answer_en', 'oracle_answer_en'), ('instrL_oracle_both_en', 'oracle_both_en'),
                       ('instrL_oracle_answer_en', 'oracle_answer_q'),
                       ('instrL_oracle_answer_en', 'instrL_oracle_answer_q')],
    'EXP_self_support': [('self_support_q', 'none'), ('self_support_q', 'self_support_en'),
                         ('self_support_q', 'pred_ra_alloc'), ('self_support_q', 'oracle_answer_sent_q'),
                         ('self_support_en', 'none')],
    'EXP_self_para': [('self_para_q', 'none'), ('self_para_q', 'self_para_en'),
                      ('self_para_q', 'pred_ra_alloc'), ('self_para_q', 'pred_ent_script_2hop_q'),
                      ('self_para_q', 'oracle_answer_q')],
    'EXP_cascade': [('cascade_pred_ra_alloc', 'none'), ('cascade_pred_ra_alloc', 'pred_ra_alloc'),
                    ('cascade_oracle_answer_q', 'none'), ('cascade_oracle_answer_sent_q', 'none'),
                    ('cascade_oracle_both_q', 'none'), ('cascade_oracle_both_q', 'oracle_both_q'),
                    ('cascade_pred_ra_alloc', 'cascade_oracle_answer_q'),
                    ('cascade_self_para_q', 'none'), ('cascade_self_para_q', 'pred_ra_alloc'),
                    ('cascade_self_para_q', 'self_para_q')],
}


def normalize_text_ml(s, lang):
    s = unicodedata.normalize('NFKC', s or '').casefold()
    chars = []
    for ch in s:
        cat = unicodedata.category(ch)
        chars.append(' ' if (cat.startswith('P') or cat.startswith('S')) else ch)
    s = ''.join(chars)
    if lang == 'en':
        s = ARTICLES_RE.sub(' ', s)
    return s


def tokenize_ml(s, lang):
    norm = normalize_text_ml(s, lang)
    if lang in NO_SPACE_LANGS:
        return [ch for ch in norm if not ch.isspace()]
    return norm.split()


def score_answer_ml(pred, gold, lang):
    pt = tokenize_ml(pred, lang)
    gt = tokenize_ml(gold, lang)
    np_ = ''.join(pt) if lang in NO_SPACE_LANGS else ' '.join(pt)
    ng = ''.join(gt) if lang in NO_SPACE_LANGS else ' '.join(gt)
    em = 1.0 if np_ == ng else 0.0
    if lang == 'en':
        if np_ in ('yes', 'no', 'noanswer') and np_ != ng:
            return em, 0.0, 0.0, 0.0
        if ng in ('yes', 'no', 'noanswer') and np_ != ng:
            return em, 0.0, 0.0, 0.0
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


def score_item_v3(pred_rec, label, qlang):
    ans_em, ans_f1, ans_p, ans_r = score_answer_ml(pred_rec['pred_answer'], label['answer'], qlang)
    sup_em, sup_f1, sup_p, sup_r = score_set(pred_rec['pred_support'], label['support'])
    pred_paras = {s.split('.')[0] for s in pred_rec['pred_support'] if '.' in s}
    gold_paras = {s.split('.')[0] for s in label['support'] if '.' in s}
    para_em, para_f1, _, _ = score_set(pred_paras, gold_paras)
    joint_em = ans_em * sup_em
    jp, jr = ans_p * sup_p, ans_r * sup_r
    joint_f1 = (2.0 * jp * jr / (jp + jr)) if (jp + jr) > 0 else 0.0
    sel = set(pred_rec['selected_pids'])
    return dict(
        ans_em=round(ans_em, 6), ans_f1=round(ans_f1, 6),
        sup_em=round(sup_em, 6), sup_f1=round(sup_f1, 6),
        sup_prec=round(sup_p, 6), sup_rec=round(sup_r, 6),
        para_em=round(para_em, 6), para_f1=round(para_f1, 6),
        joint_em=round(joint_em, 6), joint_f1=round(joint_f1, 6),
        parse_ok=1.0 if pred_rec['parse_ok'] else 0.0,
        qa_capped=1.0 if pred_rec['qa_capped'] else 0.0,
        hit_bridge=1.0 if label['bridge_doc'] in sel else 0.0,
        hit_answer=1.0 if label['answer_doc'] in sel else 0.0,
        hit_both=1.0 if (label['bridge_doc'] in sel and label['answer_doc'] in sel) else 0.0,
        mt_src_tokens=pred_rec['mt_src_tokens'],
        q_mt_src_tokens=pred_rec.get('q_mt_src_tokens', 0),
        mt_out_tokens=pred_rec['mt_out_tokens'],
        mt_sentences=pred_rec['mt_sentences'],
        mt_titles=pred_rec['mt_titles'],
        mt_paragraphs=pred_rec['mt_paragraphs'],
        mt_ms=pred_rec['mt_ms'],
        router_ms=pred_rec.get('router_ms', 0.0),
        qa_ms=pred_rec['qa_ms'],
        total_ms=pred_rec['total_ms'],
        prompt_tokens=pred_rec['prompt_tokens'],
        qa_out_tokens=pred_rec['qa_out_tokens'],
        question_translated=1.0 if pred_rec.get('question_translated') else 0.0,
    )


AGG_KEYS = [
    'ans_em', 'ans_f1', 'sup_em', 'sup_f1', 'para_f1', 'joint_em', 'joint_f1',
    'parse_ok', 'qa_capped', 'hit_bridge', 'hit_answer', 'hit_both',
    'mt_src_tokens', 'q_mt_src_tokens', 'mt_out_tokens', 'mt_sentences', 'mt_titles', 'mt_paragraphs',
    'mt_ms', 'router_ms', 'qa_ms', 'total_ms', 'prompt_tokens', 'qa_out_tokens', 'question_translated',
]


def aggregate_v3(items):
    n = len(items)
    if n == 0:
        return {}
    out = dict(n=n)
    for k in AGG_KEYS:
        out[k] = round(sum(x[k] for x in items) / n, 4)
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values; pvals: dict name->p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running = max(running, val)
        adj[k] = round(running, 5)
    return adj


def _paired_test_fast(va, vb, seed_offset=0, n_boot=10000):
    """Vectorised paired bootstrap CI + sign-flip permutation p (same semantics as evaluate.paired_test)."""
    import numpy as np
    a = np.asarray(va, dtype=np.float64)
    b = np.asarray(vb, dtype=np.float64)
    n = a.size
    diffs = a - b
    obs = float(diffs.mean())
    wins_a = int(np.sum(diffs > 1e-12))
    wins_b = int(np.sum(diffs < -1e-12))
    ties = n - wins_a - wins_b
    rng = np.random.default_rng(SEED + seed_offset)
    boots = np.empty(n_boot, dtype=np.float64)
    extreme = 0
    abs_obs = abs(obs)
    block = 2000
    done = 0
    while done < n_boot:
        m = min(block, n_boot - done)
        idx = rng.integers(0, n, size=(m, n))
        boots[done:done + m] = diffs[idx].mean(axis=1)
        signs = rng.integers(0, 2, size=(m, n)).astype(np.float64) * 2.0 - 1.0
        perm = (diffs[None, :] * signs).mean(axis=1)
        extreme += int(np.sum(np.abs(perm) >= abs_obs - 1e-12))
        done += m
    boots.sort()
    ci_lo = boots[int(0.025 * n_boot)]
    ci_hi = boots[int(0.975 * n_boot)]
    p_val = (extreme + 1) / (n_boot + 1)
    return dict(
        n=n,
        mean_a=round(float(a.mean()), 4),
        mean_b=round(float(b.mean()), 4),
        diff=round(obs, 4),
        ci95=[round(float(ci_lo), 4), round(float(ci_hi), 4)],
        p_perm=round(p_val, 4),
        wins_a=wins_a,
        wins_b=wins_b,
        ties=ties,
    )


def contrast(per_item, pol_a, pol_b, qids, metric='ans_f1', seed_offset=0):
    va = [per_item[pol_a][q][metric] for q in qids]
    vb = [per_item[pol_b][q][metric] for q in qids]
    return _paired_test_fast(va, vb, seed_offset=seed_offset)


def uncert_score(rec):
    ent = float(rec.get('ans_mean_entropy', 0.0))
    nll = float(rec.get('ans_mean_nll', 0.0))
    non_ascii = 1.0 if rec.get('non_ascii_ans', False) else 0.0
    bad = 1.0 if (not rec.get('parse_ok', True) or not (rec.get('pred_answer') or '').strip()) else 0.0
    return ent + 0.5 * nll + 1.0 * non_ascii + 1.0 * bad


def quantile(vals, q):
    s = sorted(vals)
    if not s:
        return 0.0
    pos = min(max(int(round(q * (len(s) - 1))), 0), len(s) - 1)
    return s[pos]


def synthesize_luar(none_recs, fallback_recs, tau):
    out, triggered = {}, 0
    for qid, nrec in none_recs.items():
        if uncert_score(nrec) >= tau:
            frec = dict(fallback_recs[qid])
            frec['qa_ms'] = round(nrec['qa_ms'] + frec['qa_ms'], 3)
            frec['total_ms'] = round(nrec['qa_ms'] + frec['total_ms'], 3)
            out[qid] = frec
            triggered += 1
        else:
            out[qid] = dict(nrec)
    return out, triggered / max(len(none_recs), 1)


def pct(x):
    return f'{100.0 * x:.1f}%'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen15b')
    parser.add_argument('--dir-prefix', default='preds_v3_')
    args = parser.parse_args()

    pred_dir_name = f'{args.dir_prefix}{args.model}'
    sample = load('sample.json')
    labels = load('labels.json')
    roles = load('roles_v2.json') if (RUN / 'roles_v2.json').exists() else {}
    audit = load('audit.json')
    mt_log = load('mt_log.json')
    roles_log = load('roles_v2_log.json') if (RUN / 'roles_v2_log.json').exists() else {}
    qa_log = load(f'qa_log_v3_{args.model}.json')

    q_meta = {}
    for row in sample:
        qid = row['id']
        lab = labels[qid]
        pmap = {p['paragraph_id']: p for p in row['candidates']}
        b_lang = pmap[lab['bridge_doc']]['language_code']
        a_lang = pmap[lab['answer_doc']]['language_code']
        ql = lab['question_language']
        q_meta[qid] = dict(
            status=lab['status'], qlang=ql,
            q_script='latin' if ql in LATIN_LANGS else 'non_latin',
            bridge_lang=b_lang, answer_lang=a_lang,
            bridge_script='latin' if b_lang in LATIN_LANGS else 'non_latin',
            answer_script='latin' if a_lang in LATIN_LANGS else 'non_latin',
            bridge_eq_q=(b_lang == ql), answer_eq_q=(a_lang == ql),
            answer_non_latin=(a_lang not in LATIN_LANGS),
        )

    qids_all = [r['id'] for r in sample]
    qids_acc = [q for q in qids_all if q_meta[q]['status'] == 'accepted']
    qids_qua = [q for q in qids_all if q_meta[q]['status'] != 'accepted']
    qids_non_en_q = [q for q in qids_all if q_meta[q]['qlang'] != 'en']
    qids_en_q = [q for q in qids_all if q_meta[q]['qlang'] == 'en']

    raw_preds = {}
    policy_meta = {}
    for policy, category, desc in POLICY_SPECS_V3:
        pred_path = RUN / pred_dir_name / f'{policy}.json'
        if not pred_path.exists():
            continue
        pred_obj = load(f'{pred_dir_name}/{policy}.json')
        require(pred_obj['sample_sha'] == audit['sample_sha'], f'sample_sha mismatch in {policy}')
        require(pred_obj['mt_sha'] == mt_log['mt_sha'], f'mt_sha mismatch in {policy}')
        require(set(pred_obj['records'].keys()) == set(qids_all), f'Missing qids in {policy}')
        raw_preds[policy] = pred_obj['records']
        policy_meta[policy] = dict(category=category, description=desc, pred_sha=sha(pred_path))
    require(raw_preds, 'No completed policies found')

    # LUAR uncertainty-gated adaptive baseline (exploratory for multilingual; thresholds frozen on pilot01 EN)
    luar_diag = {}
    pilot_none_path = ROOT / 'runs' / 'pilot01' / 'preds_qwen15b' / 'none.json' if args.model == 'qwen15b' else \
        ROOT / 'runs' / 'pilot01' / f'preds_{args.model}' / 'none.json'
    if 'none' in raw_preds and 'pred_script_top2' in raw_preds and pilot_none_path.exists():
        pilot_none = json.loads(pilot_none_path.read_bytes())['records']
        cal = [uncert_score(r) for r in pilot_none.values()]
        tau = quantile(cal, 0.50)
        recs, rate = synthesize_luar(raw_preds['none'], raw_preds['pred_script_top2'], tau)
        raw_preds['luar_uncert_script2'] = recs
        policy_meta['luar_uncert_script2'] = dict(category='luar_adaptive', description='Exploratory: pilot01-frozen uncertainty gate -> pred_script_top2 else none', pred_sha='derived')
        luar_diag = dict(calibration_source=str(pilot_none_path.relative_to(ROOT)), tau_50=round(tau, 5), trigger_rate=round(rate, 4))

    completed_policies = list(raw_preds.keys())
    per_item = {}
    for policy in completed_policies:
        per_item[policy] = {qid: score_item_v3(raw_preds[policy][qid], labels[qid], q_meta[qid]['qlang']) for qid in qids_all}

    summary_all, summary_acc, summary_qua = {}, {}, {}
    for p in completed_policies:
        summary_all[p] = aggregate_v3([per_item[p][q] for q in qids_all])
        summary_acc[p] = aggregate_v3([per_item[p][q] for q in qids_acc])
        summary_qua[p] = aggregate_v3([per_item[p][q] for q in qids_qua])

    base_pol = 'none' if 'none' in summary_all else completed_policies[0]
    base_f1 = summary_all[base_pol]['ans_f1']
    all_tok = summary_all['all_en']['mt_src_tokens'] if 'all_en' in summary_all else 0.0
    for p in completed_policies:
        tok = summary_all[p]['mt_src_tokens']
        summary_all[p]['mt_tok_pct_of_all_en'] = round(tok / all_tok, 4) if all_tok > 0 else 0.0
        summary_all[p]['delta_ans_f1_vs_none'] = round(summary_all[p]['ans_f1'] - base_f1, 4)
        summary_all[p]['ans_f1_gain_per_100_mt_tok'] = (
            round((summary_all[p]['ans_f1'] - base_f1) / (tok / 100.0), 4) if tok > 0 else 0.0
        )

    # Contrasts (all items + key subsets)
    subsets = {
        'all': qids_all,
        'accepted': qids_acc,
        'non_en_question': qids_non_en_q,
        'en_question': qids_en_q,
        'q_non_latin': [q for q in qids_all if q_meta[q]['q_script'] == 'non_latin'],
        'q_latin': [q for q in qids_all if q_meta[q]['q_script'] == 'latin'],
        'answer_non_latin': [q for q in qids_all if q_meta[q]['answer_non_latin']],
        'answer_latin': [q for q in qids_all if not q_meta[q]['answer_non_latin']],
    }
    contrasts = {}
    for name, qsub in subsets.items():
        if not qsub:
            continue
        c = {}
        for pa, pb, desc in KEY_CONTRASTS_V3:
            if pa in per_item and pb in per_item:
                r_f1 = contrast(per_item, pa, pb, qsub, 'ans_f1', seed_offset=int(digest(name)[:3], 16) % 1000)
                r_em = contrast(per_item, pa, pb, qsub, 'ans_em', seed_offset=int(digest(name)[:3], 16) % 1000)
                r_jf1 = contrast(per_item, pa, pb, qsub, 'joint_f1', seed_offset=int(digest(name)[:3], 16) % 1000)
                c[f'{pa}_vs_{pb}'] = dict(description=desc, ans_f1=r_f1, ans_em=r_em, joint_f1=r_jf1)
        contrasts[name] = c

    # Holm correction within families (all items)
    holm_out = {}
    for fam, pairs in FAMILIES.items():
        pv = {}
        for pa, pb in pairs:
            key = f'{pa}_vs_{pb}'
            if key in contrasts['all']:
                pv[key] = contrasts['all'][key]['ans_f1']['p_perm']
        if pv:
            adj = holm(pv)
            holm_out[fam] = {k: dict(p=round(pv[k], 5), p_holm=adj[k]) for k in pv}

    # Per-language summary for key policies
    key_pols = [p for p in ('none', 'all_en', 'all_q', 'oracle_bridge_en', 'oracle_answer_en', 'oracle_both_en',
                            'oracle_answer_q', 'oracle_bridge_q', 'oracle_both_q', 'q_en', 'oracle_answer_sent_en',
                            'oracle_answer_sent_q', 'random_tok_answer_en', 'random_2p', 'pred_script_top2',
                            'pred_ent_script_2hop', 'pred_script_top2_q', 'pred_ent_script_2hop_q', 'pred_ra_alloc',
                            'pred_ra_alloc_en', 'pred_ra_alloc_ans_q', 'pred_ra_alloc_v2', 'instrL_none',
                            'instrL_oracle_answer_q', 'instrL_oracle_both_q', 'instrL_pred_ra_alloc',
                            'instrL_oracle_answer_en', 'instrL_oracle_both_en', 'self_support_q',
                            'self_support_en') if p in per_item]
    per_language = {}
    for lang in sorted({q_meta[q]['qlang'] for q in qids_all}):
        lq = [q for q in qids_all if q_meta[q]['qlang'] == lang]
        per_language[lang] = dict(n=len(lq), policies={
            p: dict(ans_em=round(sum(per_item[p][q]['ans_em'] for q in lq) / len(lq), 4),
                    ans_f1=round(sum(per_item[p][q]['ans_f1'] for q in lq) / len(lq), 4),
                    mt_src_tokens=round(sum(per_item[p][q]['mt_src_tokens'] for q in lq) / len(lq), 2))
            for p in key_pols
        })

    # Router diagnostics
    router = {}
    if roles:
        for name, fn in [
            ('pred_script_top2 hit_answer', lambda r, l: l['answer_doc'] in r['pred_script_top2']),
            ('pred_script_top2 hit_bridge', lambda r, l: l['bridge_doc'] in r['pred_script_top2']),
            ('pred_script_top2 hit_both', lambda r, l: set(r['pred_script_top2']) == {l['bridge_doc'], l['answer_doc']}),
            ('pred_ent_script_2hop hit_answer', lambda r, l: r['ent_h2_from_cent1_mt']['best_script_prior'] == l['answer_doc']),
            ('pred_ent_script_2hop hit_bridge', lambda r, l: r['pred_centered_hop1'] == l['bridge_doc']),
            ('pred_ent_script_2hop hit_both', lambda r, l: r['pred_centered_hop1'] == l['bridge_doc'] and r['ent_h2_from_cent1_mt']['best_script_prior'] == l['answer_doc']),
            ('pred_ent_script_2hop answer_in_top2', lambda r, l: l['answer_doc'] in (r['pred_centered_hop1'], r['ent_h2_from_cent1_mt']['best_script_prior'])),
        ]:
            vals = [1.0 if fn(roles[q], labels[q]) else 0.0 for q in qids_all]
            router[name] = round(sum(vals) / len(vals), 4)

    # Error attribution for deployable policies
    attribution = {}
    for pol in [p for p in ('pred_script_top2', 'pred_ent_script_2hop', 'pred_script_top2_q', 'pred_ent_script_2hop_q',
                            'pred_ra_alloc', 'pred_ra_alloc_en', 'pred_ra_alloc_ans_q') if p in per_item]:
        buckets = {'hit_both': [], 'bridge_only': [], 'answer_only': [], 'neither': []}
        for q in qids_all:
            rec = per_item[pol][q]
            hb, ha = rec['hit_bridge'] > 0.5, rec['hit_answer'] > 0.5
            key = 'hit_both' if (hb and ha) else 'bridge_only' if hb else 'answer_only' if ha else 'neither'
            buckets[key].append(rec)
        attribution[pol] = {k: aggregate_v3(v) for k, v in buckets.items() if v}

    summary = dict(
        provenance=dict(
            run=RUN.name, model=args.model, model_repo=qa_log.get('model'),
            sample_sha=audit['sample_sha'], labels_sha=audit['labels_sha'],
            mt_sha=mt_log.get('mt_sha'), mt_q_sha=mt_log.get('mt_q_sha'), qmt_sha=mt_log.get('qmt_sha'),
            roles_v2_sha=roles_log.get('roles_v2_sha'),
            n=len(qids_all), n_accepted=len(qids_acc), n_quarantined=len(qids_qua),
            completed_policies=completed_policies,
            preregistration='PREREGISTRATION_V3.md',
        ),
        policy_meta=policy_meta,
        luar_calibration=luar_diag,
        summary_all=summary_all,
        summary_accepted=summary_acc,
        summary_quarantined=summary_qua,
        contrasts=contrasts,
        holm=holm_out,
        per_language=per_language,
        router_recall=router,
        error_attribution=attribution,
    )
    save(f'eval_v3_summary_{args.model}.json', summary)
    save(f'per_item_eval_v3_{args.model}.json', per_item)

    # ---------------- Markdown report ----------------
    L = []
    L.append(f'# V3 Multilingual Translation-Budget Report (`{RUN.name}` / `{args.model}`)')
    L.append('')
    L.append(f'- **Reader**: `{qa_log.get("model")}` (greedy, max_new_tokens=96)')
    L.append(f'- **Sample**: `n={len(qids_all)}` (`{len(qids_acc)}` accepted + `{len(qids_qua)}` quarantined; '
             f'24 question languages, 40/language; split `{audit.get("split")}`)')
    L.append(f'- **Pre-registration**: `PREREGISTRATION_V3.md`; LUAR gate: `{luar_diag}`')
    L.append('')
    L.append('## 1. Main Results (All Items, multilingual-aware scoring)')
    L.append('')
    L.append('| Policy | Category | Ans EM | Ans F1 | Sup F1 | Joint F1 | MT Src Tok (% all_en) | Gain/100 tok | Total ms | Parse OK |')
    L.append('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for p in completed_policies:
        s = summary_all[p]
        L.append(f"| `{p}` | {policy_meta[p]['category']} | {pct(s['ans_em'])} | {pct(s['ans_f1'])} | {pct(s['sup_f1'])} | "
                 f"{pct(s['joint_f1'])} | {s['mt_src_tokens']:.1f} ({100*s['mt_tok_pct_of_all_en']:.1f}%) | "
                 f"{s['ans_f1_gain_per_100_mt_tok']:.3f} | {s['total_ms']:.1f} | {pct(s['parse_ok'])} |")
    L.append('')
    L.append('## 2. Pre-Registered Contrasts (All Items; paired Δ Ans F1, 95% CI, permutation p, Holm p)')
    L.append('')
    L.append('| Contrast | Δ F1 (95% CI) | p | p_Holm | Δ EM | Δ Joint F1 | W/L/T |')
    L.append('|---|---:|---:|---:|---:|---:|---:|')
    for pa, pb, desc in KEY_CONTRASTS_V3:
        key = f'{pa}_vs_{pb}'
        if key not in contrasts['all']:
            continue
        r = contrasts['all'][key]
        f1 = r['ans_f1']
        hp = ''
        for fam, d in holm_out.items():
            if key in d:
                hp = f"{d[key]['p_holm']:.4f}"
        L.append(f"| {desc} (`{pa}` − `{pb}`) | {100*f1['diff']:+.1f} [{100*f1['ci95'][0]:+.1f}, {100*f1['ci95'][1]:+.1f}] | "
                 f"{f1['p_perm']:.4f} | {hp} | {100*r['ans_em']['diff']:+.1f} | {100*r['joint_f1']['diff']:+.1f} | "
                 f"{f1['wins_a']}/{f1['wins_b']}/{f1['ties']} |")
    L.append('')
    L.append('## 3. Question-Language Script Strata (key contrasts Δ Ans F1, p)')
    L.append('')
    strata = ['q_latin', 'q_non_latin', 'answer_latin', 'answer_non_latin', 'en_question', 'non_en_question']
    L.append('| Contrast | ' + ' | '.join(f'{s} (n={len(subsets[s])})' for s in strata if s in contrasts) + ' |')
    L.append('|---|' + '---:|' * len([s for s in strata if s in contrasts]))
    for pa, pb, desc in KEY_CONTRASTS_V3:
        key = f'{pa}_vs_{pb}'
        if not any(key in contrasts.get(s, {}) for s in strata):
            continue
        cells = []
        for s in strata:
            if s in contrasts and key in contrasts[s]:
                r = contrasts[s][key]['ans_f1']
                cells.append(f"{100*r['diff']:+.1f} ({r['p_perm']:.3f})")
            else:
                cells.append('—')
        L.append(f'| `{pa}` − `{pb}` | ' + ' | '.join(c for s, c in zip([x for x in strata if x in contrasts], cells)) + ' |')
    L.append('')
    L.append('## 4. Per-Question-Language Ans F1 (%)')
    L.append('')
    L.append('| Lang | n | ' + ' | '.join(f'`{p}`' for p in key_pols) + ' |')
    L.append('|---|---:|' + '---:|' * len(key_pols))
    for lang, d in per_language.items():
        L.append(f"| {lang} | {d['n']} | " + ' | '.join(f"{100*d['policies'][p]['ans_f1']:.1f}" for p in key_pols) + ' |')
    L.append('')
    if router:
        L.append('## 5. Router Role-Hit Diagnostics')
        L.append('')
        for k, v in router.items():
            L.append(f'- {k}: `{100*v:.1f}%`')
        L.append('')
    if attribution:
        L.append('## 6. Error Attribution by Gold Role Hit (Ans F1)')
        L.append('')
        L.append('| Policy | hit_both | bridge_only | answer_only | neither |')
        L.append('|---|---:|---:|---:|---:|')
        for pol, d in attribution.items():
            def g(k):
                return f"{100*d[k]['ans_f1']:.1f}% (n={d[k]['n']})" if k in d else '—'
            L.append(f"| `{pol}` | {g('hit_both')} | {g('bridge_only')} | {g('answer_only')} | {g('neither')} |")
        L.append('')
    report_path = RUN / f'REPORT_V3_{args.model}.md'
    report_path.write_text('\n'.join(L) + '\n', encoding='utf8')
    print(f'Saved {report_path} and eval_v3_summary_{args.model}.json')
    for p in completed_policies:
        s = summary_all[p]
        print(f"{p:28s} ({policy_meta[p]['category']:20s}) | EM={pct(s['ans_em'])} F1={pct(s['ans_f1'])} "
              f"Sup={pct(s['sup_f1'])} JF1={pct(s['joint_f1'])} | MT={s['mt_src_tokens']:.1f} ({100*s['mt_tok_pct_of_all_en']:.1f}%)")


if __name__ == '__main__':
    main()
