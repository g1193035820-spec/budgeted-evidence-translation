"""Enhanced non-oracle evidence role, script, entity-bridge, and LUAR perplexity router.

Strictly reads ONLY sample.json and mt.json — NEVER reads labels.json.
Produces roles_v2.json containing:
  1. Static multilingual E5 similarity (raw, unsupervised within-script centered, script-prior).
  2. Original whole-passage dynamic 2-hop E5 (for exact pilot01 replication).
  3. Explicit bridge-entity + hop-2 sub-query extraction via Qwen2.5-1.5B-Instruct
     (both zero-MT from original hop-1 and post-MT from translated hop-1), scored against
     candidate paragraphs AND candidate titles with multilingual E5 + normalized lexical title bonus
     + unsupervised within-script centering.
  4. LUAR-style reader native comprehension difficulty per candidate passage
     (bits-per-char / NLL-per-char & token fertility via single Qwen2.5-1.5B forward pass).
"""
import gc
import json
import math
import re
import statistics
import unicodedata
import torch.nn.functional as F
from src.common.common import RUN, load, require, save, sha
from src.common.models import clock, device, open_model, torch
from src.routing.roles import encode_texts, para_text_mt, para_text_orig

LATIN_LANGS = {'de', 'es', 'fr', 'id', 'it', 'nl', 'pl', 'pt', 'sv', 'sw', 'tr', 'vi', 'en'}
SCRIPT_PRIOR_BONUS = 0.04  # Calibrated on pilot01 E5 cross-script gap (0.026-0.047)

ENT_SYSTEM_PROMPT = (
    'You are an assistant for multi-hop question answering. '
    'Given a multi-hop question and a first-hop passage (which may be in any language), '
    'identify the intermediate bridge entity needed for the second hop and write a short English follow-up query. '
    'Respond ONLY with a single valid JSON object: '
    '{"bridge_entity": "<short entity name>", "hop2_query": "<short English follow-up question>"}'
)

ENT_USER_TEMPLATE = (
    'Question: {question}\n\n'
    'First-hop passage:\n{passage}\n\n'
    'Return ONLY JSON with keys "bridge_entity" and "hop2_query".'
)


def norm_text(s):
    s = unicodedata.normalize('NFKC', s or '').casefold()
    return ' '.join(re.findall(r'\w+', s))


def title_match_bonus(entity, title):
    ne = norm_text(entity)
    nt = norm_text(title)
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


def within_script_center(scores_by_pid, candidates):
    """Unsupervised per-question within-script mean centering (zero hyperparameters)."""
    pmap = {p['paragraph_id']: p for p in candidates}
    non_en = [p['paragraph_id'] for p in candidates if p['language_code'] != 'en']
    lat = [scores_by_pid[pid] for pid in non_en if pmap[pid]['language_code'] in LATIN_LANGS]
    nl = [scores_by_pid[pid] for pid in non_en if pmap[pid]['language_code'] not in LATIN_LANGS]
    if len(lat) >= 2 and len(nl) >= 2:
        m_lat = statistics.mean(lat)
        m_nl = statistics.mean(nl)
        return {
            pid: scores_by_pid[pid] - (m_lat if pmap[pid]['language_code'] in LATIN_LANGS else m_nl)
            for pid in scores_by_pid
        }
    return dict(scores_by_pid)


def z_norm(values_by_pid, pids):
    vals = [values_by_pid[p] for p in pids]
    if len(vals) < 2:
        return {p: 0.0 for p in pids}
    mu = statistics.mean(vals)
    sd = statistics.stdev(vals)
    if sd < 1e-8:
        return {p: 0.0 for p in pids}
    return {p: (values_by_pid[p] - mu) / sd for p in pids}


def parse_entity_json(raw_text, fallback_question):
    cleaned = raw_text.strip()
    if cleaned.startswith('```'):
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned).strip()
    obj = None
    try:
        p = json.loads(cleaned)
        if isinstance(p, dict):
            obj = p
    except Exception:
        m = re.search(r'\{.*\}', cleaned, flags=re.DOTALL)
        if m:
            try:
                p = json.loads(m.group(0))
                if isinstance(p, dict):
                    obj = p
            except Exception:
                pass
    if obj is not None:
        be = str(obj.get('bridge_entity') or '').strip()
        hq = str(obj.get('hop2_query') or '').strip()
        if be or hq:
            return be, (hq or fallback_question), True
    m_be = re.search(r'"bridge_entity"\s*:\s*"([^"]*)"', cleaned)
    m_hq = re.search(r'"hop2_query"\s*:\s*"([^"]*)"', cleaned)
    be = m_be.group(1).strip() if m_be else ''
    hq = m_hq.group(1).strip() if m_hq else fallback_question
    return be, hq, False


@torch.inference_mode()
def extract_bridge_entity(qtok, qmodel, question, passage_text):
    messages = [
        {'role': 'system', 'content': ENT_SYSTEM_PROMPT},
        {'role': 'user', 'content': ENT_USER_TEMPLATE.format(question=question, passage=passage_text[:1800])},
    ]
    prompt = qtok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = qtok(prompt, return_tensors='pt', truncation=True, max_length=2048).to(device)
    ptok = int(enc['input_ids'].shape[1])
    t0 = clock()
    out = qmodel.generate(
        **enc,
        max_new_tokens=48,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=qtok.eos_token_id,
    )
    ms = (clock() - t0) * 1000.0
    raw = qtok.decode(out[0][ptok:], skip_special_tokens=True).strip()
    be, hq, ok = parse_entity_json(raw, question)
    return dict(bridge_entity=be, hop2_query=hq, parse_ok=ok, raw=raw, ms=round(ms, 3))


@torch.inference_mode()
def compute_passage_comprehension(qtok, qmodel, text):
    """Single forward-pass native comprehension difficulty (LUAR passage-level signal)."""
    t0 = clock()
    enc = qtok(text, return_tensors='pt', truncation=True, max_length=1024).to(device)
    input_ids = enc['input_ids']
    n_tok = int(input_ids.shape[1])
    if n_tok < 2:
        return dict(nll_per_tok=0.0, nll_per_char=0.0, tok_fertility=0.0, n_tokens=n_tok, ms=0.0)
    out = qmodel(input_ids=input_ids, labels=input_ids)
    mean_nll = float(out.loss.item())
    ms = (clock() - t0) * 1000.0
    total_nll = mean_nll * (n_tok - 1)
    n_chars = max(len(text), 1)
    return dict(
        nll_per_tok=round(mean_nll, 5),
        nll_per_char=round(total_nll / n_chars, 5),
        tok_fertility=round(n_tok / n_chars, 5),
        n_tokens=n_tok,
        ms=round(ms, 3),
    )


@torch.inference_mode()
def main():
    rows = load('sample.json')
    mt = load('mt.json')

    # Phase 1: Multilingual E5 embeddings & static/old-dynamic scores
    print(f'[roles_v2] Phase 1: E5 static + title + old 2-hop on {len(rows)} items...', flush=True)
    etok, emodel = open_model('e5')
    _ = encode_texts(etok, emodel, ['query: warmup', 'passage: warmup'])

    p_embs_cache = {}
    t_embs_cache = {}
    results = {}
    t_e5_start = clock()

    for idx, row in enumerate(rows, 1):
        qid = row['id']
        cands = row['candidates']
        pids = [p['paragraph_id'] for p in cands]
        pmap = {p['paragraph_id']: p for p in cands}
        non_en_idx = [i for i, p in enumerate(cands) if p['language_code'] != 'en']
        non_en_pids = [pids[i] for i in non_en_idx]
        require(len(non_en_idx) >= 2, f'Expected >=2 non-en candidates for {qid}')

        t0 = clock()
        q_emb = encode_texts(etok, emodel, [f"query: {row['question']}"])[0]
        p_texts_orig = [f"passage: {para_text_orig(p)}" for p in cands]
        p_embs_orig = encode_texts(etok, emodel, p_texts_orig)
        sim_q_list = (p_embs_orig @ q_emb).tolist()
        ms_static = (clock() - t0) * 1000.0

        # Title embeddings for entity-bridge hop-2 matching (negligible latency)
        t_title0 = clock()
        t_texts_orig = [f"passage: {(p.get('title') or '').strip() or para_text_orig(p)[:80]}" for p in cands]
        t_embs_orig = encode_texts(etok, emodel, t_texts_orig, max_length=64)
        ms_titles = (clock() - t_title0) * 1000.0

        p_embs_cache[qid] = p_embs_orig.cpu()
        t_embs_cache[qid] = t_embs_orig.cpu()

        sim_q = {pid: round(v, 6) for pid, v in zip(pids, sim_q_list)}
        sim_q_cent = {k: round(v, 6) for k, v in within_script_center(sim_q, cands).items()}
        sim_q_sp = {
            pid: round(sim_q[pid] + (SCRIPT_PRIOR_BONUS if pmap[pid]['language_code'] not in LATIN_LANGS else 0.0), 6)
            for pid in pids
        }

        ranked_non_en = sorted(non_en_pids, key=lambda pid: (-sim_q[pid], pid))
        ranked_centered = sorted(non_en_pids, key=lambda pid: (-sim_q_cent[pid], pid))
        ranked_script_prior = sorted(non_en_pids, key=lambda pid: (-sim_q_sp[pid], pid))

        hop1_pid = ranked_non_en[0]
        hop1_idx = pids.index(hop1_pid)
        rem_non_en = [i for i in non_en_idx if i != hop1_idx]

        # Old whole-passage 2-hop (orig & dynamic)
        t1 = clock()
        h1_orig_text = para_text_orig(cands[hop1_idx])
        h1_orig_emb = encode_texts(
            etok, emodel, [f"query: {h1_orig_text}", f"query: {row['question']} {h1_orig_text}"]
        )
        sim_h2_orig_only = (p_embs_orig @ h1_orig_emb[0]).tolist()
        sim_h2_orig_joint = (p_embs_orig @ h1_orig_emb[1]).tolist()
        ms_h2_orig = (clock() - t1) * 1000.0

        t2 = clock()
        h1_mt_text = para_text_mt(cands[hop1_idx], mt[qid])
        h1_mt_emb = encode_texts(
            etok, emodel, [f"query: {h1_mt_text}", f"query: {row['question']} {h1_mt_text}"]
        )
        sim_h2_dyn_only = (p_embs_orig @ h1_mt_emb[0]).tolist()
        sim_h2_dyn_joint = (p_embs_orig @ h1_mt_emb[1]).tolist()
        ms_h2_dyn = (clock() - t2) * 1000.0

        results[qid] = dict(
            sim_q=sim_q,
            sim_q_centered=sim_q_cent,
            sim_q_script_prior=sim_q_sp,
            sim_h2_orig_only={pid: round(v, 6) for pid, v in zip(pids, sim_h2_orig_only)},
            sim_h2_orig_joint={pid: round(v, 6) for pid, v in zip(pids, sim_h2_orig_joint)},
            sim_h2_dyn_only={pid: round(v, 6) for pid, v in zip(pids, sim_h2_dyn_only)},
            sim_h2_dyn_joint={pid: round(v, 6) for pid, v in zip(pids, sim_h2_dyn_joint)},
            ranked_non_en=ranked_non_en,
            ranked_centered=ranked_centered,
            ranked_script_prior=ranked_script_prior,
            pred_hop1=hop1_pid,
            pred_top2=ranked_non_en[:2],
            pred_centered_hop1=ranked_centered[0],
            pred_centered_top2=ranked_centered[:2],
            pred_script_top1=ranked_script_prior[0],
            pred_script_top2=ranked_script_prior[:2],
            pred_hop2_orig=pids[max(rem_non_en, key=lambda i: (sim_h2_orig_only[i], -i))],
            pred_hop2_orig_joint=pids[max(rem_non_en, key=lambda i: (sim_h2_orig_joint[i], -i))],
            pred_hop2_dyn=pids[max(rem_non_en, key=lambda i: (sim_h2_dyn_only[i], -i))],
            pred_hop2_dyn_joint=pids[max(rem_non_en, key=lambda i: (sim_h2_dyn_joint[i], -i))],
            e5_ms_static=round(ms_static, 3),
            e5_ms_titles=round(ms_titles, 3),
            e5_ms_h2_orig=round(ms_static + ms_h2_orig, 3),
            e5_ms_h2_dyn=round(ms_static + ms_h2_dyn, 3),
        )
        if idx % 100 == 0 or idx == len(rows):
            print(f'  [E5] {idx}/{len(rows)} ({clock() - t_e5_start:.1f}s)', flush=True)

    # Free E5 before loading Qwen2.5-1.5B-Instruct
    del emodel, etok
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()

    # Phase 2: Qwen2.5-1.5B-Instruct explicit bridge-entity extraction + LUAR passage perplexity (resumable)
    ckpt_name = 'roles_v2_phase2_ckpt.json'
    p2_ckpt = load(ckpt_name) if (RUN / ckpt_name).exists() else {}
    todo = [r for r in rows if r['id'] not in p2_ckpt]
    print(f'[roles_v2] Phase 2: Qwen1.5B entity extraction & LUAR ppl ({len(p2_ckpt)} cached, {len(todo)} todo)...', flush=True)
    if todo:
        qtok, qmodel = open_model('qwen')
        _ = extract_bridge_entity(qtok, qmodel, 'Warmup?', 'Warmup passage.')
        t_q_start = clock()
        for idx, row in enumerate(todo, 1):
            qid = row['id']
            cands = row['candidates']
            pmap = {p['paragraph_id']: p for p in cands}
            ro = results[qid]
            non_en_pids = ro['ranked_non_en']
            h1_pid = ro['pred_centered_hop1']
            p = pmap[h1_pid]

            ent_orig = extract_bridge_entity(qtok, qmodel, row['question'], para_text_orig(p))
            ent_mt = extract_bridge_entity(qtok, qmodel, row['question'], para_text_mt(p, mt[qid]))

            ppl_info = {}
            ppl_ms_total = 0.0
            for pid in non_en_pids:
                info = compute_passage_comprehension(qtok, qmodel, para_text_orig(pmap[pid]))
                ppl_info[pid] = info
                ppl_ms_total += info['ms']

            z_sim = z_norm(ro['sim_q'], non_en_pids)
            z_npc = z_norm({pid: ppl_info[pid]['nll_per_char'] for pid in non_en_pids}, non_en_pids)
            z_fert = z_norm({pid: ppl_info[pid]['tok_fertility'] for pid in non_en_pids}, non_en_pids)
            luar_score = {pid: round(z_sim[pid] + 0.5 * z_npc[pid] + 0.5 * z_fert[pid], 6) for pid in non_en_pids}
            luar_ranked = sorted(non_en_pids, key=lambda pid: (-luar_score[pid], pid))

            p2_ckpt[qid] = dict(
                ent_cent1_orig=ent_orig,
                ent_cent1_mt=ent_mt,
                luar_ppl=ppl_info,
                luar_ppl_score=luar_score,
                luar_ppl_ranked=luar_ranked,
                luar_ppl_top1=luar_ranked[0],
                luar_ppl_top2=luar_ranked[:2],
                luar_ppl_ms=round(ppl_ms_total, 3),
            )
            if idx % 32 == 0 or idx == len(todo):
                save(ckpt_name, p2_ckpt)
                print(f'  [Qwen-Router] {idx}/{len(todo)} ({clock() - t_q_start:.1f}s)', flush=True)
        del qmodel, qtok
        if device == 'cuda':
            torch.cuda.empty_cache()

    for row in rows:
        qid = row['id']
        results[qid].update(p2_ckpt[qid])

    # Phase 3: Score explicit bridge-entity hop-2 queries with E5 (against cached para & title embeddings!)
    print(f'[roles_v2] Phase 3: E5 entity+title hop-2 scoring on {len(rows)} items...', flush=True)
    etok, emodel = open_model('e5')
    _ = encode_texts(etok, emodel, ['query: warmup'])
    t_e3 = clock()

    for idx, row in enumerate(rows, 1):
        qid = row['id']
        cands = row['candidates']
        pids = [p['paragraph_id'] for p in cands]
        pmap = {p['paragraph_id']: p for p in cands}
        non_en_pids = [p['paragraph_id'] for p in cands if p['language_code'] != 'en']
        ro = results[qid]

        p_embs = p_embs_cache[qid].to(device)
        t_embs = t_embs_cache[qid].to(device)

        def score_ent_hop2(h1_pid, ent_obj):
            be = ent_obj['bridge_entity']
            hq = ent_obj['hop2_query']
            q_para = f"query: {be}. {hq}".strip() if be else f"query: {hq}"
            q_title = f"query: {be}" if be else f"query: {hq}"
            t0 = clock()
            embs = encode_texts(etok, emodel, [q_para, q_title], max_length=128)
            sp_list = (p_embs @ embs[0]).tolist()
            st_list = (t_embs @ embs[1]).tolist()
            ms = (clock() - t0) * 1000.0

            raw_scores = {}
            for pid, sp_v, st_v in zip(pids, sp_list, st_list):
                tb = title_match_bonus(be, pmap[pid].get('title', ''))
                raw_scores[pid] = 0.55 * sp_v + 0.45 * st_v + tb

            cent_scores = within_script_center(raw_scores, cands)
            sp_scores = {
                pid: raw_scores[pid] + (SCRIPT_PRIOR_BONUS if pmap[pid]['language_code'] not in LATIN_LANGS else 0.0)
                for pid in pids
            }
            rem = [pid for pid in non_en_pids if pid != h1_pid]
            best_raw = max(rem, key=lambda p: (raw_scores[p], -pids.index(p)))
            best_cent = max(rem, key=lambda p: (cent_scores[p], -pids.index(p)))
            best_sp = max(rem, key=lambda p: (sp_scores[p], -pids.index(p)))
            return dict(
                best_raw=best_raw,
                best_centered=best_cent,
                best_script_prior=best_sp,
                top_centered_margin=round(
                    cent_scores[best_cent] - sorted([cent_scores[p] for p in rem], reverse=True)[1]
                    if len(rem) >= 2 else 0.0,
                    6,
                ),
                scores_raw={p: round(raw_scores[p], 6) for p in pids},
                scores_centered={p: round(cent_scores[p], 6) for p in pids},
                e5_ms=round(ms, 3),
            )

        ro['ent_h2_from_cent1_orig'] = score_ent_hop2(ro['pred_centered_hop1'], ro['ent_cent1_orig'])
        ro['ent_h2_from_cent1_mt'] = score_ent_hop2(ro['pred_centered_hop1'], ro['ent_cent1_mt'])

        # Convenience top-level fields
        ro['pred_ent_cent_hop2_orig'] = ro['ent_h2_from_cent1_orig']['best_centered']
        ro['pred_ent_cent_hop2_mt'] = ro['ent_h2_from_cent1_mt']['best_centered']

        if idx % 100 == 0 or idx == len(rows):
            print(f'  [E5-Entity] {idx}/{len(rows)} ({clock() - t_e3:.1f}s)', flush=True)

    save('roles_v2.json', results)
    save(
        'roles_v2_log.json',
        dict(
            n=len(results),
            script_prior_bonus=SCRIPT_PRIOR_BONUS,
            ent_cent1_orig_parse_ok=sum(r['ent_cent1_orig']['parse_ok'] for r in results.values()),
            ent_cent1_mt_parse_ok=sum(r['ent_cent1_mt']['parse_ok'] for r in results.values()),
            mean_ent_ms_orig=round(sum(r['ent_cent1_orig']['ms'] for r in results.values()) / len(results), 3),
            mean_ent_ms_mt=round(sum(r['ent_cent1_mt']['ms'] for r in results.values()) / len(results), 3),
            mean_luar_ppl_ms=round(sum(r['luar_ppl_ms'] for r in results.values()) / len(results), 3),
            roles_v2_sha=sha(RUN / 'roles_v2.json'),
            sample_sha=sha(RUN / 'sample.json'),
            mt_sha=sha(RUN / 'mt.json'),
        ),
    )
    print(f'Saved roles_v2.json ({len(results)} items)', flush=True)


if __name__ == '__main__':
    main()
