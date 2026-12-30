"""V3 Frozen multilingual QA runner (24 question languages, role/language/granularity policies).

Strict separation:
- Deployable / control / ceiling / random-paragraph / query_side policies NEVER receive labels.json.
- Oracle / token-matched / granularity / interference / query_evidence policies receive labels.json
  ONLY for unit selection (never in the QA prompt).
- Language-aware prompt: English questions use the identical V2 prompt; non-English questions are
  instructed to answer in the original question language.
"""
import argparse
import os
import gc
import json
import math
import re
from pathlib import Path

import torch.nn.functional as F
from src.common.common import ROOT, MODEL_CACHE, RUN, digest, load, require, save, sha
from src.inference.answer import MAX_NEW_TOKENS, SYSTEM_PROMPT, USER_TEMPLATE, parse_response, valid_sentence_ids
from src.inference.answer_v2 import compute_uncertainty, open_reader as _open_reader_v2
from src.common.models import clock, device, open_model, torch
from src.allocation.accounting import include_first_pass, marginal_probe, extra_router_ms
from src.allocation.policies import build_context
from src.allocation.policies_v3 import (
    DEPLOYABLE_CATEGORIES_V3,
    ORACLE_CATEGORIES_V3,
    POLICY_SPECS_V3,
    bank_for,
    select_units_v3,
    summarize_mt_cost_v3,
)

LANG_NAMES = {
    'ar': 'Arabic', 'bn': 'Bengali', 'de': 'German', 'el': 'Greek', 'en': 'English',
    'es': 'Spanish', 'fa': 'Persian', 'fr': 'French', 'hi': 'Hindi', 'id': 'Indonesian',
    'it': 'Italian', 'ja': 'Japanese', 'ko': 'Korean', 'nl': 'Dutch', 'pl': 'Polish',
    'pt': 'Portuguese', 'ru': 'Russian', 'sv': 'Swedish', 'sw': 'Swahili', 'th': 'Thai',
    'tr': 'Turkish', 'ur': 'Urdu', 'vi': 'Vietnamese', 'zh': 'Chinese',
}

SYSTEM_PROMPT_ML = (
    'You are a precise multi-hop question answering assistant. '
    'Candidate passages may be in English or other languages. '
    'Each sentence starts with an ID tag such as [p00.0]. '
    'Answer the question concisely in the SAME language as the original question, using only the given passages. '
    'List ALL supporting sentence IDs required across every hop of the reasoning chain '
    '(both the bridge/linking sentence(s) and the final answer sentence(s), typically 2 to 4 IDs). '
    'Respond ONLY with a single valid JSON object using this exact schema: '
    '{"answer": "<short answer in the original question language>", "support": ["p00.0", "p01.2"]}'
)
USER_TEMPLATE_ML = (
    'Passages:\n{context}\n\n'
    'Question ({lang_name}): {question}\n\n'
    'Return ONLY a valid JSON object with keys "answer" (short answer span in {lang_name}, no explanation) '
    'and "support" (list of ALL multi-hop supporting sentence IDs, e.g. ["p00.0", "p03.1"]).'
)
USER_TEMPLATE_ML_Q = (
    'Passages:\n{context}\n\n'
    'Question ({lang_name}): {question}\n'
    'English translation of the question: {question_en}\n\n'
    'Return ONLY a valid JSON object with keys "answer" (short answer span in {lang_name}, no explanation) '
    'and "support" (list of ALL multi-hop supporting sentence IDs, e.g. ["p00.0", "p03.1"]).'
)


def open_reader_v3(model_tag, compute_dtype=None, *, save_metadata=True):
    if model_tag in ('qwen15b', 'qwen7b_4bit'):
        return _open_reader_v2(model_tag, save_metadata=save_metadata)
    import transformers as hf
    specs = {
        'qwen3b_4bit': (MODEL_CACHE / 'qwen3b', 'Qwen/Qwen2.5-3B-Instruct', 'qwen3b_4bit_model.json'),
        'mistral7b_4bit': (MODEL_CACHE / 'mistral7b', 'mistralai/Mistral-7B-Instruct-v0.3', 'mistral7b_4bit_model.json'),
    }
    require(model_tag in specs, f'Unknown model_tag: {model_tag}')
    base, repo, meta_name = specs[model_tag]
    require((base / 'config.json').is_file(), f'Missing local weights for {model_tag} in {base}')
    bnb_cfg = hf.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16 if compute_dtype is None else compute_dtype,
        bnb_4bit_use_double_quant=True,
    )
    tok = hf.AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=True)
    if not hasattr(tok, 'apply_chat_template'):
        # transformers 4.46 + absolute local path can return False for the fast Llama tokenizer
        # (Mistral); retry with a relative path, then with the slow (sentencepiece) tokenizer.
        try:
            rel = os.path.relpath(str(base), os.getcwd())
            tok = hf.AutoTokenizer.from_pretrained(rel, local_files_only=True, use_fast=True)
        except Exception:
            tok = None
    if not hasattr(tok, 'apply_chat_template'):
        tok = hf.AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=False)
    require(hasattr(tok, 'apply_chat_template'), 'Tokenizer failed to load')
    model = hf.AutoModelForCausalLM.from_pretrained(
        base,
        quantization_config=bnb_cfg,
        device_map={'': 0},
        local_files_only=True,
        use_safetensors=True,
    )
    model.eval()
    if not save_metadata:
        return tok, model, f'{repo} (4-bit NF4)'
    manifest_path = base / 'download_manifest.json'
    meta = {}
    if manifest_path.is_file():
        man = json.loads(manifest_path.read_bytes())
        meta = dict(revision=man.get('revision'), download_manifest_sha=sha(manifest_path))
    save(
        meta_name,
        dict(
            model=repo,
            quantization='bitsandbytes_nf4_double_quant_fp16_compute',
            torch=torch.__version__,
            transformers=hf.__version__,
            device=torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
            sample_sha=sha(RUN / 'sample.json'),
            **meta,
        ),
    )
    return tok, model, f'{repo} (4-bit NF4)'


_INSTR_TEMPLATES = None


def _instr_templates():
    global _INSTR_TEMPLATES
    if _INSTR_TEMPLATES is None:
        p = RUN / 'instr_templates.json'
        if not p.exists():
            p = ROOT / 'runs' / 'val24' / 'instr_templates.json'
        _INSTR_TEMPLATES = json.loads(p.read_text(encoding='utf-8'))['templates'] if p.exists() else {}
    return _INSTR_TEMPLATES


def build_prompt_text(tok, row, context, q_en_text=None, instr_l=False):
    qlang = row['question_language']
    if qlang == 'en':
        messages = [
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': USER_TEMPLATE.format(context=context, question=row['question'])},
        ]
    else:
        lang_name = LANG_NAMES.get(qlang, qlang)
        tpl = _instr_templates().get(qlang) if (instr_l and not q_en_text) else None
        if tpl is not None:
            plabel = tpl['passages'] if tpl['passages'].rstrip().endswith((': ', '：', ':')) else tpl['passages'].rstrip() + ':'
            user = (f"{plabel}\n{context}\n\n{tpl['question_prefix']} {row['question']}\n\n"
                    + tpl['return_en'].format(lang_name=lang_name))
            messages = [
                {'role': 'system', 'content': tpl['system']},
                {'role': 'user', 'content': user},
            ]
        else:
            if q_en_text:
                user = USER_TEMPLATE_ML_Q.format(context=context, question=row['question'], lang_name=lang_name, question_en=q_en_text)
            else:
                user = USER_TEMPLATE_ML.format(context=context, question=row['question'], lang_name=lang_name)
            messages = [
                {'role': 'system', 'content': SYSTEM_PROMPT_ML},
                {'role': 'user', 'content': user},
            ]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


BATCH_BY_MODEL = {
    'qwen15b': 4,
    'qwen3b_4bit': 4,
    # Benchmarked on val24: for the 4-bit 7B models batch 1 is faster than batch 2 (2.7-3.8 s/item
    # vs 4.1-6.3 s/item; batch 2 approaches the 8 GB VRAM limit and thrashes).
    'qwen7b_4bit': 1,
    'mistral7b_4bit': 1,
}


@torch.inference_mode()
def run_batch_qa_v3(tok, model, prompt_texts, valid_sids_list):
    """Batched greedy generation with left padding. Greedy decoding is item-independent, so each
    item's output matches single-item decoding up to floating-point batch-order effects; qa_ms is
    reported as the amortized per-item latency (batch wall time / batch size)."""
    b = len(prompt_texts)
    prev_side = tok.padding_side
    tok.padding_side = 'left'
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:
        enc = tok(prompt_texts, return_tensors='pt', padding=True, truncation=False).to(device)
    finally:
        tok.padding_side = prev_side
    attn = enc['attention_mask']
    prompt_lens = attn.sum(dim=1).tolist()
    padded_len = int(enc['input_ids'].shape[1])
    for pl in prompt_lens:
        require(pl <= 16384, f'Unexpectedly long prompt: {pl}')
    t0 = clock()
    gen_out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tok.eos_token_id,
        return_dict_in_generate=True,
        output_scores=True,
    )
    batch_ms = (clock() - t0) * 1000.0
    seqs = gen_out.sequences
    scores = gen_out.scores
    eos = tok.eos_token_id
    outs = []
    for i in range(b):
        gen_ids = seqs[i][padded_len:]
        gl = gen_ids.tolist()
        if eos in gl:
            gl = gl[: gl.index(eos) + 1]
        raw = tok.decode(torch.tensor(gl, dtype=torch.long), skip_special_tokens=True).strip()
        parsed = parse_response(raw, valid_sids_list[i])
        eff_scores = tuple(scores[step][i : i + 1] for step in range(len(gl)))
        uncert = compute_uncertainty(tok, gl, eff_scores, raw)
        out_tokens = len(gl)
        outs.append(dict(
            raw=raw,
            pred_answer=parsed['answer'],
            pred_support=parsed['support'],
            raw_support=parsed['raw_support'],
            parse_ok=parsed['parse_ok'],
            prompt_tokens=int(prompt_lens[i]),
            qa_out_tokens=out_tokens,
            qa_capped=out_tokens >= MAX_NEW_TOKENS,
            qa_ms=round(batch_ms / b, 3),
            batch_size=b,
            batch_ms=round(batch_ms, 3),
            **uncert,
        ))
    return outs


@torch.inference_mode()
def run_one_qa_v3(tok, model, prompt_text, valid_sids):
    enc = tok(prompt_text, return_tensors='pt', truncation=False).to(device)
    prompt_tokens = int(enc['input_ids'].shape[1])
    require(prompt_tokens <= 16384, f'Unexpectedly long prompt: {prompt_tokens}')
    t0 = clock()
    gen_out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tok.eos_token_id,
        return_dict_in_generate=True,
        output_scores=True,
    )
    qa_ms = (clock() - t0) * 1000.0
    gen_ids = gen_out.sequences[0][prompt_tokens:]
    gen_ids_list = gen_ids.tolist()
    out_tokens = len(gen_ids_list)
    raw = tok.decode(gen_ids, skip_special_tokens=True).strip()
    parsed = parse_response(raw, valid_sids)
    uncert = compute_uncertainty(tok, gen_ids_list, gen_out.scores, raw)
    return dict(
        raw=raw,
        pred_answer=parsed['answer'],
        pred_support=parsed['support'],
        raw_support=parsed['raw_support'],
        parse_ok=parsed['parse_ok'],
        prompt_tokens=prompt_tokens,
        qa_out_tokens=out_tokens,
        qa_capped=out_tokens >= MAX_NEW_TOKENS,
        qa_ms=round(qa_ms, 3),
        **uncert,
    )


def _record_from_qa(qid, qa, sel, cost):
    return dict(
        **qa,
        **cost,
        router_ms=round(sel['router_ms'], 3),
        total_ms=round(cost['mt_ms'] + sel['router_ms'] + qa['qa_ms']
                       + cost.get('probe_ms', 0) + cost.get('extra_router_ms', 0), 3),
        selected_pids=sel['pids'],
        channel=sel['channel'],
        n_units=len(sel['units']),
        question_translated=bool(sel['q_en']),
    )


def run_policy_v3(policy, category, desc, rows, roles, labels, mt, mt_q, qmt, tok, model, cache,
                  cache_name=None, params=None, batch_size=4):
    records = {}
    hits = 0
    misses = 0
    gen_ms = 0.0
    t_pol = clock()
    pending = []

    for row in rows:
        qid = row['id']
        if category in DEPLOYABLE_CATEGORIES_V3:
            sel = select_units_v3(policy, row, roles.get(qid), mt, mt_q, params=params)
        elif category in ORACLE_CATEGORIES_V3:
            sel = select_units_v3(policy, row, roles.get(qid), mt, mt_q, label=labels[qid], params=params)
        else:
            raise ValueError(f'Unknown category: {category}')

        bank = bank_for(row, mt, mt_q, sel['channel'])
        ctx = build_context(row, bank, sel['units'])
        cost = summarize_mt_cost_v3(sel, row, mt, mt_q, qmt)
        # Keep the originally reported final-input budget alongside the cold-start cost.
        route_policy = policy.removeprefix('instrL_')
        if route_policy.startswith(('pred_ra_', 'pred_ent_script_2hop', 'pred_2hop_dyn')):
            route_tokens, route_ms = marginal_probe(route_policy, roles[qid], mt[qid], sel['units'], sel['channel'])
            cost['probe_src_tokens'] = route_tokens
            cost['cold_src_tokens'] = cost['mt_src_tokens'] + route_tokens
            cost['probe_ms'] = round(route_ms, 3)
            cost['extra_router_ms'] = round(extra_router_ms(route_policy, roles[qid]), 3)
        q_en_text = None
        if sel['q_en'] and qid in qmt:
            q_en_text = qmt[qid]['text']
        prompt_text = build_prompt_text(tok, row, ctx, q_en_text, instr_l=bool(sel.get('instr_l')))
        ckey = digest(prompt_text)
        if ckey in cache:
            qa = dict(cache[ckey])
            hits += 1
            records[qid] = _record_from_qa(qid, qa, sel, cost)
        else:
            pending.append(dict(
                qid=qid, ckey=ckey, prompt_text=prompt_text,
                valid_sids=valid_sentence_ids(row), sel=sel, cost=cost, plen=len(prompt_text),
                tlen=len(tok(prompt_text, add_special_tokens=False)['input_ids']),
            ))

    # Token-length-sorted adaptive batching: homogeneous prompt lengths minimise padding waste and
    # keep peak VRAM bounded. Benchmarked on val24: batch 4 is fastest for <=3.5k-token prompts
    # (~1.2 s/item), while 10k-token prompts thrash VRAM at batch 4 (103 s vs 17 s for 4 items at batch 2).
    pending.sort(key=lambda p: p['tlen'])
    t_build = clock() - t_pol
    i = 0
    n_pend = len(pending)
    last_save = 0
    last_print = clock()
    while i < n_pend:
        eff_bs = batch_size
        if pending[i]['tlen'] > 2500 and eff_bs > 2:
            eff_bs = 2
        if pending[i]['tlen'] > 3900 and eff_bs > 1:
            eff_bs = 1
        j = i + 1
        while (j < n_pend and (j - i) < eff_bs
               and pending[j]['tlen'] <= 1.30 * pending[i]['tlen']):
            j += 1
        chunk = pending[i:j]
        outs = run_batch_qa_v3(tok, model, [p['prompt_text'] for p in chunk], [p['valid_sids'] for p in chunk])
        gen_ms += outs[0].get('batch_ms', 0.0) if outs else 0.0
        if os.environ.get('V3_DEBUG_BATCH'):
            print(f'    chunk n={len(chunk)} plen={[c["plen"] for c in chunk]} batch_ms={outs[0].get("batch_ms") if outs else 0} ptok_max={max(o["prompt_tokens"] for o in outs) if outs else 0} out_tok={[o["qa_out_tokens"] for o in outs]}', flush=True)
        for p, qa in zip(chunk, outs):
            cache[p['ckey']] = dict(qa)
            misses += 1
            records[p['qid']] = _record_from_qa(p['qid'], qa, p['sel'], p['cost'])
        i = j
        done = hits + misses
        if (misses - last_save) >= 48 or i >= n_pend or (clock() - last_print) > 180:
            last_save = misses
            last_print = clock()
            if cache_name is not None:
                save(cache_name, cache)
            if device == 'cuda':
                torch.cuda.empty_cache()
            gc.collect()
            wall = clock() - t_pol
            print(
                f'  [{policy}] {done}/{len(rows)} ({wall:.1f}s | hit={hits} miss={misses} | '
                f'build={t_build:.1f}s gen={gen_ms / 1000.0:.1f}s | batch={len(chunk)} tlen={chunk[-1]["tlen"]})',
                flush=True,
            )

    out_obj = dict(
        policy=policy,
        category=category,
        description=desc,
        n=len(records),
        wall_seconds=round(clock() - t_pol, 3),
        cache_hits=hits,
        cache_misses=misses,
        parse_ok_count=sum(r['parse_ok'] for r in records.values()),
        qa_capped_count=sum(r['qa_capped'] for r in records.values()),
        max_prompt_tokens=max(r['prompt_tokens'] for r in records.values()),
        sample_sha=sha(RUN / 'sample.json'),
        mt_sha=sha(RUN / 'mt.json'),
        mt_q_sha=sha(RUN / 'mt_q.json'),
        qmt_sha=sha(RUN / 'qmt.json'),
        roles_v2_sha=sha(RUN / 'roles_v2.json') if (RUN / 'roles_v2.json').exists() else 'missing',
        records=records,
    )
    if category in ORACLE_CATEGORIES_V3:
        out_obj['labels_sha'] = sha(RUN / 'labels.json')
    return out_obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen15b', help='Reader model tag')
    parser.add_argument('--policies', nargs='*', default=None, help='Subset of V3 policy names')
    parser.add_argument('--limit', type=int, default=None, help='Smoke-test on first N items (does not save)')
    parser.add_argument('--force', action='store_true', help='Overwrite existing policy prediction files')
    parser.add_argument('--items-file', default=None, help='Optional JSON list of qids to restrict to (debug)')
    args = parser.parse_args()

    rows = load('sample.json')
    mt = load('mt.json')
    mt_q = load('mt_q.json') if (RUN / 'mt_q.json').exists() else {}
    qmt = load('qmt.json') if (RUN / 'qmt.json').exists() else {}
    roles = load('roles_v2.json') if (RUN / 'roles_v2.json').exists() else {}
    if args.items_file:
        requested = set(json.loads(Path(args.items_file).read_bytes()))
        rows = [row for row in rows if row['id'] in requested]
        require(rows and len(rows) == len(requested), 'Empty or unknown question IDs')
        if args.limit is None:
            args.limit = len(rows)
    if args.limit is not None:
        require(args.limit > 0, 'Limit must be positive')
        rows = rows[: args.limit]

    specs = POLICY_SPECS_V3
    if args.policies:
        wanted = set(args.policies)
        specs = [s for s in POLICY_SPECS_V3 if s[0] in wanted]
        require(len(specs) == len(wanted), f'Unknown policy in {args.policies}')

    pred_dir_name = f'preds_v3_{args.model}'
    cache_name = f'qa_cache_v3_{args.model}.json'
    if args.limit is None:
        (RUN / pred_dir_name).mkdir(parents=True, exist_ok=True)
        pending = [s for s in specs if args.force or not (RUN / f'{pred_dir_name}/{s[0]}.json').exists()]
        if not pending and (RUN / f'qa_log_v3_{args.model}.json').exists():
            print(f'All {len(specs)} requested policies already exist for [{args.model}]; skipping model load.', flush=True)
            return

    params = None
    if (ROOT / 'configs/allocation/ra_alloc_params.json').is_file():
        params = json.loads((ROOT / 'configs/allocation/ra_alloc_params.json').read_bytes())

    # Single-case runs may read val24 directly. Preserve its frozen model metadata.
    tok, model, model_repo = open_reader_v3(args.model, save_metadata=args.limit is None)
    _ = run_one_qa_v3(tok, model, build_prompt_text(tok, {'question': 'Warmup?', 'question_language': 'en'},
                                                    '[p00] Test\n[p00.0] Warmup.', None), {'p00.0'})

    cache = load(cache_name) if (RUN / cache_name).exists() and args.limit is None else {}
    labels = None
    t_all = clock()
    current_first_pass = None

    for policy, category, desc in specs:
        rel_path = f'{pred_dir_name}/{policy}.json'
        if args.limit is None and not args.force and (RUN / rel_path).exists():
            print(f'Skipping {policy} (already exists)', flush=True)
            continue
        if category in ORACLE_CATEGORIES_V3 and labels is None:
            labels = load('labels.json')

        print(f'Running [{args.model}] policy={policy} ({category}) on {len(rows)} items...', flush=True)
        pol_params = params
        if policy.startswith('self_'):
            import ast as _ast
            p1_path = RUN / f'preds_v3_{args.model}' / 'none.json'
            if current_first_pass is None and not p1_path.is_file():
                raise FileNotFoundError(f'Run none before {policy}: {p1_path}')
            p1_recs = current_first_pass or json.loads(p1_path.read_bytes())['records']
            require(all(row['id'] in p1_recs for row in rows), 'Missing first-pass answers')
            p1_map = {}
            for qid_, r_ in p1_recs.items():
                s_ = r_.get('pred_support') or []
                if isinstance(s_, str):
                    try:
                        s_ = _ast.literal_eval(s_)
                    except Exception:
                        s_ = []
                p1_map[qid_] = list(s_)
            pol_params = dict(params or {})
            pol_params['_p1'] = p1_map
        out_obj = run_policy_v3(
            policy, category, desc, rows, roles, labels, mt, mt_q, qmt, tok, model, cache,
            cache_name=cache_name if args.limit is None else None, params=pol_params,
            batch_size=BATCH_BY_MODEL.get(args.model, 4),
        )
        if policy == 'none':
            current_first_pass = out_obj['records']
        if policy.startswith('self_'):
            out_obj['records'] = {q: include_first_pass(p1_recs[q], rec)
                                  for q, rec in out_obj['records'].items()}
        if args.limit is not None:
            for qid, rec in out_obj['records'].items():
                print(
                    f"    SMOKE {policy} {qid}: ok={rec['parse_ok']} ans={rec['pred_answer']!r} "
                    f"pids={rec['selected_pids']} chan={rec['channel']} qtok={rec['mt_src_tokens']} "
                    f"ptok={rec['prompt_tokens']} qa_ms={rec['qa_ms']} support={rec['pred_support']}"
                )
        else:
            save(rel_path, out_obj)
            save(cache_name, cache)
            print(
                f"  Saved {rel_path}: wall={out_obj['wall_seconds']}s "
                f"(hits={out_obj['cache_hits']}, misses={out_obj['cache_misses']}), "
                f"parse_ok={out_obj['parse_ok_count']}/{out_obj['n']}",
                flush=True,
            )
        if device == 'cuda':
            torch.cuda.empty_cache()

    if args.limit is None:
        all_shas = {}
        for policy, _, _ in POLICY_SPECS_V3:
            p = RUN / pred_dir_name / f'{policy}.json'
            if p.exists():
                all_shas[policy] = sha(p)
        save(
            f'qa_log_v3_{args.model}.json',
            dict(
                model_tag=args.model,
                model=model_repo,
                decoding='greedy',
                max_new_tokens=MAX_NEW_TOKENS,
                system_prompt_en=SYSTEM_PROMPT,
                system_prompt_ml=SYSTEM_PROMPT_ML,
                user_template_en=USER_TEMPLATE,
                user_template_ml=USER_TEMPLATE_ML,
                user_template_ml_q=USER_TEMPLATE_ML_Q,
                wall_seconds=round(clock() - t_all, 3),
                completed_policies=len(all_shas),
                cache_entries=len(cache),
                policy_shas=all_shas,
                sample_sha=sha(RUN / 'sample.json'),
                mt_sha=sha(RUN / 'mt.json'),
                mt_q_sha=sha(RUN / 'mt_q.json'),
                qmt_sha=sha(RUN / 'qmt.json'),
                roles_v2_sha=sha(RUN / 'roles_v2.json') if (RUN / 'roles_v2.json').exists() else 'missing',
            ),
        )
        print(
            f'Done [{args.model}]: {len(all_shas)}/{len(POLICY_SPECS_V3)} policies complete in {clock() - t_all:.1f}s '
            f'(unique cached contexts={len(cache)})',
            flush=True,
        )


if __name__ == '__main__':
    main()
