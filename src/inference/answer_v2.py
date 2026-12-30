"""V2 Frozen QA runner with deterministic context-hash deduplication and token-level uncertainty logging.

Strict separation:
- Deployable / control / ceiling / random-paragraph policies NEVER receive labels.json.
- Oracle diagnostic policies and token-matched controls receive labels.json ONLY for unit selection.
- Records exact token-level NLL and predictive entropy over the generated answer span for LUAR baselines.
"""
import argparse
import gc
import json
import math
import re
import torch.nn.functional as F
from src.common.common import ROOT, MODEL_CACHE, RUN, digest, load, require, save, sha

from src.inference.answer import MAX_NEW_TOKENS, SYSTEM_PROMPT, USER_TEMPLATE, parse_response, valid_sentence_ids
from src.common.models import clock, device, open_model, torch
from src.allocation.policies import build_context, summarize_mt_cost
from src.allocation.policies_v2 import (
    DEPLOYABLE_CATEGORIES,
    ORACLE_CATEGORIES,
    POLICY_SPECS_V2,
    select_units_deployable_v2,
    select_units_oracle_v2,
)


def open_reader(model_tag, *, save_metadata=True):
    if model_tag == 'qwen15b':
        tok, model = open_model('qwen', save_metadata=save_metadata)
        return tok, model, 'Qwen/Qwen2.5-1.5B-Instruct'
    if model_tag == 'qwen7b_4bit':
        import transformers as hf
        base = MODEL_CACHE / 'qwen7b'
        require((base / 'config.json').is_file(), f'Missing local Qwen2.5-7B-Instruct in {base}')
        bnb_cfg = hf.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        tok = hf.AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=True)
        model = hf.AutoModelForCausalLM.from_pretrained(
            base,
            quantization_config=bnb_cfg,
            device_map={'': 0},
            local_files_only=True,
            use_safetensors=True,
        )
        model.eval()
        if not save_metadata:
            return tok, model, 'Qwen/Qwen2.5-7B-Instruct (4-bit NF4)'
        manifest_path = base / 'download_manifest.json'
        m_sha = sha(manifest_path) if manifest_path.is_file() else 'unrecorded'
        save(
            'qwen7b_4bit_model.json',
            dict(
                model='Qwen/Qwen2.5-7B-Instruct',
                revision='a09a35458c702b33eeacc393d103063234e8bc28',
                quantization='bitsandbytes_nf4_double_quant_fp16_compute',
                download_manifest_sha=m_sha,
                torch=torch.__version__,
                transformers=hf.__version__,
                device=torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
                sample_sha=sha(RUN / 'sample.json'),
            ),
        )
        return tok, model, 'Qwen/Qwen2.5-7B-Instruct (4-bit NF4)'
    raise ValueError(f'Unknown model_tag: {model_tag}')


def compute_uncertainty(tok, gen_ids_list, scores_tuple, raw_text):
    """Extract exact NLL and entropy over full generation and specifically over the JSON answer span."""
    if not gen_ids_list or not scores_tuple:
        return dict(
            gen_mean_nll=0.0,
            ans_mean_nll=0.0,
            ans_max_nll=0.0,
            ans_mean_entropy=0.0,
            ans_min_prob=1.0,
            non_ascii_ans=False,
        )

    nlls = []
    entropies = []
    # Stop before EOS token if present at end
    eos_id = tok.eos_token_id
    eff_len = len(gen_ids_list)
    if eff_len > 0 and gen_ids_list[-1] == eos_id:
        eff_len -= 1
    eff_len = min(eff_len, len(scores_tuple))
    if eff_len == 0:
        eff_len = min(len(gen_ids_list), len(scores_tuple))

    for step in range(eff_len):
        logits = scores_tuple[step][0].float()
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        tid = gen_ids_list[step]
        tok_nll = float(-log_probs[tid].item())
        tok_ent = float(-(probs * log_probs).sum().item())
        if math.isnan(tok_nll) or math.isinf(tok_nll):
            tok_nll = 0.0
        if math.isnan(tok_ent) or math.isinf(tok_ent):
            tok_ent = 0.0
        nlls.append(tok_nll)
        entropies.append(tok_ent)

    # Map generated tokens to character offsets to isolate the "answer": "..." value span
    ans_indices = []
    m = re.search(r'"answer"\s*:\s*"([^"]*)"', raw_text)
    if m and m.start(1) < m.end(1):
        a_start, a_end = m.start(1), m.end(1)
        cur = 0
        for step in range(eff_len):
            piece = tok.decode([gen_ids_list[step]], skip_special_tokens=True)
            nxt = cur + len(piece)
            if nxt > a_start and cur < a_end:
                ans_indices.append(step)
            cur = nxt

    if not ans_indices:
        ans_indices = list(range(eff_len))

    ans_nlls = [nlls[i] for i in ans_indices]
    ans_ents = [entropies[i] for i in ans_indices]
    ans_max = max(ans_nlls) if ans_nlls else 0.0

    ans_val = m.group(1) if m else raw_text
    non_ascii = any(ord(ch) > 127 for ch in ans_val)

    return dict(
        gen_mean_nll=round(sum(nlls) / max(len(nlls), 1), 5),
        ans_mean_nll=round(sum(ans_nlls) / max(len(ans_nlls), 1), 5),
        ans_max_nll=round(ans_max, 5),
        ans_mean_entropy=round(sum(ans_ents) / max(len(ans_ents), 1), 5),
        ans_min_prob=round(math.exp(-min(ans_max, 50.0)), 6),
        non_ascii_ans=non_ascii,
    )


@torch.inference_mode()
def run_one_qa_local(tok, model, question, context, valid_sids):
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': USER_TEMPLATE.format(context=context, question=question)},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors='pt', truncation=False).to(device)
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


def run_policy(policy, category, desc, rows, roles, labels, mt, tok, model, cache, cache_name=None):
    records = {}
    hits = 0
    misses = 0
    t_pol = clock()

    for idx, row in enumerate(rows, 1):
        qid = row['id']
        if category in DEPLOYABLE_CATEGORIES:
            units, pids, router_ms = select_units_deployable_v2(policy, row, roles[qid], mt[qid])
        elif category in ORACLE_CATEGORIES:
            units, pids, router_ms = select_units_oracle_v2(policy, row, labels[qid], roles[qid], mt[qid])
        else:
            raise ValueError(f'Unknown category: {category}')

        ctx = build_context(row, mt[qid], units)
        cost = summarize_mt_cost(units, mt[qid])
        ckey = f"{qid}:{digest(ctx)}"
        if ckey in cache:
            qa = dict(cache[ckey])
            hits += 1
        else:
            qa = run_one_qa_local(tok, model, row['question'], ctx, valid_sentence_ids(row))
            cache[ckey] = dict(qa)
            misses += 1

        records[qid] = dict(
            **qa,
            **cost,
            router_ms=round(router_ms, 3),
            total_ms=round(cost['mt_ms'] + router_ms + qa['qa_ms'], 3),
            selected_pids=pids,
            n_units=len(units),
        )
        if idx % 24 == 0 or idx == len(rows):
            if cache_name is not None and misses > 0:
                save(cache_name, cache)
            if device == 'cuda':
                torch.cuda.empty_cache()
            gc.collect()
            print(
                f'  [{policy}] {idx}/{len(rows)} ({clock() - t_pol:.1f}s | cache hit={hits} miss={misses})',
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
        roles_v2_sha=sha(RUN / 'roles_v2.json'),
        records=records,
    )
    if category in ORACLE_CATEGORIES:
        out_obj['labels_sha'] = sha(RUN / 'labels.json')
    return out_obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen15b', choices=['qwen15b', 'qwen7b_4bit'], help='Local QA reader model tag')
    parser.add_argument('--policies', nargs='*', default=None, help='Subset of policy names to run')
    parser.add_argument('--limit', type=int, default=None, help='Smoke-test on first N items (does not save)')
    parser.add_argument('--force', action='store_true', help='Overwrite existing policy prediction files')
    args = parser.parse_args()

    rows = load('sample.json')
    mt = load('mt.json')
    roles = load('roles_v2.json')
    if args.limit is not None:
        rows = rows[: args.limit]

    specs = POLICY_SPECS_V2
    if args.policies:
        wanted = set(args.policies)
        specs = [s for s in POLICY_SPECS_V2 if s[0] in wanted]
        require(len(specs) == len(wanted), f'Unknown policy in {args.policies}')

    pred_dir_name = f'preds_{args.model}'
    cache_name = f'qa_cache_{args.model}.json'
    if args.limit is None:
        (RUN / pred_dir_name).mkdir(parents=True, exist_ok=True)
        pending = [s for s in specs if args.force or not (RUN / f'{pred_dir_name}/{s[0]}.json').exists()]
        if not pending and (RUN / f'qa_log_{args.model}.json').exists():
            print(f'All {len(specs)} requested policies already exist for [{args.model}]; skipping model load.', flush=True)
            return

    tok, model, model_repo = open_reader(args.model)
    _ = run_one_qa_local(tok, model, 'Warmup?', '[p00] Test\n[p00.0] Warmup.', {'p00.0'})

    cache = load(cache_name) if (RUN / cache_name).exists() and args.limit is None else {}

    labels = None
    t_all = clock()

    for policy, category, desc in specs:
        rel_path = f'{pred_dir_name}/{policy}.json'
        if args.limit is None and not args.force and (RUN / rel_path).exists():
            print(f'Skipping {policy} (already exists)', flush=True)
            continue

        if category in ORACLE_CATEGORIES and labels is None:
            labels = load('labels.json')

        print(f'Running [{args.model}] policy={policy} ({category}) on {len(rows)} items...', flush=True)
        out_obj = run_policy(
            policy,
            category,
            desc,
            rows,
            roles,
            labels if category in ORACLE_CATEGORIES else None,
            mt,
            tok,
            model,
            cache,
            cache_name=cache_name if args.limit is None else None,
        )

        if args.limit is not None:
            for qid, rec in out_obj['records'].items():
                print(
                    f"    SMOKE {policy} {qid}: ok={rec['parse_ok']} ans={rec['pred_answer']!r} "
                    f"nll={rec['ans_mean_nll']} ent={rec['ans_mean_entropy']} qa_ms={rec['qa_ms']}"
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
        for policy, _, _ in POLICY_SPECS_V2:
            p = RUN / pred_dir_name / f'{policy}.json'
            if p.exists():
                all_shas[policy] = sha(p)
        save(
            f'qa_log_{args.model}.json',
            dict(
                model_tag=args.model,
                model=model_repo,
                decoding='greedy',
                max_new_tokens=MAX_NEW_TOKENS,
                system_prompt=SYSTEM_PROMPT,
                user_template=USER_TEMPLATE,
                wall_seconds=round(clock() - t_all, 3),
                completed_policies=len(all_shas),
                cache_entries=len(cache),
                policy_shas=all_shas,
                sample_sha=sha(RUN / 'sample.json'),
                mt_sha=sha(RUN / 'mt.json'),
                roles_v2_sha=sha(RUN / 'roles_v2.json'),
            ),
        )
        print(
            f'Done [{args.model}]: {len(all_shas)}/{len(POLICY_SPECS_V2)} policies complete in {clock() - t_all:.1f}s '
            f'(unique cached contexts={len(cache)})',
            flush=True,
        )


if __name__ == '__main__':
    main()
