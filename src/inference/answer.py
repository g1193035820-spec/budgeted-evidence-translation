"""Run frozen QA evaluation across all translation budget policies using Qwen2.5-1.5B-Instruct.

Strict separation:
- Deployable / control / ceiling / random-paragraph policies NEVER receive labels.json.
- Oracle diagnostic policies and token-matched controls receive labels.json ONLY for budget/unit selection,
  never in the QA prompt.
- Per-policy outputs are saved atomically to runs/<PILOT_RUN>/preds/<policy>.json for full auditability.
"""
import argparse
import json
import re
from src.common.common import RUN, load, require, save, sha
from src.common.models import clock, device, open_model, torch
from src.allocation.policies import (
    POLICY_SPECS,
    build_context,
    select_units_deployable,
    select_units_oracle,
    summarize_mt_cost,
)

DEPLOYABLE_CATEGORIES = {'control', 'ceiling', 'random_baseline', 'deployable'}
ORACLE_CATEGORIES = {'oracle_diagnostic', 'random_token_matched'}

MAX_NEW_TOKENS = 96
SID_RE = re.compile(r'\bp\d{2}\.\d+\b')

SYSTEM_PROMPT = (
    'You are a precise multi-hop question answering assistant. '
    'Candidate passages may be in English or other languages. '
    'Each sentence starts with an ID tag such as [p00.0]. '
    'Answer the question concisely in English using only the given passages. '
    'List ALL supporting sentence IDs required across every hop of the reasoning chain '
    '(both the bridge/linking sentence(s) and the final answer sentence(s), typically 2 to 4 IDs). '
    'Respond ONLY with a single valid JSON object using this exact schema: '
    '{"answer": "<short English answer>", "support": ["p00.0", "p01.2"]}'
)

USER_TEMPLATE = (
    'Passages:\n{context}\n\n'
    'Question: {question}\n\n'
    'Return ONLY a valid JSON object with keys "answer" (short English answer span, no explanation) '
    'and "support" (list of ALL multi-hop supporting sentence IDs, e.g. ["p00.0", "p03.1"]).'
)


def valid_sentence_ids(row):
    valid = set()
    for p in row['candidates']:
        pid = p['paragraph_id']
        for i, s in enumerate(p['sentences']):
            if s.strip():
                valid.add(f'{pid}.{i}')
    return valid


def parse_response(raw_text, valid_sids):
    text = raw_text.strip()
    cleaned = text
    if cleaned.startswith('```'):
        cleaned = re.sub(r'^```(?:json)?\s*', '', cleaned)
        cleaned = re.sub(r'\s*```$', '', cleaned).strip()

    obj = None
    for candidate in (cleaned,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                obj = parsed
        except Exception:
            pass
    if obj is None:
        m = re.search(r'\{.*\}', cleaned, flags=re.DOTALL)
        if m:
            try:
                parsed = json.loads(m.group(0))
                if isinstance(parsed, dict):
                    obj = parsed
            except Exception:
                pass

    if obj is not None and 'answer' in obj and 'support' in obj:
        ans = obj.get('answer')
        ans_str = '' if ans is None else str(ans).strip()
        sup_field = obj.get('support')
        raw_sids = []
        if isinstance(sup_field, list):
            for item in sup_field:
                raw_sids.extend(SID_RE.findall(str(item)))
        elif isinstance(sup_field, str):
            raw_sids.extend(SID_RE.findall(sup_field))
        dedup_raw = list(dict.fromkeys(raw_sids))
        dedup_valid = [s for s in dedup_raw if s in valid_sids]
        return dict(
            answer=ans_str,
            support=dedup_valid,
            raw_support=dedup_raw,
            parse_ok=True,
        )

    # Fallback heuristic parser when strict JSON fails
    ans_str = ''
    m_ans = re.search(r'"answer"\s*:\s*"([^"]*)"', cleaned)
    if m_ans:
        ans_str = m_ans.group(1).strip()
    else:
        m_line = re.search(r'(?:^|\n)\s*answer\s*:\s*(.+)', cleaned, flags=re.IGNORECASE)
        if m_line:
            ans_str = m_line.group(1).strip().strip('"')
        else:
            lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
            ans_str = lines[0] if lines else ''
    raw_sids = list(dict.fromkeys(SID_RE.findall(cleaned)))
    dedup_valid = [s for s in raw_sids if s in valid_sids]
    return dict(
        answer=ans_str,
        support=dedup_valid,
        raw_support=raw_sids,
        parse_ok=False,
    )


@torch.inference_mode()
def run_one_qa(tok, model, question, context, valid_sids):
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': USER_TEMPLATE.format(context=context, question=question)},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors='pt', truncation=False).to(device)
    prompt_tokens = int(enc['input_ids'].shape[1])
    require(prompt_tokens <= 16384, f'Unexpectedly long prompt: {prompt_tokens}')

    t0 = clock()
    out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=None,
        top_p=None,
        top_k=None,
        pad_token_id=tok.eos_token_id,
    )
    qa_ms = (clock() - t0) * 1000.0
    gen_ids = out[0][prompt_tokens:]
    out_tokens = int(gen_ids.shape[0])
    raw = tok.decode(gen_ids, skip_special_tokens=True).strip()
    parsed = parse_response(raw, valid_sids)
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
    )


def run_deployable_policy(policy, category, desc, rows, roles, mt, tok, model):
    """Runs without ANY access to labels.json."""
    records = {}
    t_pol = clock()
    for idx, row in enumerate(rows, 1):
        qid = row['id']
        units, pids, e5_ms = select_units_deployable(policy, row, roles[qid], mt[qid])
        ctx = build_context(row, mt[qid], units)
        cost = summarize_mt_cost(units, mt[qid])
        qa = run_one_qa(tok, model, row['question'], ctx, valid_sentence_ids(row))
        records[qid] = dict(
            **qa,
            **cost,
            e5_ms=round(e5_ms, 3),
            total_ms=round(cost['mt_ms'] + e5_ms + qa['qa_ms'], 3),
            selected_pids=pids,
            n_units=len(units),
        )
        if idx % 16 == 0 or idx == len(rows):
            print(f'  [{policy}] {idx}/{len(rows)} ({clock() - t_pol:.1f}s)', flush=True)
    return dict(
        policy=policy,
        category=category,
        description=desc,
        n=len(records),
        wall_seconds=round(clock() - t_pol, 3),
        parse_ok_count=sum(r['parse_ok'] for r in records.values()),
        qa_capped_count=sum(r['qa_capped'] for r in records.values()),
        max_prompt_tokens=max(r['prompt_tokens'] for r in records.values()),
        sample_sha=sha(RUN / 'sample.json'),
        mt_sha=sha(RUN / 'mt.json'),
        roles_sha=sha(RUN / 'roles.json'),
        records=records,
    )


def run_oracle_policy(policy, category, desc, rows, labels, mt, tok, model):
    """Diagnostic upper-bound / token-matched control runner (labels used ONLY for unit selection)."""
    records = {}
    t_pol = clock()
    for idx, row in enumerate(rows, 1):
        qid = row['id']
        units, pids, e5_ms = select_units_oracle(policy, row, labels[qid], mt[qid])
        ctx = build_context(row, mt[qid], units)
        cost = summarize_mt_cost(units, mt[qid])
        qa = run_one_qa(tok, model, row['question'], ctx, valid_sentence_ids(row))
        records[qid] = dict(
            **qa,
            **cost,
            e5_ms=round(e5_ms, 3),
            total_ms=round(cost['mt_ms'] + e5_ms + qa['qa_ms'], 3),
            selected_pids=pids,
            n_units=len(units),
        )
        if idx % 16 == 0 or idx == len(rows):
            print(f'  [{policy}] {idx}/{len(rows)} ({clock() - t_pol:.1f}s)', flush=True)
    return dict(
        policy=policy,
        category=category,
        description=desc,
        n=len(records),
        wall_seconds=round(clock() - t_pol, 3),
        parse_ok_count=sum(r['parse_ok'] for r in records.values()),
        qa_capped_count=sum(r['qa_capped'] for r in records.values()),
        max_prompt_tokens=max(r['prompt_tokens'] for r in records.values()),
        sample_sha=sha(RUN / 'sample.json'),
        mt_sha=sha(RUN / 'mt.json'),
        labels_sha=sha(RUN / 'labels.json'),
        records=records,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policies', nargs='*', default=None, help='Subset of policy names to run')
    parser.add_argument('--limit', type=int, default=None, help='Smoke-test on first N items only (does not write preds/)')
    parser.add_argument('--force', action='store_true', help='Overwrite existing policy prediction files')
    args = parser.parse_args()

    rows = load('sample.json')
    mt = load('mt.json')
    roles = load('roles.json')

    if args.limit is not None:
        rows = rows[: args.limit]

    specs = POLICY_SPECS
    if args.policies:
        wanted = set(args.policies)
        specs = [s for s in POLICY_SPECS if s[0] in wanted]
        require(len(specs) == len(wanted), f'Unknown policy in {args.policies}')

    tok, model = open_model('qwen')
    # Warmup one tiny forward pass so CUDA kernels are initialized before per-item timing
    _ = run_one_qa(tok, model, 'Warmup?', '[p00] Test\n[p00.0] Warmup.', {'p00.0'})

    preds_dir = RUN / 'preds'
    if args.limit is None:
        preds_dir.mkdir(parents=True, exist_ok=True)

    # Load labels lazily ONLY if an oracle/token-matched policy is actually requested
    labels = None
    manifest = {}
    t_all = clock()

    for policy, category, desc in specs:
        rel_path = f'preds/{policy}.json'
        if args.limit is None and not args.force and (RUN / rel_path).exists():
            print(f'Skipping {policy} (already exists; pass --force to rerun)', flush=True)
            manifest[policy] = sha(RUN / rel_path)
            continue

        print(f'Running policy={policy} ({category}) on {len(rows)} items...', flush=True)
        if category in DEPLOYABLE_CATEGORIES:
            out_obj = run_deployable_policy(policy, category, desc, rows, roles, mt, tok, model)
        elif category in ORACLE_CATEGORIES:
            if labels is None:
                labels = load('labels.json')
            out_obj = run_oracle_policy(policy, category, desc, rows, labels, mt, tok, model)
        else:
            raise ValueError(f'Unknown category: {category}')

        if args.limit is not None:
            for qid, rec in out_obj['records'].items():
                print(
                    f"    SMOKE {policy} {qid}: ok={rec['parse_ok']} "
                    f"ans={rec['pred_answer']!r} sup={rec['pred_support']} "
                    f"ptok={rec['prompt_tokens']} qa_ms={rec['qa_ms']}"
                )
        else:
            save(rel_path, out_obj)
            manifest[policy] = sha(RUN / rel_path)
            print(
                f"  Saved {rel_path}: wall={out_obj['wall_seconds']}s, "
                f"parse_ok={out_obj['parse_ok_count']}/{out_obj['n']}, "
                f"capped={out_obj['qa_capped_count']}, max_ptok={out_obj['max_prompt_tokens']}",
                flush=True,
            )
        if device == 'cuda':
            torch.cuda.empty_cache()

    if args.limit is None:
        # Refresh full manifest across all completed policies
        all_shas = {}
        for policy, _, _ in POLICY_SPECS:
            p = RUN / 'preds' / f'{policy}.json'
            if p.exists():
                all_shas[policy] = sha(p)
        save(
            'qa_log.json',
            dict(
                model='Qwen/Qwen2.5-1.5B-Instruct',
                decoding='greedy',
                max_new_tokens=MAX_NEW_TOKENS,
                system_prompt=SYSTEM_PROMPT,
                user_template=USER_TEMPLATE,
                wall_seconds=round(clock() - t_all, 3),
                completed_policies=len(all_shas),
                policy_shas=all_shas,
                sample_sha=sha(RUN / 'sample.json'),
                mt_sha=sha(RUN / 'mt.json'),
                roles_sha=sha(RUN / 'roles.json'),
            ),
        )
        print(f'Done: {len(all_shas)}/{len(POLICY_SPECS)} policies complete in {clock() - t_all:.1f}s', flush=True)


if __name__ == '__main__':
    main()
