"""Mechanistic attention probe (Qwen2.5-1.5B-Instruct): where does the reader attend under different
translation-budget policies?

For each item x policy, generates the answer with output_attentions=True and aggregates the attention
mass of generated answer tokens over prompt token groups:
  - gold answer_doc / gold bridge_doc / distractors
  - within answer_doc: gold supporting sentence(s) vs other content
  - question tokens / system tokens
Reports last-layer and mean-over-layers head-averaged attention shares.
"""
import argparse
import json
from collections import defaultdict
from src.common.common import ROOT, RUN, load, require, save, sha
from src.common.models import clock, device, open_model, torch
from src.inference.answer import MAX_NEW_TOKENS, valid_sentence_ids
from src.inference.answer_v3 import build_prompt_text, run_one_qa_v3
from src.allocation.policies import build_context
from src.allocation.policies_v3 import (
    DEPLOYABLE_CATEGORIES_V3, ORACLE_CATEGORIES_V3, POLICY_SPECS_V3,
    bank_for, select_units_v3, summarize_mt_cost_v3,
)


@torch.inference_mode()
def probe_one(tok, model, prompt_text, valid_sids, line_groups):
    """line_groups: list of (char_start, char_end, group_name) relative to prompt_text."""
    enc = tok(prompt_text, return_tensors='pt', truncation=False, return_offsets_mapping=True)
    offsets = enc.pop('offset_mapping')[0].tolist()
    dev = next(model.parameters()).device
    enc = {k: v.to(dev) for k, v in enc.items()}
    input_ids = enc['input_ids']
    prompt_tokens = int(input_ids.shape[1])
    require(prompt_tokens <= 16384, f'Prompt too long: {prompt_tokens}')

    # Map prompt token indices to groups
    tok_group = {}
    for ti, (cs, ce) in enumerate(offsets):
        if ce <= cs:
            continue
        mid = (cs + ce) / 2.0
        for (gs, ge, gname) in line_groups:
            if gs <= mid < ge:
                tok_group[ti] = gname
                break
    group_tokens = defaultdict(list)
    for ti, g in tok_group.items():
        group_tokens[g].append(ti)

    gen_out = model.generate(
        **enc,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        temperature=None, top_p=None, top_k=None,
        pad_token_id=tok.eos_token_id,
        return_dict_in_generate=True,
        output_attentions=True,
    )
    gen_ids = gen_out.sequences[0][prompt_tokens:].cpu()
    raw = tok.decode(gen_ids, skip_special_tokens=True).strip()
    parsed = __import__('answer').parse_response(raw, valid_sids)
    attn_steps = gen_out.attentions or []
    n_steps = len(attn_steps)
    n_layers = len(attn_steps[0]) if n_steps else 0
    import os as _os
    if _os.environ.get('ATTN_DEBUG') and n_steps:
        _v = [l for l in attn_steps[0] if l is not None]
        print('DEBUG n_steps', n_steps, 'n_layers', n_layers, 'valid', len(_v),
              'shape', tuple(_v[-1].shape) if _v else None,
              'finite', (float(torch.isfinite(_v[-1]).float().mean()) if _v else None),
              'sum', (float(_v[-1].float().sum()) if _v else None), flush=True)

    group_names = sorted({g for g in tok_group.values()})
    # Accumulate attention mass (head-averaged) for last layer and layer-mean, over answer steps
    sums_last = defaultdict(float)
    sums_mean = defaultdict(float)
    total_last = 0.0
    total_mean = 0.0
    kv_total = 0.0
    n_used = 0
    for step in range(n_steps):
        layers = attn_steps[step]
        valid = [l for l in layers if l is not None]
        if not valid:
            continue
        last = valid[-1][0].float()  # (heads, q_len, kv_len)
        a_last = last.mean(dim=0)[-1]  # last query position -> (kv_len,)
        a_mean = torch.stack([l[0].float().mean(dim=0)[-1] for l in valid]).mean(dim=0)
        if not torch.isfinite(a_last).all():
            a_last = torch.nan_to_num(a_last, nan=0.0, posinf=0.0, neginf=0.0)
        if not torch.isfinite(a_mean).all():
            a_mean = torch.nan_to_num(a_mean, nan=0.0, posinf=0.0, neginf=0.0)
        L = min(a_last.shape[0], prompt_tokens)
        a_last = a_last[:L]
        a_mean = a_mean[:L]
        total_last += float(a_last.sum().item())
        total_mean += float(a_mean.sum().item())
        kv_total += float(a_last.sum().item())
        for g, idxs in group_tokens.items():
            idxs_t = torch.tensor([i for i in idxs if i < L], dtype=torch.long, device=a_last.device)
            if idxs_t.numel() == 0:
                continue
            sums_last[g] += float(a_last[idxs_t].sum().item())
            sums_mean[g] += float(a_mean[idxs_t].sum().item())
        n_used += 1
        del layers
    out = dict(n_steps=n_steps, n_layers=n_layers, prompt_tokens=prompt_tokens, parse_ok=parsed['parse_ok'],
               pred_answer=parsed['answer'], raw=raw)
    denom_last = max(total_last, 1e-9)
    denom_mean = max(total_mean, 1e-9)
    out['share_last'] = {g: round(sums_last[g] / denom_last, 5) for g in group_names}
    out['share_mean'] = {g: round(sums_mean[g] / denom_mean, 5) for g in group_names}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='qwen15b')
    parser.add_argument('--policies', nargs='*', default=['none', 'oracle_bridge_en', 'oracle_answer_en', 'oracle_both_en', 'all_en'])
    parser.add_argument('--limit', type=int, default=200)
    parser.add_argument('--stride', type=int, default=None, help='Take every k-th item instead of first N')
    parser.add_argument('--out', default='attention_probe.json')
    parser.add_argument('--keep-last-layers', type=int, default=4,
                        help='Keep attention maps only for the last K layers (others return None) to fit 8GB GPU')
    parser.add_argument('--max-prompt-tokens', type=int, default=3600)
    args = parser.parse_args()

    require(args.model in ('qwen15b', 'qwen3b_4bit'), 'Attention probe is implemented for Qwen2 readers only')
    rows = load('sample.json')
    if args.stride:
        rows = rows[:: args.stride][: args.limit]
    else:
        rows = rows[: args.limit]
    mt = load('mt.json')
    mt_q = load('mt_q.json') if (RUN / 'mt_q.json').exists() else {}
    qmt = load('qmt.json') if (RUN / 'qmt.json').exists() else {}
    roles = load('roles_v2.json')
    labels = load('labels.json')
    spec_map = {s[0]: s for s in POLICY_SPECS_V3}

    # Fix: this transformers build's Qwen2SdpaAttention fallback for output_attentions=True drops
    # position_embeddings, which yields NaN attention weights.  Bind the eager Qwen2Attention.forward
    # (same weights, receives position_embeddings) to every layer's self_attn.
    import types as _types
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention as _Qwen2Attention
    # Numerical fix: fp16 manual attention overflows to NaN on this setup; bfloat16 has fp32 range.
    if args.model == 'qwen15b':
        tok, model = open_model('qwen')
        model = model.to(torch.bfloat16)
    else:
        # 4-bit NF4 reader (Qwen2.5-3B): load with bfloat16 compute so the eager attention path has
        # fp32 range (same numerical fix as the fp16 -> bf16 cast above).
        from src.inference.answer_v3 import open_reader_v3
        tok, model, _ = open_reader_v3(args.model, compute_dtype=torch.bfloat16)
    for layer in model.model.layers:
        layer.self_attn.forward = _types.MethodType(_Qwen2Attention.forward, layer.self_attn)
    # Memory patch: eager attention returns weights for every layer; for long prompts that OOMs an 8GB
    # GPU.  Wrap self_attn.forward of all but the last K layers to discard their attention weights
    # (return None), so only the last K layers are retained and averaged.
    k_keep = max(1, int(args.keep_last_layers))
    for layer in model.model.layers[:-k_keep]:
        _orig = layer.self_attn.forward

        def _wrap(orig):
            def fwd(*a, **k):
                out = orig(*a, **k)
                if isinstance(out, tuple) and len(out) >= 2:
                    out = (out[0], None) + tuple(out[2:])
                return out
            return fwd

        layer.self_attn.forward = _wrap(_orig)
    params = None
    if (ROOT / 'configs/allocation/ra_alloc_params.json').is_file():
        params = json.loads((ROOT / 'configs/allocation/ra_alloc_params.json').read_bytes())
    results = {}
    t_all = clock()
    for policy in args.policies:
        require(policy in spec_map, f'Unknown policy {policy}')
        _, category, desc = spec_map[policy]
        out_pol = {}
        for idx, row in enumerate(rows, 1):
            qid = row['id']
            lab = labels[qid]
            if category in DEPLOYABLE_CATEGORIES_V3:
                sel = select_units_v3(policy, row, roles[qid], mt, mt_q, params=params)
            else:
                sel = select_units_v3(policy, row, roles[qid], mt, mt_q, label=lab, params=params)
            bank = bank_for(row, mt, mt_q, sel['channel'])
            ctx = build_context(row, bank, sel['units'])
            q_en_text = qmt[qid]['text'] if (sel['q_en'] and qid in qmt) else None
            prompt_text = build_prompt_text(tok, row, ctx, q_en_text)
            if int(args.max_prompt_tokens) > 0 and len(tok(prompt_text)['input_ids']) > args.max_prompt_tokens:
                print(f'  [{policy}] skip {qid}: prompt > {args.max_prompt_tokens} tokens', flush=True)
                continue

            # Locate context substring and build per-line group spans
            cstart = prompt_text.find(ctx)
            require(cstart >= 0, f'Context not found in prompt for {qid}')
            a_pid, b_pid = lab['answer_doc'], lab['bridge_doc']
            sup = set(lab['support'])
            pmap = {p['paragraph_id']: p for p in row['candidates']}
            non_en = {p['paragraph_id'] for p in row['candidates'] if p['language_code'] != 'en'}
            line_groups = []
            cur = cstart
            for line in ctx.split('\n'):
                lstart, lend = cur, cur + len(line)
                cur = lend + 1
                if not line.startswith('['):
                    continue
                pid = line[1:4]
                unit = line[1:line.find(']')]
                if pid == a_pid:
                    if unit.endswith('.title') or unit not in sup:
                        g = 'answer_doc_other'
                    else:
                        g = 'answer_doc_gold_sent'
                elif pid == b_pid:
                    g = 'bridge_doc'
                else:
                    g = 'distractor_non_en' if pid in non_en else 'distractor_en'
                line_groups.append((lstart, lend, g))
            rec = probe_one(tok, model, prompt_text, valid_sentence_ids(row), line_groups)
            rec['selected_pids'] = sel['pids']
            rec['channel'] = sel['channel']
            rec['q_en'] = bool(sel['q_en'])
            out_pol[qid] = rec
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if idx % 20 == 0 or idx == len(rows):
                print(f'  [{policy}] {idx}/{len(rows)} ({clock() - t_all:.1f}s)', flush=True)
                save(args.out, results)
        results[policy] = out_pol
        save(args.out, results)
        print(f'Saved policy {policy} ({len(out_pol)} items)', flush=True)

    # Aggregate summary
    summary = {}
    for policy, d in results.items():
        groups = sorted({g for r in d.values() for g in r['share_last']})
        summary[policy] = dict(
            n=len(d),
            share_last={g: round(sum(r['share_last'].get(g, 0.0) for r in d.values()) / len(d), 5) for g in groups},
            share_mean={g: round(sum(r['share_mean'].get(g, 0.0) for r in d.values()) / len(d), 5) for g in groups},
        )
    save(args.out.replace('.json', '_summary.json'), summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
