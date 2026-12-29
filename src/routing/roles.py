"""Non-oracle evidence role prediction using intfloat/multilingual-e5-small.

Strictly reads ONLY sample.json (and hop-1 MT output from mt.json for dynamic hop-2).
NEVER reads labels.json.
"""
import torch.nn.functional as F
from src.common.common import RUN, load, require, save, sha
from src.common.models import clock, device, open_model, torch


def para_text_orig(p):
    title = (p.get('title') or '').strip()
    body = ' '.join(s.strip() for s in p['sentences'] if s.strip())
    return f'{title}. {body}'.strip() if title else body


def para_text_mt(p, q_bank):
    pid = p['paragraph_id']
    if p['language_code'] == 'en':
        return para_text_orig(p)
    title_key = f'{pid}.title'
    title = q_bank[title_key]['text'] if title_key in q_bank else (p.get('title') or '').strip()
    sents = []
    for i, s in enumerate(p['sentences']):
        if not s.strip():
            continue
        key = f'{pid}.{i}'
        sents.append(q_bank[key]['text'] if key in q_bank else s.strip())
    body = ' '.join(sents)
    return f'{title}. {body}'.strip() if title else body


@torch.inference_mode()
def encode_texts(tok, model, texts, max_length=512):
    batch = tok(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors='pt',
    ).to(device)
    out = model(**batch)
    mask = batch['attention_mask'].unsqueeze(-1).type_as(out.last_hidden_state)
    pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    return F.normalize(pooled.float(), p=2, dim=-1)


@torch.inference_mode()
def main():
    rows = load('sample.json')
    mt = load('mt.json')
    tok, model = open_model('e5')

    # Warmup one tiny pass so per-question timing isn't skewed by CUDA init
    _ = encode_texts(tok, model, ['query: warmup', 'passage: warmup'])

    results = {}
    t_total = clock()
    for row in rows:
        qid = row['id']
        cands = row['candidates']
        pids = [p['paragraph_id'] for p in cands]
        non_en_idx = [i for i, p in enumerate(cands) if p['language_code'] != 'en']
        require(len(non_en_idx) >= 2, f'Expected >=2 non-en candidates for {qid}')

        # Step 1: Static question-to-paragraph similarity in multilingual space
        t0 = clock()
        q_emb = encode_texts(tok, model, [f"query: {row['question']}"])[0]
        p_texts_orig = [f"passage: {para_text_orig(p)}" for p in cands]
        p_embs_orig = encode_texts(tok, model, p_texts_orig)
        sim_q = (p_embs_orig @ q_emb).tolist()
        ms_static = (clock() - t0) * 1000.0

        ranked_non_en = sorted(non_en_idx, key=lambda i: (-sim_q[i], pids[i]))
        hop1_idx = ranked_non_en[0]
        hop1_pid = pids[hop1_idx]
        top2_pids = [pids[ranked_non_en[0]], pids[ranked_non_en[1]]]

        # Step 2a: Zero-MT hop-2 prediction (using original multilingual hop-1 as query)
        t1 = clock()
        h1_orig_text = para_text_orig(cands[hop1_idx])
        h1_orig_emb = encode_texts(
            tok,
            model,
            [
                f"query: {h1_orig_text}",
                f"query: {row['question']} {h1_orig_text}",
            ],
        )
        sim_h2_orig_only = (p_embs_orig @ h1_orig_emb[0]).tolist()
        sim_h2_orig_joint = (p_embs_orig @ h1_orig_emb[1]).tolist()
        ms_h2_orig = (clock() - t1) * 1000.0

        rem_non_en = [i for i in non_en_idx if i != hop1_idx]
        hop2_orig_only_pid = pids[max(rem_non_en, key=lambda i: (sim_h2_orig_only[i], -i))]
        hop2_orig_joint_pid = pids[max(rem_non_en, key=lambda i: (sim_h2_orig_joint[i], -i))]

        # Step 2b: Dynamic 2-hop prediction (after translating hop-1 to English via NLLB)
        t2 = clock()
        h1_mt_text = para_text_mt(cands[hop1_idx], mt[qid])
        h1_mt_emb = encode_texts(
            tok,
            model,
            [
                f"query: {h1_mt_text}",
                f"query: {row['question']} {h1_mt_text}",
            ],
        )
        sim_h2_dyn_only = (p_embs_orig @ h1_mt_emb[0]).tolist()
        sim_h2_dyn_joint = (p_embs_orig @ h1_mt_emb[1]).tolist()
        ms_h2_dyn = (clock() - t2) * 1000.0

        hop2_dyn_only_pid = pids[max(rem_non_en, key=lambda i: (sim_h2_dyn_only[i], -i))]
        hop2_dyn_joint_pid = pids[max(rem_non_en, key=lambda i: (sim_h2_dyn_joint[i], -i))]

        results[qid] = dict(
            sim_q={pid: round(v, 6) for pid, v in zip(pids, sim_q)},
            sim_h2_orig_only={pid: round(v, 6) for pid, v in zip(pids, sim_h2_orig_only)},
            sim_h2_orig_joint={pid: round(v, 6) for pid, v in zip(pids, sim_h2_orig_joint)},
            sim_h2_dyn_only={pid: round(v, 6) for pid, v in zip(pids, sim_h2_dyn_only)},
            sim_h2_dyn_joint={pid: round(v, 6) for pid, v in zip(pids, sim_h2_dyn_joint)},
            ranked_non_en=[pids[i] for i in ranked_non_en],
            pred_hop1=hop1_pid,
            pred_top2=top2_pids,
            pred_hop2_orig=hop2_orig_only_pid,
            pred_hop2_orig_joint=hop2_orig_joint_pid,
            pred_hop2_dyn=hop2_dyn_only_pid,
            pred_hop2_dyn_joint=hop2_dyn_joint_pid,
            e5_ms_static=round(ms_static, 3),
            e5_ms_h2_orig=round(ms_static + ms_h2_orig, 3),
            e5_ms_h2_dyn=round(ms_static + ms_h2_dyn, 3),
        )

    wall = clock() - t_total
    save('roles.json', results)
    save(
        'roles_log.json',
        dict(
            n=len(results),
            wall_seconds=round(wall, 3),
            mean_e5_ms_static=round(sum(v['e5_ms_static'] for v in results.values()) / len(results), 3),
            mean_e5_ms_h2_dyn=round(sum(v['e5_ms_h2_dyn'] for v in results.values()) / len(results), 3),
            roles_sha=sha(RUN / 'roles.json'),
            sample_sha=sha(RUN / 'sample.json'),
            mt_sha=sha(RUN / 'mt.json'),
        ),
    )
    print(f'roles.json saved ({len(results)} items in {wall:.2f}s)')


if __name__ == '__main__':
    main()
