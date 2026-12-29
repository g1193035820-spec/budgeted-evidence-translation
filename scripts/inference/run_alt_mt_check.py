"""MT-Engine Robustness Check: replace NLLB-600M with Qwen2.5-7B-Instruct as the MT engine.

On a stratified slice of val24 (default: 5 items x 24 languages = 120 items):
  1. Translate each item's gold answer_doc sentences into English (EN) and into question language L
     using Qwen2.5-7B-Instruct (4-bit) — completely different architecture from seq2seq NLLB-600M.
  2. Evaluate readers (qwen15b, qwen3b_4bit) on:
       - none (existing)
       - nllb_answer_en vs nllb_answer_q (existing NLLB predictions on exact same items)
       - llm_answer_en  vs llm_answer_q  (fresh Qwen2.5-7B-translated answer_doc)
  3. Report paired bootstrap 95% CIs and permutation p-values for H3 (answer_q - answer_en)
     under BOTH NLLB-600M and Qwen2.5-7B MT, plus script-match rates.

Usage:
  PILOT_RUN=val24 python -m scripts.inference.run_alt_mt_check --limit-per-lang 5 --readers qwen15b qwen3b_4bit
"""
import argparse
import gc
import json
from pathlib import Path
import numpy as np

from src.common.common import ROOT, RUN, load
from src.inference.answer import MAX_NEW_TOKENS, parse_response, valid_sentence_ids
from src.inference.answer_v3 import LANG_NAMES, build_prompt_text, open_reader_v3
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT, script_stats
from src.evaluation.evaluate_v3 import score_answer_ml
from src.common.models import clock, torch
from src.allocation.policies import build_context


def f1_ml(pred, gold, lang):
    return score_answer_ml(pred, gold, lang)[1]


def select_stratified(sample, limit_per_lang):
    by_lang = {}
    for row in sample:
        by_lang.setdefault(row['question_language'], []).append(row)
    chosen = []
    for ql in sorted(by_lang.keys()):
        chosen.extend(by_lang[ql][:limit_per_lang])
    return chosen


def translate_paragraph_llm(tok, model, title, sents, target_lang_code):
    tname = LANG_NAMES.get(target_lang_code, target_lang_code)
    numbered = '\n'.join(f'[{i}] {s}' for i, s in enumerate(sents))
    sys_p = (
        f'You are a faithful machine translator. Translate the title and each numbered sentence into {tname}. '
        'Preserve all named entities, numbers, dates, and exact facts accurately. '
        'Keep the exact line format: first line "TITLE: <translated title>", then one line per sentence "[i] <translation>". '
        'Output ONLY the translation lines, no explanations.'
    )
    usr_p = f'TITLE: {title}\n{numbered}'
    msgs = [{'role': 'system', 'content': sys_p}, {'role': 'user', 'content': usr_p}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors='pt', truncation=False)
    plen = int(enc['input_ids'].shape[1])
    dev = next(model.parameters()).device
    enc = {k: v.to(dev) for k, v in enc.items()}
    max_new = min(768, max(160, int(plen * 1.4)))
    with torch.inference_mode():
        gen = model.generate(
            **enc,
            max_new_tokens=max_new,
            do_sample=False,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=tok.eos_token_id,
        )
    raw = tok.decode(gen[0][plen:], skip_special_tokens=True).strip()
    t_out = title
    s_out = list(sents)
    for line in raw.splitlines():
        line = line.strip()
        if line.upper().startswith('TITLE:'):
            val = line.split(':', 1)[1].strip()
            if val:
                t_out = val
        elif line.startswith('[') and ']' in line:
            head, rest = line[1:].split(']', 1)
            if head.strip().isdigit():
                idx = int(head.strip())
                if 0 <= idx < len(s_out) and rest.strip():
                    s_out[idx] = rest.strip()
    return t_out, s_out


def build_alt_mt_bank(rows, labels, cache_path):
    bank = json.loads(cache_path.read_bytes()) if cache_path.is_file() else {}
    todo = []
    for row in rows:
        qid = row['id']
        ql = row['question_language']
        entry = bank.get(qid, {})
        if 'en' not in entry:
            todo.append((row, 'en'))
        if ql != 'en' and 'q' not in entry:
            todo.append((row, 'q'))
    print(f'[alt-MT] items={len(rows)} pairs_todo={len(todo)}', flush=True)
    if not todo:
        return bank

    tok, model, _ = open_reader_v3('qwen7b_4bit')
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    t0 = clock()
    for i, (row, ch) in enumerate(todo, 1):
        qid = row['id']
        ql = row['question_language']
        a_pid = labels[qid]['answer_doc']
        pmap = {p['paragraph_id']: p for p in row['candidates']}
        para = pmap[a_pid]
        tgt = 'en' if ch == 'en' else ql
        if para['language_code'] == tgt:
            tr_title, tr_sents = para['title'], list(para['sentences'])
        else:
            tr_title, tr_sents = translate_paragraph_llm(tok, model, para['title'], para['sentences'], tgt)
        unit_map = {f'{a_pid}.title': {'text': tr_title}}
        for j, s in enumerate(tr_sents):
            unit_map[f'{a_pid}.{j}'] = {'text': s}
        bank.setdefault(qid, {})[ch] = dict(pid=a_pid, target=tgt, units=unit_map)
        if i % 15 == 0 or i == len(todo):
            cache_path.write_text(json.dumps(bank, ensure_ascii=False, indent=1), encoding='utf-8')
            print(f'  [alt-MT] {i}/{len(todo)} ({clock()-t0:.1f}s)', flush=True)
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return bank


def eval_reader_alt_mt(reader_tag, rows, labels, alt_bank, out_dir):
    out_path = out_dir / f'preds_{reader_tag}.json'
    preds = json.loads(out_path.read_bytes()) if out_path.is_file() else {'llm_answer_en': {}, 'llm_answer_q': {}}
    need = any(r['id'] not in preds[ch] for ch in ('llm_answer_en', 'llm_answer_q') for r in rows)
    if need:
        tok, model, _ = open_reader_v3(reader_tag)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        dev = next(model.parameters()).device
        t0 = clock()
        for pol, ch in [('llm_answer_en', 'en'), ('llm_answer_q', 'q')]:
            todo = [r for r in rows if r['id'] not in preds[pol]]
            print(f'[{reader_tag}] {pol}: todo={len(todo)}', flush=True)
            for i, row in enumerate(todo, 1):
                qid = row['id']
                ql = row['question_language']
                ch_eff = 'en' if (ch == 'q' and ql == 'en') else ch
                info = alt_bank[qid][ch_eff]
                unit_map = info['units']
                units = set(unit_map.keys())
                ctx = build_context(row, unit_map, units)
                prompt = build_prompt_text(tok, row, ctx, q_en_text=None, instr_l=False)
                enc = tok(prompt, return_tensors='pt', truncation=False)
                plen = int(enc['input_ids'].shape[1])
                enc = {k: v.to(dev) for k, v in enc.items()}
                with torch.inference_mode():
                    gen = model.generate(
                        **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                        temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id,
                    )
                raw = tok.decode(gen[0][plen:], skip_special_tokens=True).strip()
                parsed = parse_response(raw, valid_sentence_ids(row))
                preds[pol][qid] = dict(pred_answer=parsed['answer'], parse_ok=bool(parsed['parse_ok']), raw=raw)
                if i % 30 == 0 or i == len(todo):
                    out_path.write_text(json.dumps(preds, ensure_ascii=False, indent=1), encoding='utf-8')
                    print(f'  [{reader_tag}:{pol}] {i}/{len(todo)} ({clock()-t0:.1f}s)', flush=True)
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return preds


def bootstrap_diff(a, b, n_boot=5000, seed=42):
    rng = np.random.default_rng(seed)
    diff = (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)) * 100.0
    mean = float(diff.mean())
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(diff)))
    perm = np.abs((signs * diff).mean(axis=1))
    p = float((np.sum(perm >= abs(mean) - 1e-12) + 1) / (n_boot + 1))
    return dict(diff=round(mean, 2), ci=[round(float(lo), 2), round(float(hi), 2)], p=round(p, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit-per-lang', type=int, default=5)
    ap.add_argument('--readers', nargs='+', default=['qwen15b', 'qwen3b_4bit'])
    args = ap.parse_args()

    sample = load('sample.json')
    labels = load('labels.json')
    rows = select_stratified(sample, args.limit_per_lang)
    qids = [r['id'] for r in rows]
    non_en_qids = [r['id'] for r in rows if r['question_language'] != 'en']
    nl_qids = [r['id'] for r in rows if r['question_language'] in EXP_SCRIPT]

    out_dir = RUN / 'alt_mt_qwen7b'
    out_dir.mkdir(exist_ok=True, parents=True)
    alt_bank = build_alt_mt_bank(rows, labels, out_dir / 'alt_mt_bank.json')

    # Merge with any previously evaluated readers so partial runs (e.g. 1.5B/3B first, 7B/Mistral later)
    # accumulate instead of overwriting each other.
    report_path = RUN / 'alt_mt_check.json'
    if report_path.is_file():
        report = json.loads(report_path.read_bytes())
        report.setdefault('readers', {})
        report.update(n=len(rows), n_non_en=len(non_en_qids), n_nonlatin=len(nl_qids),
                      mt_engine='Qwen/Qwen2.5-7B-Instruct (4-bit)')
    else:
        report = dict(n=len(rows), n_non_en=len(non_en_qids), n_nonlatin=len(nl_qids),
                      mt_engine='Qwen/Qwen2.5-7B-Instruct (4-bit)', readers={})

    for rtag in args.readers:
        preds_llm = eval_reader_alt_mt(rtag, rows, labels, alt_bank, out_dir)
        pdir = RUN / f'preds_v3_{rtag}'
        ex = {p: json.loads((pdir / f'{p}.json').read_bytes())['records']
              for p in ('none', 'oracle_answer_en', 'oracle_answer_q') if (pdir / f'{p}.json').is_file()}
        all_pols = dict(ex, **preds_llm)

        def score(pol, subset):
            f1s = [f1_ml(all_pols[pol][q].get('pred_answer', '') or '', labels[q]['answer'], labels[q]['question_language'])
                   for q in subset]
            sm = []
            for q in subset:
                ql = labels[q]['question_language']
                if ql in EXP_SCRIPT:
                    m, _ = script_stats(all_pols[pol][q].get('pred_answer', '') or '', ql)
                    sm.append(1.0 if (m is not None and m >= 0.5) else 0.0)
            return dict(f1s=f1s, ans_f1=round(100.0 * float(np.mean(f1s)), 2),
                        script_match=round(100.0 * float(np.mean(sm)), 1) if sm else None)

        sc_all = {p: score(p, qids) for p in all_pols}
        sc_nl = {p: score(p, nl_qids) for p in all_pols}
        ct = {}
        for a, b in [('llm_answer_q', 'llm_answer_en'), ('llm_answer_q', 'none'), ('llm_answer_en', 'none'),
                     ('oracle_answer_q', 'oracle_answer_en'), ('llm_answer_q', 'oracle_answer_q'),
                     ('llm_answer_en', 'oracle_answer_en')]:
            if a in sc_all and b in sc_all:
                ct[f'{a} - {b} (all)'] = bootstrap_diff(sc_all[a]['f1s'], sc_all[b]['f1s'])
                ct[f'{a} - {b} (nonlatin)'] = bootstrap_diff(sc_nl[a]['f1s'], sc_nl[b]['f1s'])

        report['readers'][rtag] = dict(
            summary_all={p: {k: v for k, v in d.items() if k != 'f1s'} for p, d in sc_all.items()},
            summary_nonlatin={p: {k: v for k, v in d.items() if k != 'f1s'} for p, d in sc_nl.items()},
            contrasts=ct,
        )

    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    # Render the markdown report for ALL readers accumulated so far.
    lines = [
        f'# Alternative MT Engine Robustness Check: Qwen2.5-7B as MT vs NLLB-600M (val24 slice, n={len(rows)} = {args.limit_per_lang}/lang)',
        '',
    ]
    meta = [('none', 'None'), ('oracle_answer_en', 'NLLB-600M'), ('oracle_answer_q', 'NLLB-600M'),
            ('llm_answer_en', 'Qwen2.5-7B'), ('llm_answer_q', 'Qwen2.5-7B')]
    order = [t for t in ['qwen15b', 'qwen3b_4bit', 'qwen7b_4bit', 'mistral7b_4bit'] if t in report['readers']]
    order += [t for t in report['readers'] if t not in order]
    for rtag in order:
        rr = report['readers'][rtag]
        sa, sn, ct = rr['summary_all'], rr['summary_nonlatin'], rr['contrasts']
        lines += [
            f'## Reader: {rtag}',
            '',
            '| Policy | MT Engine | All Ans F1 (n=' + str(report['n']) + ') | Non-Latin F1 (n=' + str(report['n_nonlatin']) + ') | Non-Latin Script Match |',
            '|---|---|---:|---:|---:|',
        ]
        for p, eng in meta:
            if p in sa:
                lines.append(f"| {p} | {eng} | **{sa[p]['ans_f1']:.2f}** | {sn[p]['ans_f1']:.2f} | {sn[p]['script_match']:.1f}% |")
        lines += ['', 'Paired bootstrap contrasts:']
        for ck, cv in ct.items():
            lines.append(f"- `{ck}`: **{cv['diff']:+.2f}** [{cv['ci'][0]:+.2f}, {cv['ci'][1]:+.2f}] p={cv['p']:.4f}")
        lines.append('')
    md = '\n'.join(lines) + '\n'
    (RUN / 'ALT_MT_REPORT.md').write_text(md, encoding='utf-8')
    print(md, flush=True)


if __name__ == '__main__':
    main()
