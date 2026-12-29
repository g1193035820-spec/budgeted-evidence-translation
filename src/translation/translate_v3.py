"""V3 frozen multilingual translation bank builder (NLLB-200-distilled-600M, greedy).

Produces inside runs/<PILOT_RUN>/:
  mt.json    : {qid: {unit_key: rec}}   candidate units translated into ENGLISH (eng_Latn)
  mt_q.json  : {qid: {unit_key: rec}}   candidate units translated into the QUESTION language L
                                          (only units whose language_code != L; English questions omitted)
  qmt.json   : {qid: rec}               question translated into ENGLISH (non-English questions only)
  mt_log.json: statistics + SHA-256

Resumable: progress is checkpointed to translate_v3_ckpt.json every CKPT_EVERY batches.
"""
import argparse
import json
from collections import Counter
from src.common.common import RUN, load, require, save, sha
from src.common.models import clock, device, open_model, torch
from src.translation.translate import CODES, BATCH, LIMIT

ENG = 'eng_Latn'
CODES_EN = dict(CODES, en='eng_Latn')
CKPT_EVERY = 100


def enc_ids(tok, text, src_code, source_id):
    raw_ids = tok(text, truncation=False)['input_ids']
    was_trunc = len(raw_ids) > 512
    if was_trunc:
        raw_ids = raw_ids[:511] + [tok.eos_token_id]
    require(raw_ids[0] == source_id, 'NLLB source language tag mismatch')
    return raw_ids, was_trunc


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--max-batches', type=int, default=None, help='Stop after N new batches (for chunking)')
    parser.add_argument('--channels', default='en,q,question', help='Comma list of en,q,question channels to build')
    args = parser.parse_args()
    channels = set(args.channels.split(','))

    rows = load('sample.json')
    tok, model = open_model('nllb')
    target_ids = {name: tok.convert_tokens_to_ids(code) for name, code in CODES_EN.items()}
    require(tok.unk_token_id not in target_ids.values(), 'Bad target language tag')

    jobs = []
    for row in rows:
        qid = row['id']
        qlang = row['question_language']
        for p in row['candidates']:
            lang = p['language_code']
            title = (p.get('title') or '').strip()
            # --- English channel ---
            if lang != 'en' and 'en' in channels:
                tok.src_lang = CODES_EN[lang]
                src_id = tok.convert_tokens_to_ids(CODES_EN[lang])
                if title:
                    ids, tr = enc_ids(tok, title, CODES_EN[lang], src_id)
                    jobs.append((qid, 'en', f"{p['paragraph_id']}.title", ids, tr, 'en'))
                for i, s in enumerate(p['sentences']):
                    text = s.strip()
                    if not text:
                        continue
                    ids, tr = enc_ids(tok, text, CODES_EN[lang], src_id)
                    jobs.append((qid, 'en', f"{p['paragraph_id']}.{i}", ids, tr, 'en'))
            # --- question-language channel ---
            if qlang != 'en' and lang != qlang and 'q' in channels:
                tok.src_lang = CODES_EN[lang]
                src_id = tok.convert_tokens_to_ids(CODES_EN[lang])
                if title:
                    ids, tr = enc_ids(tok, title, CODES_EN[lang], src_id)
                    jobs.append((qid, 'q', f"{p['paragraph_id']}.title", ids, tr, qlang))
                for i, s in enumerate(p['sentences']):
                    text = s.strip()
                    if not text:
                        continue
                    ids, tr = enc_ids(tok, text, CODES_EN[lang], src_id)
                    jobs.append((qid, 'q', f"{p['paragraph_id']}.{i}", ids, tr, qlang))
        # --- question -> English channel ---
        if qlang != 'en' and 'question' in channels:
            q = (row.get('question') or '').strip()
            if q:
                tok.src_lang = CODES_EN[qlang]
                src_id = tok.convert_tokens_to_ids(CODES_EN[qlang])
                ids, tr = enc_ids(tok, q, CODES_EN[qlang], src_id)
                jobs.append((qid, 'question', '', ids, tr, 'en'))

    # Sort by target language, then length for efficient padded batches
    jobs.sort(key=lambda t: (t[5], len(t[3]), t[0], t[1], t[2]))

    ckpt_path = RUN / 'translate_v3_ckpt.json'
    ckpt = json.loads(ckpt_path.read_bytes()) if ckpt_path.is_file() else {}

    def done(j):
        qid, channel, key = j[0], j[1], j[2]
        d = ckpt.get(qid, {}).get(channel)
        if d is None:
            return False
        return True if channel == 'question' else (key in d)

    todo = [j for j in jobs if not done(j)]
    print(f'{len(jobs)} total jobs, {len(jobs) - len(todo)} cached, {len(todo)} todo on {device}', flush=True)
    t0 = clock()
    n_batches_done = 0
    # Build batches strictly within a single target language
    batches = []
    for tn in sorted({j[5] for j in todo}):
        group = [j for j in todo if j[5] == tn]
        for pos in range(0, len(group), BATCH):
            batches.append((tn, group[pos : pos + BATCH]))
    done_units = 0
    total_todo = len(todo)
    for target_name, batch in batches:
        if args.max_batches is not None and n_batches_done >= args.max_batches:
            break
        target = target_ids[target_name]
        x = tok.pad({'input_ids': [j[3] for j in batch]}, padding=True, return_tensors='pt').to(device)
        start = clock()
        out = model.generate(**x, forced_bos_token_id=target, max_new_tokens=LIMIT, num_beams=1, do_sample=False)
        ms = (clock() - start) * 1000.0
        decoded = tok.batch_decode(out, skip_special_tokens=True)
        for (qid, channel, key, ids, was_trunc, _tn), pred, s in zip(batch, out.tolist(), decoded):
            require(pred[1] == target, 'Bad language output')
            generated = [tid for tid in pred[1:] if tid != tok.pad_token_id]
            rec = dict(
                text=s.strip(),
                src=len(ids),
                out=len(generated),
                ms=round(ms / len(batch), 3),
                limit=len(generated) >= LIMIT,
                truncated_src=was_trunc,
                empty=not s.strip(),
            )
            if channel == 'question':
                ckpt.setdefault(qid, {})['question'] = rec
            else:
                ckpt.setdefault(qid, {}).setdefault(channel, {})[key] = rec
        n_batches_done += 1
        done_units += len(batch)
        if n_batches_done % CKPT_EVERY == 0 or done_units >= total_todo:
            tmp = ckpt_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(ckpt, ensure_ascii=False), encoding='utf8')
            tmp.replace(ckpt_path)
            print(f'  {done_units}/{total_todo} new units in {clock() - t0:.1f}s (batches={n_batches_done})', flush=True)

    # Write final artifacts only when all jobs are done
    remaining = sum(1 for j in jobs if not done(j))
    if remaining:
        print(f'Checkpoint saved; {remaining} units still todo. Re-run to continue.', flush=True)
        return

    mt, mt_q, qmt = {}, {}, {}
    for row in rows:
        qid = row['id']
        mt[qid] = ckpt.get(qid, {}).get('en', {})
        if row['question_language'] != 'en':
            mt_q[qid] = ckpt.get(qid, {}).get('q', {})
        if 'question' in ckpt.get(qid, {}):
            qmt[qid] = ckpt[qid]['question']
    save('mt.json', mt)
    save('mt_q.json', mt_q)
    save('qmt.json', qmt)

    def stats(bank):
        recs = [x for d in bank.values() for x in d.values()]
        return dict(units=len(recs), empty=sum(r['empty'] for r in recs), capped=sum(r['limit'] for r in recs),
                    truncated_src=sum(r['truncated_src'] for r in recs), src_tokens=sum(r['src'] for r in recs),
                    out_tokens=sum(r['out'] for r in recs))

    qrecs = list(qmt.values())
    log = dict(
        n=len(rows),
        mt_en=stats(mt),
        mt_q=stats(mt_q),
        qmt=dict(units=len(qrecs), empty=sum(r['empty'] for r in qrecs), capped=sum(r['limit'] for r in qrecs),
                 truncated_src=sum(r['truncated_src'] for r in qrecs), src_tokens=sum(r['src'] for r in qrecs),
                 out_tokens=sum(r['out'] for r in qrecs)),
        wall_seconds_last_chunk=round(clock() - t0, 3),
        batch_size=BATCH, max_new_tokens=LIMIT, decoding='greedy_beam1',
        mt_sha=sha(RUN / 'mt.json'), mt_q_sha=sha(RUN / 'mt_q.json'), qmt_sha=sha(RUN / 'qmt.json'),
        sample_sha=sha(RUN / 'sample.json'),
    )
    save('mt_log.json', log)
    print(json.dumps(log, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
