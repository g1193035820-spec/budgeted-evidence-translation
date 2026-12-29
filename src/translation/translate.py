"""Build a frozen sentence and title translation bank once using NLLB-200-distilled-600M."""
from src.common.common import RUN, load, require, save, sha
from src.common.models import clock, device, open_model, torch

CODES = dict(
    ar='arb_Arab',
    bn='ben_Beng',
    de='deu_Latn',
    el='ell_Grek',
    es='spa_Latn',
    fa='pes_Arab',
    fr='fra_Latn',
    hi='hin_Deva',
    id='ind_Latn',
    it='ita_Latn',
    ja='jpn_Jpan',
    ko='kor_Hang',
    nl='nld_Latn',
    pl='pol_Latn',
    pt='por_Latn',
    ru='rus_Cyrl',
    sv='swe_Latn',
    sw='swh_Latn',
    th='tha_Thai',
    tr='tur_Latn',
    ur='urd_Arab',
    vi='vie_Latn',
    zh='zho_Hans',
)
BATCH = 16
LIMIT = 160


@torch.inference_mode()
def main():
    rows = load('sample.json')
    tok, model = open_model('nllb')
    target = tok.convert_tokens_to_ids('eng_Latn')
    bank, jobs, log = {}, [], []
    truncated = 0
    for row in rows:
        q = row['id']
        bank[q] = {}
        for p in row['candidates']:
            lang = p['language_code']
            if lang == 'en':
                continue
            require(lang in CODES, f'Unsupported language code: {lang}')
            tok.src_lang = CODES[lang]
            source = tok.convert_tokens_to_ids(CODES[lang])
            require(tok.unk_token_id not in (source, target), 'Bad language tag')

            title = (p.get('title') or '').strip()
            if title:
                t_ids = tok(title, truncation=True, max_length=512)['input_ids']
                require(t_ids[0] == source, 'Check NLLB title source input')
                jobs.append((q, f"{p['paragraph_id']}.title", t_ids, False))

            for i, s in enumerate(p['sentences']):
                text = s.strip()
                if not text:
                    continue
                raw_ids = tok(text, truncation=False)['input_ids']
                was_trunc = len(raw_ids) > 512
                if was_trunc:
                    truncated += 1
                    raw_ids = raw_ids[:511] + [tok.eos_token_id]
                require(raw_ids[0] == source, 'Check NLLB sentence source input')
                jobs.append((q, f"{p['paragraph_id']}.{i}", raw_ids, was_trunc))

    jobs.sort(key=lambda t: (len(t[2]), t[0], t[1]))
    print(f'{len(jobs)} units queued (truncated={truncated}) on {device}', flush=True)
    t0 = clock()
    for pos in range(0, len(jobs), BATCH):
        batch = jobs[pos : pos + BATCH]
        x = tok.pad({'input_ids': [j[2] for j in batch]}, padding=True, return_tensors='pt').to(device)
        start = clock()
        out = model.generate(
            **x,
            forced_bos_token_id=target,
            max_new_tokens=LIMIT,
            num_beams=1,
            do_sample=False,
        )
        ms = (clock() - start) * 1000.0
        log.append(dict(size=len(batch), ms=round(ms, 3)))
        decoded = tok.batch_decode(out, skip_special_tokens=True)
        for (q, sid, ids, was_trunc), pred, s in zip(batch, out.tolist(), decoded):
            require(pred[1] == target, 'Bad language output')
            generated = [tok_id for tok_id in pred[1:] if tok_id != tok.pad_token_id]
            bank[q][sid] = dict(
                text=s.strip(),
                src=len(ids),
                out=len(generated),
                ms=round(ms / len(batch), 3),
                batch=pos // BATCH,
                limit=len(generated) >= LIMIT,
                truncated_src=was_trunc,
                empty=not s.strip(),
            )
        if pos % (10 * BATCH) == 0 or pos + BATCH >= len(jobs):
            print(f'{pos + len(batch)}/{len(jobs)} in {clock() - t0:.1f}s', flush=True)

    wall = clock() - t0
    save('mt.json', bank)
    stats = dict(
        units=len(jobs),
        sentences=sum(1 for _, sid, _, _ in jobs if not sid.endswith('.title')),
        titles=sum(1 for _, sid, _, _ in jobs if sid.endswith('.title')),
        wall_seconds=round(wall, 3),
        empty=sum(x['empty'] for b in bank.values() for x in b.values()),
        capped=sum(x['limit'] for b in bank.values() for x in b.values()),
        truncated_src=truncated,
        total_src_tokens=sum(x['src'] for b in bank.values() for x in b.values()),
        total_out_tokens=sum(x['out'] for b in bank.values() for x in b.values()),
        mt_sha=sha(RUN / 'mt.json'),
        sample_sha=sha(RUN / 'sample.json'),
        batch_size=BATCH,
        max_new_tokens=LIMIT,
        decoding='greedy_beam1',
        batches=log,
    )
    save('mt_log.json', stats)
    print({k: v for k, v in stats.items() if k != 'batches'})


if __name__ == '__main__':
    main()
