"""Build the HotpotQA-Multi second dataset: new HotpotQA dev items with non-Latin questions
and cross-lingual (24-language) evidence, mirroring the evidence-language structure of
XHotpotQA while using questions/paragraphs disjoint from the mirror setting.

Stages:
  build      : read HotpotQA distractor dev parquet, apply the same eligibility filter as the
               mirror setting, EXCLUDE the 144 mirror-selected rows, deterministically sample
               20 items per non-Latin language (11 x 20 = 220) and assign each candidate
               paragraph an independent language from the 24-language pool, write
               runs/hotpot_multi/hotmulti_base.json.
  translate  : NLLB-200-distilled-600M (greedy, batched) translates question_en -> L,
               answer_en -> L and every non-English candidate unit (title + sentences) -> its
               assigned language; writes sample.json, labels.json, audit.json.
"""
import argparse
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from src.common.common import ROOT, SEED, digest, require, sha

RUN_NAME = 'hotpot_multi'
RUN_DIR = ROOT / 'runs' / RUN_NAME
PARQUET = ROOT / 'data' / 'hotpotqa_dev' / 'validation-00000.parquet'
PARQUET_URL = ('https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/'
               'refs%2Fconvert%2Fparquet/distractor/validation/0000.parquet')
QLANGS = ['zh', 'ja', 'ko', 'ar', 'hi', 'ru', 'bn', 'el', 'th', 'fa', 'ur']
POOL24 = ['ar', 'bn', 'de', 'el', 'en', 'es', 'fa', 'fr', 'hi', 'id', 'it', 'ja', 'ko',
          'nl', 'pl', 'pt', 'ru', 'sv', 'sw', 'th', 'tr', 'ur', 'vi', 'zh']
MIRROR_LANGS = ['zh', 'ja', 'ko', 'ar', 'hi', 'ru', 'bn', 'el', 'th', 'fa', 'ur', 'en']
MIRROR_N_PER_LANG = 12
N_PER_LANG = 20
LANG_NAMES = {
    'ar': 'Arabic', 'bn': 'Bengali', 'de': 'German', 'el': 'Greek', 'en': 'English',
    'es': 'Spanish', 'fa': 'Persian', 'fr': 'French', 'hi': 'Hindi', 'id': 'Indonesian',
    'it': 'Italian', 'ja': 'Japanese', 'ko': 'Korean', 'nl': 'Dutch', 'pl': 'Polish',
    'pt': 'Portuguese', 'ru': 'Russian', 'sv': 'Swedish', 'sw': 'Swahili', 'th': 'Thai',
    'tr': 'Turkish', 'ur': 'Urdu', 'vi': 'Vietnamese', 'zh': 'Chinese',
}


def words(s):
    return ' ' + ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold())) + ' '


def eligible(row):
    """Same filter as build_mirror_setting.eligible: bridge, span answer, 10 distinct paras, unique hit."""
    if row['type'] != 'bridge':
        return None, 'not_bridge'
    ans = (row['answer'] or '').strip()
    if not ans or ans.casefold() in ('yes', 'no') or len(ans.split()) > 8:
        return None, 'not_span'
    ctx_titles = list(row['context']['title'])
    ctx_sents = list(row['context']['sentences'])
    if len(ctx_titles) != 10 or len(set(ctx_titles)) != 10:
        return None, 'bad_context'
    if any(not s or not any(x.strip() for x in s) for s in ctx_sents):
        return None, 'empty_paragraph'
    t2i = {t: i for i, t in enumerate(ctx_titles)}
    sf = row['supporting_facts']
    titles, sids = list(sf['title']), list(sf['sent_id'])
    gold_titles = sorted(set(titles))
    if len(gold_titles) != 2 or any(t not in t2i for t in gold_titles):
        return None, 'invalid_pair'
    for t, si in zip(titles, sids):
        if t not in t2i or not (0 <= si < len(ctx_sents[t2i[t]])):
            return None, 'invalid_support'
    gold_sup = {t: [ctx_sents[t2i[t]][si] for tt, si in zip(titles, sids) if tt == t] for t in gold_titles}
    hit_titles = {t for t in gold_titles if any(words(ans) in words(s) for s in gold_sup[t])}
    if len(hit_titles) != 1:
        return None, 'no_unique_answer_hit'
    a = next(iter(hit_titles))
    b = next(t for t in gold_titles if t != a)
    return dict(answer_title=a, bridge_title=b), 'eligible'


def stage_build():
    import pyarrow.parquet as pq
    require(PARQUET.is_file(), f'missing {PARQUET}; download first')
    rows = []
    counts = Counter()
    f = pq.ParquetFile(PARQUET)
    for batch in f.iter_batches(batch_size=256):
        for row in batch.to_pylist():
            roles, reason = eligible(row)
            counts[reason] += 1
            if roles:
                rows.append((row, roles))
    # Mirror-selected rows (build_mirror_setting.stage_build) are excluded here.
    by_mirror = sorted(rows, key=lambda t: digest(f'mirror/{SEED}/{t[0]["id"]}'))
    mirror_ids = {r['id'] for r, _ in by_mirror[:MIRROR_N_PER_LANG * len(MIRROR_LANGS)]}
    rest = [(r, roles) for r, roles in rows if r['id'] not in mirror_ids]
    rest.sort(key=lambda t: digest(f'hotmulti/{SEED}/{t[0]["id"]}'))
    n = N_PER_LANG * len(QLANGS)
    require(len(rest) >= n, f'not enough eligible rows after mirror exclusion: {len(rest)}')
    chosen = rest[:n]
    items = []
    for k, (row, roles) in enumerate(chosen):
        L = QLANGS[k // N_PER_LANG]
        ctx_titles = list(row['context']['title'])
        ctx_sents = list(row['context']['sentences'])
        order = sorted(range(len(ctx_titles)), key=lambda i: digest(f'pord/{SEED}/{row["id"]}/{ctx_titles[i]}'))
        title2pid = {ctx_titles[i]: f'p{i:02d}' for i, i in enumerate(order)}
        cands = []
        for i in order:
            t = ctx_titles[i]
            clang = sorted(POOL24, key=lambda g: digest(f'hlang/{SEED}/{row["id"]}/{t}/{g}'))[0]
            cands.append(dict(paragraph_id=title2pid[t], language_code=clang,
                              title_en=t, sentences_en=list(ctx_sents[i])))
        a_pid = title2pid[roles['answer_title']]
        b_pid = title2pid[roles['bridge_title']]
        support = sorted({f'{title2pid[t]}.{si}' for t, si in
                          zip(row['supporting_facts']['title'], row['supporting_facts']['sent_id'])})
        items.append(dict(
            id=f'{row["id"]}__{L}', hotpot_id=row['id'], target_lang=L,
            question_en=row['question'], answer_en=row['answer'], level=row['level'],
            answer_doc=a_pid, bridge_doc=b_pid, support=support, candidates=cands,
        ))
    out = dict(setting='hotpotqa_dev_multilingual_evidence', n=len(items), n_per_lang=N_PER_LANG,
               question_langs=QLANGS, candidate_lang_pool=POOL24, seed=SEED,
               eligibility=dict(counts), mirror_ids_excluded=len(mirror_ids),
               parquet=str(PARQUET.relative_to(ROOT)), parquet_sha=sha(PARQUET), parquet_url=PARQUET_URL,
               items=items)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / 'hotmulti_base.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    cl = Counter(c['language_code'] for it in items for c in it['candidates'])
    print('eligible', counts, 'after_mirror_excl', len(rest), 'chosen', len(items))
    print('question langs', Counter(x['target_lang'] for x in items))
    print('candidate langs', dict(sorted(cl.items())))
    print('same-as-question candidates', sum(1 for it in items for c in it['candidates']
                                             if c['language_code'] == it['target_lang']),
          'of', sum(len(it['candidates']) for it in items))


def stage_translate():
    from src.common.models import device, open_model, torch
    from src.translation.translate import CODES, LIMIT
    codes = dict(CODES, en='eng_Latn')
    BATCH = 16
    base_obj = json.loads((RUN_DIR / 'hotmulti_base.json').read_bytes())
    items = base_obj['items']
    tok, model = open_model('nllb')
    tok.src_lang = codes['en']
    tgt_ids = {g: tok.convert_tokens_to_ids(c) for g, c in codes.items()}
    src_id = tok.convert_tokens_to_ids('eng_Latn')
    require(tok.unk_token_id not in tgt_ids.values(), 'bad NLLB target tag')

    # jobs: (item_idx, kind, key, ids, target_lang) ; kind in q/a/title/sent
    jobs = []
    for k, it in enumerate(items):
        L = it['target_lang']
        for kind, text in (('q', it['question_en']), ('a', it['answer_en'])):
            ids = tok(text, truncation=True, max_length=512)['input_ids']
            require(ids[0] == src_id, 'NLLB source tag missing')
            jobs.append((k, kind, '', ids, L))
        for c in it['candidates']:
            g = c['language_code']
            if g == 'en':
                c['title'] = c['title_en']
                c['sentences'] = list(c['sentences_en'])
                continue
            for j, text in enumerate([c['title_en']] + list(c['sentences_en'])):
                ids = tok(text, truncation=True, max_length=512)['input_ids']
                key = f'{c["paragraph_id"]}.0' if j == 0 else f'{c["paragraph_id"]}.{j - 1}'
                jobs.append((k, 'title' if j == 0 else 'sent', key, ids, g))
    # resumable: translations are checkpointed to build_translate_ckpt.json
    ckpt_path = RUN_DIR / 'build_translate_ckpt.json'
    trans = {}
    if ckpt_path.is_file():
        trans = {int(k): v for k, v in json.loads(ckpt_path.read_bytes()).items()}
    def _have(j):
        return j[2] in trans.get(j[0], {}).get(j[1], {})
    jobs = [j for j in jobs if not _have(j)]
    print(f'nllb translation: {len(jobs)} units todo on {device}', flush=True)
    batches = []
    for g in sorted({jobs[i][4] for i in range(len(jobs))}):
        group = sorted([i for i in range(len(jobs)) if jobs[i][4] == g], key=lambda i: len(jobs[i][3]))
        for pos in range(0, len(group), BATCH):
            batches.append((g, group[pos:pos + BATCH]))
    import time
    t0 = time.time()
    done = 0
    for g, idxs in batches:
        batch = [jobs[i] for i in idxs]
        x = tok.pad({'input_ids': [b[3] for b in batch]}, padding=True, return_tensors='pt').to(device)
        with torch.inference_mode():
            out = model.generate(**x, forced_bos_token_id=tgt_ids[g], max_new_tokens=LIMIT,
                                 num_beams=1, do_sample=False)
        dec = tok.batch_decode(out, skip_special_tokens=True)
        for (k, kind, key, ids, _g), s in zip(batch, dec):
            s = s.strip()
            require(bool(s), f'empty translation item={k} kind={kind} key={key}')
            trans.setdefault(k, {}).setdefault(kind, {})[key] = s
        done += len(batch)
        if done % 1600 < BATCH or done >= len(jobs):
            tmp = ckpt_path.with_suffix('.tmp')
            tmp.write_text(json.dumps(trans, ensure_ascii=False), encoding='utf8')
            tmp.replace(ckpt_path)
            print(f'  {done}/{len(jobs)} units in {time.time() - t0:.1f}s', flush=True)

    sample, labels = [], {}
    for k, it in enumerate(items):
        L = it['target_lang']
        tr = trans[k]
        cands = []
        for c in it['candidates']:
            pid = c['paragraph_id']
            if c['language_code'] == 'en':
                cands.append(dict(paragraph_id=pid, language_code='en', title=c['title'],
                                  sentences=list(c['sentences'])))
            else:
                ctitle = tr['title'][f'{pid}.0']
                csents = [tr['sent'][f'{pid}.{j}'] for j in range(len(c['sentences_en']))]
                cands.append(dict(paragraph_id=pid, language_code=c['language_code'], title=ctitle,
                                  sentences=csents))
        qL, aL = tr['q'][''], tr['a']['']
        sample.append(dict(id=it['id'], question=qL, candidates=cands,
                           question_language=L, answer_language=L))
        labels[it['id']] = dict(
            answer=aL, answer_en=it['answer_en'], question_en=it['question_en'],
            answer_doc=it['answer_doc'], bridge_doc=it['bridge_doc'], support=it['support'],
            question_language=L, answer_language=L, question_language_name=LANG_NAMES[L],
            status='accepted', flags={}, hotpot_id=it['hotpot_id'], level=it['level'],
        )
    (RUN_DIR / 'sample.json').write_text(json.dumps(sample, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    (RUN_DIR / 'labels.json').write_text(json.dumps(labels, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    audit = dict(
        setting='hotpotqa_dev_multilingual_evidence', source='hotpotqa/hotpot_qa distractor validation (dev)',
        parquet_sha=base_obj['parquet_sha'], n_sample=len(sample), n_per_lang=N_PER_LANG,
        question_langs=QLANGS, candidate_lang_pool=POOL24, seed=SEED,
        eligibility=base_obj['eligibility'], mirror_ids_excluded=base_obj['mirror_ids_excluded'],
        sample_by_language=dict(Counter(r['question_language'] for r in sample)),
        sample_sha=sha(RUN_DIR / 'sample.json'), labels_sha=sha(RUN_DIR / 'labels.json'),
        mt_translation='NLLB-200-distilled-600M greedy (question_en->L, answer_en->L, candidate units en->assigned language)',
    )
    (RUN_DIR / 'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['build', 'translate'], required=True)
    args = ap.parse_args()
    if args.stage == 'build':
        stage_build()
    else:
        stage_translate()
