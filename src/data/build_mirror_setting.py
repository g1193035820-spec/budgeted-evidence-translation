"""Build the mirror second setting: HotpotQA (all-English evidence) with questions in L.

Motivation (external validity / opposite evidence-language regime):
  XHotpotQA asks questions in L with native-L gold evidence (gold docs are never English for
  non-English questions).  The mirror setting keeps the *same* question-answering interface
  (question in L, answer in L) but the evidence is monolingual English, which is the common
  deployment regime (English retrieval corpus + multilingual users).  Here the translation budget
  can be spent on either side: translate the short question into the evidence language (EN) or
  translate the long English evidence into the question language (L).

Stages:
  build      : read HotpotQA distractor dev parquet (downloaded to data/hotpotqa_dev/), filter to
               XHotpotQA-like eligible bridge/span items, deterministically sample 12 items per
               language for the 11 non-Latin languages + English reference, shuffle candidates to
               p00..p09, write runs/mirror_enq/mirror_base.json.
  translate  : CPU NLLB-200-distilled-600M translates question_en -> L and gold answer_en -> L
               (identity for en), writes sample.json, labels.json, audit.json in runs/mirror_enq/.

After this script:
  PILOT_RUN=mirror_enq CUDA_VISIBLE_DEVICES="" python -m src.translation.translate_v3     (mt_q + qmt banks on CPU)
  PILOT_RUN=mirror_enq python -m src.inference.answer_v3 --model qwen15b --policies ...
"""
from src.common.common import RXTRACE
import argparse
import json
import re
import unicodedata
from collections import Counter

from src.common.common import ROOT, SEED, digest, require, save, sha

RUN_NAME = 'mirror_enq'
RUN_DIR = ROOT / 'runs' / RUN_NAME
PARQUET = ROOT / 'data' / 'hotpotqa_dev' / 'validation-00000.parquet'
PARQUET_URL = ('https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/'
               'refs%2Fconvert%2Fparquet/distractor/validation/0000.parquet')
PARQUET_SHA = None  # filled after first download in the local audit only (not an upstream-pinned hash)
LANGS = ['zh', 'ja', 'ko', 'ar', 'hi', 'ru', 'bn', 'el', 'th', 'fa', 'ur', 'en']
N_PER_LANG = 12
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
    """Return (roles, reason) mimicking prepare.infer on XHotpotQA (bridge, span answer, unique hit)."""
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
    # supporting sentence text for each gold title
    gold_sup = {t: [ctx_sents[t2i[t]][si] for tt, si in zip(titles, sids) if tt == t] for t in gold_titles}
    hit_titles = {t for t in gold_titles if any(words(ans) in words(s) for s in gold_sup[t])}
    if len(hit_titles) != 1:
        return None, 'no_unique_answer_hit'
    a = next(iter(hit_titles))
    b = next(t for t in gold_titles if t != a)
    return dict(answer_title=a, bridge_title=b), 'eligible'


def stage_build():
    import pyarrow.parquet as pq
    require(PARQUET.is_file(), f'missing {PARQUET}; download with curl -L -o ... "{PARQUET_URL}"')
    rows = []
    counts = Counter()
    f = pq.ParquetFile(PARQUET)
    for batch in f.iter_batches(batch_size=256):
        for row in batch.to_pylist():
            roles, reason = eligible(row)
            counts[reason] += 1
            if roles:
                rows.append((row, roles))
    rows.sort(key=lambda t: digest(f'mirror/{SEED}/{t[0]["id"]}'))
    n = N_PER_LANG * len(LANGS)
    require(len(rows) >= n, f'not enough eligible rows: {len(rows)}')
    chosen = rows[:n]
    items = []
    for k, (row, roles) in enumerate(chosen):
        lang = LANGS[k // N_PER_LANG]
        ctx_titles = list(row['context']['title'])
        ctx_sents = list(row['context']['sentences'])
        order = sorted(range(len(ctx_titles)), key=lambda i: digest(f'pord/{SEED}/{row["id"]}/{ctx_titles[i]}'))
        title2pid = {ctx_titles[i]: f'p{i:02d}' for i, i in enumerate(order)}
        cands = []
        for i in order:
            cands.append(dict(paragraph_id=title2pid[ctx_titles[i]], language_code='en',
                              title=ctx_titles[i], sentences=list(ctx_sents[i])))
        a_pid = title2pid[roles['answer_title']]
        b_pid = title2pid[roles['bridge_title']]
        support = sorted({f'{title2pid[t]}.{si}' for t, si in
                          zip(row['supporting_facts']['title'], row['supporting_facts']['sent_id'])})
        items.append(dict(
            id=f'{row["id"]}__{lang}', hotpot_id=row['id'], target_lang=lang,
            question_en=row['question'], answer_en=row['answer'], level=row['level'],
            answer_doc=a_pid, bridge_doc=b_pid, support=support, candidates=cands,
        ))
    out = dict(setting='hotpotqa_dev_en_evidence', n=len(items), n_per_lang=N_PER_LANG,
               langs=LANGS, seed=SEED, eligibility=dict(counts),
               parquet=str(PARQUET.relative_to(ROOT)), parquet_sha=sha(PARQUET), parquet_url=PARQUET_URL,
               items=items)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (RUN_DIR / 'mirror_base.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf8')
    print('eligible', counts, 'chosen', len(items), Counter(x['target_lang'] for x in items))


def stage_translate():
    import os
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
    rx = RXTRACE
    import torch
    import transformers as hf
    from src.translation.translate import CODES
    codes = dict(CODES, en='eng_Latn')
    base = rx / 'cache/models/nllb'
    torch.set_num_threads(6)
    tok = hf.AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=True)
    state = torch.load(base / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    config = hf.AutoConfig.from_pretrained(base, local_files_only=True)
    model = hf.AutoModelForSeq2SeqLM.from_pretrained(None, config=config, state_dict=state, torch_dtype=torch.float32)
    del state
    model.generation_config = hf.GenerationConfig.from_pretrained(base, local_files_only=True)
    model.eval()
    tok.src_lang = 'eng_Latn'
    src_id = tok.convert_tokens_to_ids('eng_Latn')

    base_obj = json.loads((RUN_DIR / 'mirror_base.json').read_bytes())
    items = base_obj['items']

    @torch.inference_mode()
    def tr_en(text, lang):
        if lang == 'en':
            return text
        ids = tok(text, return_tensors='pt', truncation=False)['input_ids']
        require(int(ids[0, 0]) == src_id, 'NLLB src tag')
        out = model.generate(input_ids=ids, forced_bos_token_id=tok.convert_tokens_to_ids(codes[lang]),
                             max_new_tokens=96, num_beams=4, do_sample=False)
        return tok.decode(out[0], skip_special_tokens=True).strip()

    sample, labels = [], {}
    cache = {}
    for k, it in enumerate(items):
        L = it['target_lang']
        key_q = (it['question_en'], L)
        key_a = (it['answer_en'], L)
        qL = cache.get(key_q) or tr_en(it['question_en'], L)
        aL = cache.get(key_a) or tr_en(it['answer_en'], L)
        cache[key_q], cache[key_a] = qL, aL
        if not qL.strip() or not aL.strip():
            raise RuntimeError(f'empty translation for {it["id"]}')
        sample.append(dict(id=it['id'], question=qL, candidates=it['candidates'],
                           question_language=L, answer_language=L))
        labels[it['id']] = dict(
            answer=aL, answer_en=it['answer_en'], question_en=it['question_en'],
            answer_doc=it['answer_doc'], bridge_doc=it['bridge_doc'], support=it['support'],
            question_language=L, answer_language=L, question_language_name=LANG_NAMES[L],
            status='accepted', flags={}, hotpot_id=it['hotpot_id'], level=it['level'],
        )
        if (k + 1) % 24 == 0:
            print(f'translated {k + 1}/{len(items)}', flush=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    # NOTE: write directly into RUN_DIR (common.save() resolves relative to PILOT_RUN, which may be unset).
    (RUN_DIR / 'sample.json').write_text(json.dumps(sample, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    (RUN_DIR / 'labels.json').write_text(json.dumps(labels, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    audit = dict(
        setting='hotpotqa_dev_en_evidence', source='hotpotqa/hotpot_qa distractor validation (dev)',
        parquet_sha=base_obj['parquet_sha'], n_sample=len(sample), n_per_lang=N_PER_LANG, langs=LANGS,
        seed=SEED, eligibility=base_obj['eligibility'],
        sample_by_language=dict(Counter(r['question_language'] for r in sample)),
        sample_sha=sha(RUN_DIR / 'sample.json'), labels_sha=sha(RUN_DIR / 'labels.json'),
        mt_translation='NLLB-200-distilled-600M beams=4 (question_en->L, answer_en->L)',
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
