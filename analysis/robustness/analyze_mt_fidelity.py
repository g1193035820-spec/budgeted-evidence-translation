"""MT fidelity quality control for V3 banks (CPU only; run with pyarrow-enabled python).

- Question translation (qmt.json) vs the dataset's English source_question: chrF by question language.
- Candidate English translations (mt.json) vs the dataset's English source_sentences: chrF by source language.
"""
import argparse
from collections import Counter, defaultdict
import json
import sys
import unicodedata
from src.common.common import DATA, RUN, load, save


def chrF(pred, ref, max_n=4):
    def norm(s):
        s = unicodedata.normalize('NFKC', s or '').casefold()
        return ''.join(ch for ch in s if not ch.isspace())
    p, r = norm(pred), norm(ref)
    if not p or not r:
        return 0.0
    scores = []
    for n in range(1, max_n + 1):
        pn = Counter(p[i:i + n] for i in range(len(p) - n + 1))
        rn = Counter(r[i:i + n] for i in range(len(r) - n + 1))
        common = sum((pn & rn).values())
        if not pn or not rn:
            continue
        prec = common / sum(pn.values())
        rec = common / sum(rn.values())
        scores.append(2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0)
    return sum(scores) / len(scores) if scores else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', default=None, help='validation or train (default from audit)')
    args = parser.parse_args()
    import pyarrow.parquet as pq

    audit = load('audit.json')
    split = args.split or audit['split']
    shards = range(2) if split == 'validation' else range(4)
    rows = {}
    want = {r['id'] for r in load('sample.json')}
    for sh in shards:
        f = pq.ParquetFile(DATA / 'xhotpotqa_v1_1_audited' / f'{split}-{sh:05d}.parquet')
        for batch in f.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                if row['id'] in want:
                    rows[row['id']] = row

    sample = load('sample.json')
    qmt = load('qmt.json') if (RUN / 'qmt.json').exists() else {}
    mt = load('mt.json')

    q_by_lang = defaultdict(list)
    for r in sample:
        qid = r['id']
        if qid in qmt and qid in rows:
            q_by_lang[r['question_language']].append(chrF(qmt[qid]['text'], rows[qid]['source_question']))

    sent_by_lang = defaultdict(list)
    for r in sample:
        qid = r['id']
        if qid not in rows:
            continue
        src = {p['paragraph_id']: p for p in rows[qid]['candidates']}
        for p in r['candidates']:
            if p['language_code'] == 'en':
                continue
            sp = src[p['paragraph_id']]
            for i, s in enumerate(p['sentences']):
                key = f"{p['paragraph_id']}.{i}"
                if key in mt[qid] and i < len(sp['source_sentences']):
                    ref = sp['source_sentences'][i]
                    if ref.strip():
                        sent_by_lang[p['language_code']].append(chrF(mt[qid][key]['text'], ref))

    def summarize(d):
        return {lang: dict(n=len(v), mean_chrF=round(sum(v) / len(v), 4)) for lang, v in sorted(d.items())}

    out = dict(
        run=RUN.name, split=split,
        question_translation=summarize(q_by_lang),
        sentence_translation_en=summarize(sent_by_lang),
    )
    save('mt_fidelity.json', out)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
