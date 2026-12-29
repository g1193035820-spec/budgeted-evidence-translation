"""Read the four train shards only. Save model inputs separately from labels."""
from collections import Counter
import json
import re
import sys
import unicodedata
from src.common.common import (CONFIG, DATA, MANIFEST_SHA, REV, RUN, SEED, SIZES, digest, require, save, sha)


def words(s):
    return ' ' + ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', s).casefold())) + ' '


def infer(row):
    # No assumption about which support comes first. This is a diagnostic proxy.
    docs = {p['paragraph_id']: p for p in row['candidates']}
    facts = row['supporting_facts']
    ids = {f['paragraph_id'] for f in facts}
    if len(ids) != 2 or not ids.issubset(docs):
        return None, 'invalid_pair'
    if any(not f['in_bounds'] or not 0 <= f['sentence_index'] < min(
            len(docs[f['paragraph_id']][k]) for k in ('sentences','source_sentences')) for f in facts):
        return None, 'invalid_support'
    ans = words(row['source_answer'])
    if ans.strip() in ('','yes','no'):
        return None, 'not_span'
    hits = {f['paragraph_id'] for f in facts
            if ans in words(docs[f['paragraph_id']]['source_sentences'][f['sentence_index']])}
    if len(hits) != 1:
        return None, 'no_unique_answer_hit'
    if any(docs[i]['language_code'] == 'en' for i in ids):
        return None, 'no_translation_needed_on_one_side'
    a, b = next(iter(hits)), next(iter(ids - hits))
    if any(not any(s.strip() for s in docs[i]['sentences']) for i in ids):
        return None, 'empty_paragraph'
    return dict(answer_doc=a, bridge_doc=b), 'eligible'


def public(row):
    return dict(id=row['id'], question=row['question'], candidates=[
        {k:p[k] for k in ('paragraph_id','language_code','title','sentences')}
        for p in row['candidates']])


def main():
    import pyarrow
    import pyarrow.parquet as pq
    require(not (RUN / 'sample.json').exists(), 'Choose a new PILOT_RUN to avoid mixing outputs')
    manifest = DATA / 'manifest.json'
    require(sha(manifest) == MANIFEST_SHA, 'Unexpected V1.1 manifest')
    spec = json.loads(manifest.read_bytes())
    require(spec['config_name'] == CONFIG, 'config')
    counts, ids, pool, hashes = Counter(), set(), [], {}
    for shard in range(4):
        key = f'data/{CONFIG}/train-{shard:05}.parquet'
        path = DATA / CONFIG / key.split('/')[-1]
        hashes[key] = sha(path)
        require(hashes[key] == spec['files'][key]['sha256'], 'Shard checksum ' + key)
        dataset = pq.ParquetFile(path)
        require(dataset.metadata.num_rows == spec['files'][key]['rows'], 'Shard count')
        for batch in dataset.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                require(row['source_split'] == 'train' and row['id'] not in ids, 'split/duplicate')
                ids.add(row['id'])
                if row['question_language'] != 'en' or row['question_type'] != 'bridge':
                    continue
                require(row['answer_language'] == 'en', 'Unexpected answer language')
                roles, reason = infer(row)
                counts[reason] += 1
                if roles:
                    pool.append((row, roles))
    require(len(ids) == 15661, 'Incomplete train split')
    pool.sort(key=lambda t: digest(f"{SEED}/{t[0]['id']}"))
    chosen, labels = [], {}
    for status, n in SIZES.items():
        group = [(r, g) for r, g in pool if r['status'] == status][:n]
        require(len(group) == n, status)
        for r, g in group:
            chosen.append(public(r))
            labels[r['id']] = dict(**g, answer=r['answer'], status=status, flags=r['structural_flags'],
                support=sorted({f"{f['paragraph_id']}.{f['sentence_index']}" for f in r['supporting_facts']}),
                record_sha256=r['record_sha256'])
    chosen.sort(key=lambda x: digest(f"order/{SEED}/{x['id']}"))
    save('labels.json', labels)
    save('sample.json', chosen)
    audit = dict(config=CONFIG, revision=REV, split='train', total=len(ids), en_bridge=sum(counts.values()),
        eligibility=counts, eligible_by_status=Counter(x['status'] for x,_ in pool),
        sample_by_status=SIZES, seed=SEED, hashes=hashes, sample_sha=sha(RUN/'sample.json'),
        labels_sha=sha(RUN/'labels.json'), python=sys.version, pyarrow=pyarrow.__version__)
    save('audit.json', audit)
    print(audit)


if __name__ == '__main__':
    main()
