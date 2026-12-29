"""Freeze V3 multilingual samples (val24 from validation split; train24 from train split).

Usage:
  PILOT_RUN=val24   python -B -X utf8 -m src.data.prepare_v3 --split validation --n-per-lang 40
  PILOT_RUN=train24 python -B -X utf8 -m src.data.prepare_v3 --split train --n-per-lang 40 --exclude-en

The validation shards are verified against data/manifest.json SHA-256 before any use.
Labels are written to labels.json separately from the model-visible sample.json.
"""
import argparse
from collections import Counter, defaultdict
import json
import sys
from src.common.common import CONFIG, DATA, MANIFEST_SHA, REV, ROOT, RUN, SEED, digest, require, save, sha
from src.data.prepare import infer, public

SHARDS = {'train': range(4), 'validation': range(2)}
TAG = {'validation': 'val24', 'train': 'train24'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['train', 'validation'], required=True)
    parser.add_argument('--n-per-lang', type=int, default=40)
    parser.add_argument('--exclude-en', action='store_true', help='Exclude English-question rows (for train24)')
    args = parser.parse_args()

    require(RUN.name != 'pilot01' and RUN.name != 'dev338', 'Use a fresh PILOT_RUN (val24 / train24)')
    require(not (RUN / 'sample.json').exists(), f'{RUN / "sample.json"} already exists')

    manifest = DATA / 'manifest.json'
    require(sha(manifest) == MANIFEST_SHA, 'Unexpected V1.1 manifest')
    spec = json.loads(manifest.read_bytes())
    require(spec['config_name'] == CONFIG, 'config')

    import pyarrow
    import pyarrow.parquet as pq

    split = args.split
    counts, ids, pool, hashes = Counter(), set(), [], {}
    for shard in SHARDS[split]:
        key = f'data/{CONFIG}/{split}-{shard:05d}.parquet'
        path = DATA / CONFIG / key.split('/')[-1]
        hashes[key] = sha(path)
        require(hashes[key] == spec['files'][key]['sha256'], 'Shard checksum ' + key)
        dataset = pq.ParquetFile(path)
        require(dataset.metadata.num_rows == spec['files'][key]['rows'], 'Shard count')
        for batch in dataset.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                require(row['source_split'] == split and row['id'] not in ids, 'split/duplicate')
                ids.add(row['id'])
                if row['question_type'] != 'bridge':
                    continue
                if args.exclude_en and row['question_language'] == 'en':
                    continue
                if row['answer_language'] != row['question_language']:
                    counts['answer_lang_mismatch'] += 1
                    continue
                roles, reason = infer(row)
                counts[reason] += 1
                if roles:
                    pool.append((row, roles))
    expected_rows = sum(
        spec['files'][f'data/{CONFIG}/{split}-{s:05d}.parquet']['rows'] for s in SHARDS[split]
    )
    require(len(ids) == expected_rows, f'Incomplete split: {len(ids)} vs {expected_rows}')

    by_lang = defaultdict(list)
    for row, roles in pool:
        by_lang[row['question_language']].append((row, roles))
    tag = TAG[split]
    chosen, labels = [], {}
    sample_counts = {}
    for lang in sorted(by_lang):
        group = sorted(by_lang[lang], key=lambda t: digest(f'{tag}/{SEED}/{t[0]["id"]}'))
        take = group[: args.n_per_lang]
        require(len(take) == args.n_per_lang, f'Not enough eligible rows for {lang}: {len(group)}')
        sample_counts[lang] = len(take)
        for r, g in take:
            item = public(r)
            item['question_language'] = r['question_language']
            item['answer_language'] = r['answer_language']
            chosen.append(item)
            labels[r['id']] = dict(
                **g,
                answer=r['answer'],
                question_language=r['question_language'],
                answer_language=r['answer_language'],
                question_language_name=r['question_language_name'],
                status=r['status'],
                flags=r['structural_flags'],
                support=sorted({f"{f['paragraph_id']}.{f['sentence_index']}" for f in r['supporting_facts']}),
                record_sha256=r['record_sha256'],
            )
    chosen.sort(key=lambda x: digest(f"order/{SEED}/{x['id']}"))
    save('labels.json', labels)
    save('sample.json', chosen)

    audit = dict(
        config=CONFIG,
        revision=REV,
        split=split,
        total_rows=len(ids),
        bridge_rows=sum(counts.values()),
        eligibility=dict(counts),
        eligible_total=len(pool),
        eligible_by_language=dict(Counter(r['question_language'] for r, _ in pool)),
        sample_by_language=sample_counts,
        sample_by_status=dict(Counter(v['status'] for v in labels.values())),
        n_sample=len(chosen),
        seed=SEED,
        hashes=hashes,
        sample_sha=sha(RUN / 'sample.json'),
        labels_sha=sha(RUN / 'labels.json'),
        python=sys.version,
        pyarrow=pyarrow.__version__,
    )
    save('audit.json', audit)
    print(json.dumps({k: v for k, v in audit.items() if k not in ('hashes', 'eligible_by_language')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
