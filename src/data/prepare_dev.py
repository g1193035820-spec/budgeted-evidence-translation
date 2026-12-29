"""Freeze the remaining 338 eligible TRAIN items (strictly disjoint from pilot01) into runs/dev338.

Validation split (7,405 rows) is NEVER downloaded or touched.
"""
from collections import Counter
import json
import sys
from src.common.common import (CONFIG, DATA, MANIFEST_SHA, REV, ROOT, RUN, SEED, digest, require, save, sha)
from src.data.prepare import infer, public


def main():
    import pyarrow
    import pyarrow.parquet as pq

    require(RUN.name != 'pilot01', 'Set PILOT_RUN=dev338 (do not overwrite pilot01)')
    require(not (RUN / 'sample.json').exists(), f'{RUN / "sample.json"} already exists')

    pilot_sample_path = ROOT / 'runs' / 'pilot01' / 'sample.json'
    require(pilot_sample_path.is_file(), 'Missing runs/pilot01/sample.json')
    pilot_rows = json.loads(pilot_sample_path.read_bytes())
    pilot_ids = {r['id'] for r in pilot_rows}
    require(len(pilot_ids) == 48, f'Expected 48 pilot01 ids, got {len(pilot_ids)}')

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
    require(len(pool) == 386, f'Expected 386 eligible train items, got {len(pool)}')

    remaining = [(r, g) for r, g in pool if r['id'] not in pilot_ids]
    require(len(remaining) == 338, f'Expected 338 remaining eligible items, got {len(remaining)}')
    require(not ({r['id'] for r, _ in remaining} & pilot_ids), 'Overlap with pilot01!')

    chosen, labels = [], {}
    for r, g in remaining:
        chosen.append(public(r))
        labels[r['id']] = dict(
            **g,
            answer=r['answer'],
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
        split='train',
        subset='remaining_after_pilot01',
        disjoint_from='pilot01',
        pilot01_sample_sha=sha(pilot_sample_path),
        total=len(ids),
        en_bridge=sum(counts.values()),
        eligibility=dict(counts),
        eligible_by_status=dict(Counter(x['status'] for x, _ in pool)),
        sample_by_status=dict(Counter(v['status'] for v in labels.values())),
        seed=SEED,
        hashes=hashes,
        sample_sha=sha(RUN / 'sample.json'),
        labels_sha=sha(RUN / 'labels.json'),
        python=sys.version,
        pyarrow=pyarrow.__version__,
    )
    save('audit.json', audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
