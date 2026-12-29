"""Audit original English vs presented sentence indices on the frozen rows."""
from analysis.submission import read, write, VAL, ROOT, OUT, MODELS, test
from src.common.common import require


def collect(labels):
    import pyarrow.parquet as pq
    info = {}
    for shard in sorted((ROOT/'data/xhotpotqa_v1_1_audited').glob('validation*.parquet')):
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=64):
            for r in batch.to_pylist():
                q = r['id']
                if q not in labels:
                    continue
                require(q not in info and r['record_sha256']==labels[q]['record_sha256'],'Invalid source')
                info[q] = [p['paragraph_id'] for p in r['candidates'] if len(p['source_sentences'])!=len(p['sentences'])]
    require(info.keys()==labels.keys(),'Need all validation shards')
    write(OUT/'sentence_mismatch.json',info)
    return info


def main():
    labels = read(VAL/'labels.json')
    info = collect(labels) if any((ROOT/'data/xhotpotqa_v1_1_audited').glob('validation*.parquet')) else read(ROOT / 'data/sentence_mismatch.json')
    require(info.keys()==labels.keys(),'Alignment index incomplete')
    bad = [q for q,v in info.items() if v]
    gold = [q for q in bad if {labels[q]['answer_doc'],labels[q]['bridge_doc']} & set(info[q])]
    result = dict(paragraphs=sum(map(len,info.values())),questions=len(bad),support_questions=len(gold),models={})
    for m in MODELS:
        per = read(VAL/('per_item_eval_v3_'+m+'.json'))
        selected = [r['id'] for r in read(VAL/'sample.json') if not info[r['id']]]
        result['models'][m] = {metric:test([per['all_q'][q][metric]-per['all_en'][q][metric] for q in selected])
                                for metric in ('ans_f1','sup_f1')}
    write(OUT/'alignment_check.json',result)
    print(len(bad),len(gold),[r['ans_f1']['delta'] for r in result['models'].values()])


if __name__=='__main__':
    main()
