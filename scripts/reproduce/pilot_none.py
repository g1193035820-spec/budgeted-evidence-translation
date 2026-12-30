"""Calibrate the English pilot on the two readers missing frozen first passes."""
import argparse
import math
import os
from time import perf_counter

from analysis.submission import VAL, read, write
from src.common.common import ROOT, RUN, require, sha


PILOT = ROOT / 'runs' / 'pilot01'
MODELS = ('qwen3b_4bit', 'mistral7b_4bit')


def check_record(record):
    numeric = ('ans_mean_entropy', 'ans_mean_nll', 'qa_ms', 'prompt_tokens', 'qa_out_tokens')
    require(all(math.isfinite(record[key]) for key in numeric), 'Nonfinite pilot value')
    require(record['prompt_tokens'] > 0 and record['qa_out_tokens'] > 0, 'Empty generation')
    require(isinstance(record['parse_ok'], bool) and isinstance(record['non_ascii_ans'], bool),
            'Invalid pilot flags')
    require('pred_answer' in record and 'pred_support' in record, 'Missing prediction')


def pilot_none(model):
    sample = PILOT / 'sample.json'
    pilot = read(sample)
    ids = {row['id'] for row in pilot}
    require(len(pilot) == len(ids) == 48, 'Unexpected pilot size')
    require(not ids.intersection(read(VAL / 'labels.json')), 'Pilot overlaps validation')
    require(RUN == PILOT, 'Set PILOT_RUN=pilot01')
    output = ROOT / 'runs' / 'extension' / model
    output.mkdir(parents=True, exist_ok=True)
    final = output / 'pilot_none.json'
    checkpoint = output / 'pilot_checkpoint.json'
    identity = dict(policy='none', model=model, sample_sha=sha(sample))
    records = {}
    if final.exists() or checkpoint.exists():
        saved = read(final if final.exists() else checkpoint)
        require(all(saved[k] == v for k, v in identity.items()), 'Different pilot checkpoint')
        records = saved['records']
        require(records.keys() <= ids and saved['n'] == len(records), 'Bad pilot checkpoint')
        for record in records.values():
            check_record(record)
    if final.exists():
        require(records.keys() == ids, 'Final pilot incomplete')
        print('CHECKED', model, len(records), flush=True)
        return

    from src.inference.answer_v3 import (
        build_context, build_prompt_text, open_reader_v3, run_one_qa_v3, valid_sentence_ids,
    )
    from src.common.models import torch

    require(torch.cuda.is_available(), 'CUDA unavailable')
    print('PILOT START', model, 'pid', os.getpid(), 'resume', len(records), flush=True)
    tok, reader, _ = open_reader_v3(model)
    started = perf_counter()
    initial = len(records)
    for original in pilot:
        qid = original['id']
        if qid in records:
            continue
        row = dict(original, question_language='en', answer_language='en')
        context = build_context(row, {}, set())
        prompt = build_prompt_text(tok, row, context)
        record = run_one_qa_v3(tok, reader, prompt, valid_sentence_ids(row))
        check_record(record)
        records[qid] = record
        write(checkpoint, dict(**identity, n=len(records), records=records))
        elapsed = perf_counter() - started
        mean = elapsed / (len(records) - initial)
        print(f'PILOT {model} {len(records)}/48 {elapsed:.1f}s mean={mean:.2f}s '
              f'prompt={record["prompt_tokens"]} out={record["qa_out_tokens"]} '
              f'parsed={record["parse_ok"]} GPU={torch.cuda.max_memory_allocated()/2**20:.0f}MiB',
              flush=True)
    require(records.keys() == ids, 'Pilot incomplete')
    write(final, dict(**identity, n=48, records=records))
    require(read(final)['records'] == records, 'Pilot final write failed')
    print('PILOT COMPLETE', model, sha(final), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=MODELS, required=True)
    pilot_none(parser.parse_args().model)
