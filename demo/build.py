"""Build the standalone HTML replay from frozen predictions and CPU allocation results."""

import argparse
import json
from pathlib import Path

from analysis.submission import VAL, read
from demo.run import Experiment
from src.allocation.policies import para_unit_keys
from src.evaluation.evaluate_v3 import score_item_v3


DEMO_DIR = Path(__file__).resolve().parent
CASE_NUMBERS = (822, 245)  # One-based positions in the frozen validation set.
MAX_BUDGET = 300
STRATEGY_IDS = {
    '短段优先': 'short',
    '文字失配优先': 'mismatch',
    '不确定度优先': 'uncertain',
}


def case_data(experiment, number, translations):
    qid = experiment.ids[number - 1]
    row = experiment.questions[qid]
    label = experiment.labels[qid]
    bank = translations[qid]
    paragraphs = []
    paragraph_units = {}
    for candidate in row['candidates']:
        pid = candidate['paragraph_id']
        units = para_unit_keys(candidate, bank)
        paragraph_units[pid] = units
        translated = {unit: bank[unit]['text'] for unit in units}
        sentences = []
        for index, source in enumerate(candidate['sentences']):
            sid = f'{pid}.{index}'
            if source.strip():
                sentences.append(dict(id=sid, text=source.strip(), translation=translated.get(sid)))
        paragraphs.append(dict(
            id=pid, language=candidate['language_code'], title=(candidate.get('title') or '').strip(),
            translated_title=translated.get(f'{pid}.title'), sentences=sentences,
        ))

    modes = {}
    for name, records in (('original', experiment.first), ('selected', experiment.second),
                          ('full', experiment.full)):
        record = records[qid]
        selected = record['selected_pids']
        units = {unit for pid in selected for unit in paragraph_units[pid]}
        if sum(bank[unit]['src'] for unit in units) != record['mt_src_tokens']:
            raise ValueError(f'Case {number}, {name}: translation cost differs from the frozen record')
        scores = score_item_v3(record, label, row['question_language'])
        modes[name] = dict(
            answer=record['pred_answer'], answer_f1=round(100 * scores['ans_f1'], 4),
            support_f1=round(100 * scores['sup_f1'], 4), source_tokens=record['mt_src_tokens'],
            translated_paragraphs=[pid for pid in selected if paragraph_units[pid]],
            citations=record['pred_support'],
        )
    return dict(
        index=number, id=qid, question=row['question'], language=row['question_language'],
        reference_answer=label['answer'], reference_support=label['support'],
        paragraphs=paragraphs, modes=modes,
    )


def batch_data(experiment):
    size = len(experiment.ids)
    strategies = [dict(id=STRATEGY_IDS[label], label=label) for label in experiment.orders]
    budgets = []
    for cap in range(MAX_BUDGET + 1):
        rows = []
        for label, covered, used, score in experiment.batch(cap):
            if not 0 <= used <= size * cap:
                raise ValueError(f'{label} at budget {cap}: used {used} source tokens')
            rows.append(dict(covered=covered, used=used, answer_f1=round(score, 4)))
        budgets.append(rows)
    return dict(size=size, max_budget=MAX_BUDGET, strategies=strategies, budgets=budgets)


def render():
    web = DEMO_DIR / 'web'
    html = (web / 'index.html').read_text(encoding='utf-8')
    css = (web / 'styles.css').read_text(encoding='utf-8')
    script = (web / 'app.js').read_text(encoding='utf-8')

    experiment = Experiment()
    translations = read(VAL / 'mt_q.json')
    data = dict(
        case_order=CASE_NUMBERS,
        cases={str(number): case_data(experiment, number, translations) for number in CASE_NUMBERS},
        batch=batch_data(experiment),
    )
    # Keep dataset text from being recognized as HTML inside the raw-text script element.
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    payload = payload.replace('<', r'\u003c')
    for marker, content in (
        ('<!-- DEMO_STYLES -->', f'<style>\n{css.rstrip()}\n</style>'),
        ('<!-- DEMO_DATA -->', f'<script id="demo-data" type="application/json">{payload}</script>'),
        ('<!-- DEMO_SCRIPT -->', f'<script>\n{script.rstrip()}\n</script>'),
    ):
        if html.count(marker) != 1:
            raise ValueError(f'The HTML template must contain exactly one {marker}')
        html = html.replace(marker, content)
    return html.encode('utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Verify the HTML matches a fresh build')
    args = parser.parse_args()
    output = DEMO_DIR / '演示.html'
    content = render()
    if args.check:
        if not output.is_file() or output.read_bytes() != content:
            parser.exit(1, 'Demo is out of date. Run python -m demo.build.\n')
        print(f'Verified demo/{output.name}')
    else:
        output.write_bytes(content)
        print(f'Wrote demo/{output.name}')


if __name__ == '__main__':
    main()
