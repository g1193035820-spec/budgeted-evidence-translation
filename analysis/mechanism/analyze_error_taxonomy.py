"""Fine-grained cross-scale error taxonomy for val24 predictions (pure Python, CPU-only).

Decomposes all 960 val24 predictions across readers and key policies into mutually exclusive
outcome / failure categories:
  1. correct:            Ans F1 >= 0.80
  2. partial:            0 < Ans F1 < 0.80 (span boundary / alias / partial match)
  3. parse_fail:         Ans F1 == 0 and JSON parse failed
  4. empty_or_refusal:   Ans F1 == 0, parse_ok, empty or unknown/refusal answer
  5. script_drift:       Ans F1 == 0, parse_ok, non-Latin question & Latin-only prediction
  6. bridge_confusion:   Ans F1 == 0, parse_ok, not drift, prediction appears in bridge doc
                         (original or translated) and NOT in answer doc
  7. wrong_entity_other: Ans F1 == 0, parse_ok, remaining wrong answers (split into
                         in_answer_doc / in_distractor_doc / out_of_context)

Usage:
  PILOT_RUN=val24 python -B -X utf8 -m analysis.mechanism.analyze_error_taxonomy
"""
import json
import re
import unicodedata
from collections import Counter

from src.common.common import RUN, load
from src.evaluation.evaluate_v3 import score_answer_ml
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT, script_stats

MODELS = ['qwen15b', 'qwen3b_4bit', 'qwen7b_4bit', 'mistral7b_4bit']
POLICIES = ['none', 'all_en', 'all_q', 'oracle_answer_en', 'oracle_answer_q', 'oracle_both_q', 'pred_ra_alloc']

REFUSAL_RE = re.compile(
    r'^(unknown|none|n/a|na|null|not mentioned|not provided|not specified|no answer|'
    r'cannot be determined|insufficient information|无法确定|未知|没有提到|不确定|無|无)$',
    re.IGNORECASE,
)


def norm_simple(s):
    s = unicodedata.normalize('NFKC', s or '').casefold().strip()
    s = re.sub(r'\s+', ' ', s)
    return s


def build_para_texts(sample):
    # A policy only gets credit for matching a string it actually received.
    return (load('mt.json'), load('mt_q.json'))


def visible_texts(row, rec, banks):
    from src.allocation.policies import build_context
    en, local = banks
    q = row['id']
    bank = en[q] if rec['channel']=='en' else local[q]
    selected = set(rec['selected_pids'])
    # The policies in POLICIES all select entire paragraphs.
    units = {k for k in bank if k.split('.')[0] in selected}
    if len(units)!=rec['n_units']:
        raise ValueError('Expected paragraph-level replacements')
    result = {}
    for paragraph in row['candidates']:
        rendered = build_context({'candidates':[paragraph]},bank,units)
        parts = [line.partition('] ')[2] for line in rendered.splitlines()]
        result[paragraph['paragraph_id']] = norm_simple(' '.join(parts))
    return result


def analyze_model(model, sample, labels, para_texts):
    pred_dir = RUN / f'preds_v3_{model}'
    if not pred_dir.is_dir():
        return None
    res = {}
    for pol in POLICIES:
        fp = pred_dir / f'{pol}.json'
        if not fp.is_file():
            continue
        recs = json.loads(fp.read_bytes())['records']
        counts = Counter()
        wrong_sub = Counter()
        n = 0
        for row in sample:
            rid = row['id']
            rec = recs.get(rid)
            if rec is None:
                continue
            n += 1
            lab = labels[rid]
            qlang = lab['question_language']
            gold = lab['answer']
            pred = (rec.get('pred_answer') or '').strip()
            parse_ok = bool(rec.get('parse_ok', True))
            _, f1, _, _ = score_answer_ml(pred, gold, qlang)

            if f1 >= 0.80:
                counts['correct'] += 1
                continue
            if f1 > 0.0:
                counts['partial'] += 1
                continue
            if not parse_ok:
                counts['parse_fail'] += 1
                continue
            pnorm = norm_simple(pred)
            if not pnorm or REFUSAL_RE.match(pnorm):
                counts['empty_or_refusal'] += 1
                continue

            if qlang in EXP_SCRIPT:
                sm, lat = script_stats(pred, qlang)
                if lat == 1.0:
                    counts['script_drift'] += 1
                    continue

            pmap = visible_texts(row,rec,para_texts)
            ans_pid = lab.get('answer_doc', '')
            brg_pid = lab.get('bridge_doc', '')
            ans_text = pmap.get(ans_pid, '')
            brg_text = pmap.get(brg_pid, '')
            other_text = ' '.join(t for pid, t in pmap.items() if pid not in (ans_pid, brg_pid))

            in_ans = (len(pnorm) >= 2) and (pnorm in ans_text)
            in_brg = (len(pnorm) >= 2) and (pnorm in brg_text)
            if in_brg and not in_ans:
                counts['bridge_confusion'] += 1
            else:
                counts['wrong_entity_other'] += 1
                if in_ans:
                    wrong_sub['in_answer_doc'] += 1
                elif len(pnorm) >= 2 and pnorm in other_text:
                    wrong_sub['in_distractor_doc'] += 1
                else:
                    wrong_sub['out_of_context'] += 1

        pcts = {k: round(100.0 * counts[k] / max(n, 1), 2) for k in [
            'correct', 'partial', 'parse_fail', 'empty_or_refusal',
            'script_drift', 'bridge_confusion', 'wrong_entity_other'
        ]}
        res[pol] = {
            'n': n,
            'counts': dict(counts),
            'pcts': pcts,
            'wrong_sub_pcts': {k: round(100.0 * wrong_sub[k] / max(n, 1), 2) for k in [
                'in_answer_doc', 'in_distractor_doc', 'out_of_context'
            ]},
        }
    return res


def main():
    sample = load('sample.json')
    labels = load('labels.json')
    para_texts = build_para_texts(sample)

    out = {'run': RUN.name, 'n_items': len(sample), 'models': {}}
    lines = [
        f'# Cross-Scale Error Taxonomy Report (`{RUN.name}`, n={len(sample)})',
        '',
        'Mutually exclusive breakdown (% of all 960 items; substring matched against the text visible under each policy):',
        '- **Correct**: Ans F1 >= 0.80',
        '- **Partial**: 0 < Ans F1 < 0.80 (span boundary / alias / partial match)',
        '- **ParseFail**: F1 = 0 and JSON parse failed',
        '- **Empty/Ref**: F1 = 0, parse ok, empty/unknown',
        '- **ScriptDrift**: F1 = 0, parse ok, non-Latin question with Latin-only prediction',
        '- **BridgeConf**: F1 = 0, parse ok, not drift, span copied from bridge doc (not answer doc)',
        '- **WrongOther**: remaining F1 = 0 errors (AnsDoc wrong span / Distractor doc / Out-of-context)',
        '',
    ]

    for model in MODELS:
        res = analyze_model(model, sample, labels, para_texts)
        if not res:
            continue
        out['models'][model] = res
        lines.append(f'## {model}')
        lines.append('')
        lines.append('| Policy | Correct | Partial | ParseFail | Empty/Ref | ScriptDrift | BridgeConf | WrongOther (AnsDoc/Dist/OOC) |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
        for pol in POLICIES:
            if pol not in res:
                continue
            p = res[pol]['pcts']
            ws = res[pol]['wrong_sub_pcts']
            lines.append(
                f"| `{pol}` | {p['correct']:.1f}% | {p['partial']:.1f}% | {p['parse_fail']:.1f}% | "
                f"{p['empty_or_refusal']:.1f}% | **{p['script_drift']:.1f}%** | {p['bridge_confusion']:.1f}% | "
                f"{p['wrong_entity_other']:.1f}% ({ws['in_answer_doc']:.1f}/{ws['in_distractor_doc']:.1f}/{ws['out_of_context']:.1f}) |"
            )
        lines.append('')

    (RUN / 'error_taxonomy.json').write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
    (RUN / 'ERROR_TAXONOMY_REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
