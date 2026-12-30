"""Produce the six manuscript tables and conditional counts from paired records."""
import csv
from statistics import mean

from analysis.submission import MODELS, OUT, VAL, equal_input, read, write
from src.common.common import require

LABELS = ('Q1.5', 'Q3', 'Q7', 'M7')


def paired_counts(scores, ids):
    groups = {name: dict(n=0, support_up=0, support_tied=0, support_down=0)
              for name in ('improved', 'not_improved')}
    tied = 0
    for q in ids:
        local, english = scores['all_q'][q], scores['all_en'][q]
        name = 'improved' if local['ans_f1'] > english['ans_f1'] else 'not_improved'
        group = groups[name]
        group['n'] += 1
        group['support_up'] += local['sup_f1'] > english['sup_f1']
        group['support_tied'] += local['sup_f1'] == english['sup_f1']
        group['support_down'] += local['sup_f1'] < english['sup_f1']
        tied += local['ans_f1'] == english['ans_f1']
    for group in groups.values():
        n = group['n']
        group['support_up_pct'] = 100 * group['support_up'] / n if n else None

    improved = groups['improved']
    n = improved['n']
    return dict(improved=n, tied=tied, worse=len(ids)-n-tied,
                support_up=improved['support_up'], support_tied=improved['support_tied'],
                support_down=improved['support_down'],
                unchanged_or_lower_pct=100*(n-improved['support_up'])/n if n else None,
                support_by_answer_change=groups)


def table(number, rows):
    path = OUT / 'tables' / f'table{number}.csv'
    path.parent.mkdir(exist_ok=True)
    with path.open('w', newline='', encoding='utf-8-sig') as handle:
        csv.writer(handle).writerows(rows)


def point(value):
    return f'{value:.2f}'


def difference(value):
    return f'{value:+.2f}'.replace('-', '−')


def main():
    evidence = read(OUT / 'evidence.json')
    report_path = OUT / 'confirmatory.json'
    if not report_path.is_file():
        report_path = OUT / 'confirmatory_interim.json'
    report = read(report_path)
    audit = read(OUT / 'research_audit.json')['models']
    cold = read(OUT / 'cold_frontier.json')['models']
    rows = read(VAL / 'sample.json')
    subsets = {'all': [r['id'] for r in rows], 'equal': [r['id'] for r in rows if equal_input(r)]}
    require(len(subsets['equal']) == 410, 'Unexpected equal-source sample')
    chinese = [r['id'] for r in rows if r['question_language'] == 'zh']
    summary = {}
    alignment = [['阅读器', '英译答案', '本语答案', '答案差', '支持句差', '完整引用差', '联合差']]
    changes = [['阅读器', '答案 F1 分组', '题数', '支持句提高', '支持句持平', '支持句下降', '支持句提高率']]
    budgets = [['阅读器', '短段优先', '离线分配', '流式回放', '去角色权重']]
    for label, model in zip(LABELS, MODELS):
        scores = read(VAL / f'per_item_eval_v3_{model}.json')
        counts = {name: paired_counts(scores, ids) for name, ids in subsets.items()}
        counts['zh'] = {p: 100*mean(scores[p][q]['ans_f1'] for q in chinese)
                        for p in ('none', 'all_q', 'all_en', 'oracle_answer_q', 'oracle_answer_en')}
        summary[model] = counts
        groups = counts['all']['support_by_answer_change']
        for key, group_label in [('improved', '答案提高'), ('not_improved', '答案未提高')]:
            group = groups[key]
            rate = group['support_up_pct']
            changes.append([label, group_label, group['n'], group['support_up'], group['support_tied'],
                            group['support_down'], point(rate)+'%' if rate is not None else '—'])
        metrics = report['models'][model]['metrics']
        local, english = metrics['all_q'], metrics['all_en']
        alignment.append([label, point(english['ans_f1']), point(local['ans_f1']),
                          *[difference(local[k]-english[k]) for k in ('ans_f1','sup_f1','full_chain','joint_f1')]])
        short = evidence[model]['replay']['self_para_q']['100']['short']
        budgets.append([label, point(short['f1']),
                        *[point(cold[model][k]['100']['f1']) for k in ('offline','online','no_roles')]])
    table(1, alignment)
    table(2, changes)
    scope = [['翻译范围', '源词元/题', *LABELS]]
    primary = evidence[MODELS[0]]['metrics']
    for policy, label in [('none','原文'), ('oracle_answer_sent_q','答案段支持句'),
                          ('oracle_answer_q','答案整段'), ('oracle_both_q','两个支持段'), ('all_q','全部候选')]:
        scope.append([label, point(primary[policy]['cold']),
                      *[point(evidence[m]['metrics'][policy]['ans_f1']) for m in MODELS]])
    table(3, scope)
    costs = [['策略','呈现译量','完整费用','答案 F1','支持句 F1']]
    for policy, label in [('none','原文'), ('pred_script_top2_q','静态双段'), ('pred_ent_script_2hop_q','实体两跳'),
                          ('pred_ra_alloc','完整 RALA'), ('native','原文路由'), ('self_para_q','首遍引用选段'), ('all_q','全译至问题语言')]:
        costs.append([label, *[point(primary[policy][k]) for k in ('mt_src_tokens','cold','ans_f1','sup_f1')]])
    table(4, costs)
    table(5, budgets)
    visibility = [['可见条件','题数',*LABELS]]
    for group, label in [('local_only','仅本语'), ('en_only','仅英语'), ('both','两者均有'), ('neither','两者均无')]:
        data = [audit[m]['surface'][group] for m in MODELS]
        visibility.append([label, data[0]['n'], *[difference(cell['delta']) for cell in data]])
    table(6, visibility)
    write(OUT / 'paired_changes.json', summary)


if __name__ == '__main__':
    main()
