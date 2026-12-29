"""Build submission tables from frozen records. No inference or network required."""
import csv
import json
from statistics import mean
import numpy as np
from src.common.common import ROOT, RESULTS, sha
from src.allocation.accounting import marginal_probe, extra_router_ms, include_first_pass
from src.evaluation.evaluate_v3 import score_item_v3, _paired_test_fast, holm, quantile, uncert_score
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT, script_stats

VAL = ROOT / 'runs/val24'
OUT = RESULTS
MODELS = ('qwen15b', 'qwen3b_4bit', 'qwen7b_4bit', 'mistral7b_4bit')
POLICIES = ('none','all_en','all_q','oracle_answer_en','oracle_answer_q','oracle_bridge_en',
            'oracle_bridge_q','oracle_both_en','oracle_both_q','oracle_answer_sent_q','pred_ent_script_2hop_q','pred_ra_alloc',
            'pred_ra_sent_q','self_para_q','q_en')
BUDGETS = (30,50,75,100,150,200,250,300,500)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def test(diffs):
    result = _paired_test_fast(diffs, np.zeros(len(diffs)))
    return dict(n=len(diffs), delta=round(100*mean(diffs), 4),
                ci=[round(100*v, 3) for v in result['ci95']], p=result['p_perm'])


def metrics(items):
    return {key: round(mean(row[key] for row in items)*factor, 5) for key, factor in
            [('ans_f1',100), ('ans_em',100), ('joint_f1',100), ('sup_f1',100),
             ('parse_ok',100), ('mt_src_tokens',1), ('cold',1), ('component_ms',1)]}


def records(model, ids, roles, banks, sentences, labels):
    folder = VAL / ('preds_v3_' + model)
    pe = read(VAL / ('per_item_eval_v3_' + model + '.json'))
    meta = read(VAL / ('eval_v3_summary_' + model + '.json'))['policy_meta']
    verified = 0
    expected = {name for name, entry in meta.items() if entry.get('pred_sha') and not name.startswith('luar_')}
    assert {f.stem for f in folder.glob('*.json')} == expected, model
    for file in folder.glob('*.json'):
        assert sha(file) == meta[file.stem]['pred_sha'], file
        raw = read(file)['records']
        assert raw.keys() == labels.keys(), file
        for q, rec in raw.items():
            score = score_item_v3(rec, labels[q], labels[q]['question_language'])
            assert abs(score['ans_f1']-pe[file.stem][q]['ans_f1']) < 1e-6, (q, file)
            assert abs(score['sup_f1']-pe[file.stem][q]['sup_f1']) < 1e-6, (q, file)
        verified += len(raw)
    pols = list(POLICIES)
    if model == 'qwen15b':
        pols += ['pred_script_top2','pred_script_top2_q','native']
    evaluations = {}
    first = read(folder / 'none.json')['records']
    cal = read(ROOT/'runs/calib48'/folder.name/'none.json')['records']
    threshold = quantile([uncert_score(v) for v in cal.values()], .5)
    flags = []
    for q in ids:
        lang = labels[q]['question_language']
        match = script_stats(first[q]['pred_answer'],lang)[0] if lang in EXP_SCRIPT else 1
        flags.append(dict(drift=int(match == 0), cascade=int(match != 1),
                          uncertainty=uncert_score(first[q]), gate=uncert_score(first[q]) >= threshold))
    for policy in pols:
        path = VAL/'supplement/native_qwen15b.json' if policy == 'native' else folder/(policy+'.json')
        obj = read(path)
        if policy == 'native':
            choices = read(VAL/'supplement/native_choices.json')
            assert all(choices[q]['pids'] == obj['records'][q]['selected_pids'] for q in ids)
            assert obj['sample_sha'] == sha(VAL/'sample.json')
            assert obj['mt_q_sha'] == sha(VAL/'mt_q.json')
        preds = obj['records']
        assert preds.keys() == labels.keys()
        rows = []
        for q in ids:
            rec = preds[q]
            if policy == 'self_para_q':
                rec = include_first_pass(first[q], rec)
            score = score_item_v3(rec, labels[q], labels[q]['question_language'])
            if policy == 'pred_ra_sent_q':
                units = set(sentences[q]['top2'])
            else:
                units = {u for u in banks[q] if u.split('.')[0] in rec['selected_pids']}
            cost, ms = marginal_probe(policy, roles[q], banks[q], units, rec['channel'])
            score['cold'] = score['mt_src_tokens']+cost
            timing = rec['total_ms']
            if 'probe_ms' not in rec:
                timing += ms + extra_router_ms(policy, roles[q])
            if policy == 'self_para_q' and not first[q]['pred_support'] and not rec['router_ms']:
                timing += roles[q]['e5_ms_static']
            score['component_ms'] = timing
            rows.append(score)
        evaluations[policy] = rows
    for gate, fallback in [('cascade','pred_ra_alloc'),('cascade','self_para_q'),('gate','all_q'),
                           ('gate','pred_script_top2'),('gate','pred_script_top2_q')]:
        if fallback not in evaluations:
            continue
        derived = []
        for i, q in enumerate(ids):
            if flags[i][gate]:
                item = evaluations[fallback][i].copy()
                if fallback != 'self_para_q':
                    item['component_ms'] += first[q]['qa_ms']
            else:
                item = evaluations['none'][i]
            derived.append(item)
        evaluations[gate+'_'+fallback] = derived
    return evaluations, flags, verified


def equal_input(row):
    lang = row['question_language']
    return lang != 'en' and all(c['language_code'] not in ('en',lang) for c in row['candidates'])


def subset_results(model,ids,labels,rows,evals):
    def vector(pol):
        return np.array([x['ans_f1'] for x in evals[pol]])
    diff = vector('all_q') - vector('all_en')
    gold = vector('oracle_answer_q') - vector('oracle_answer_en')
    interaction = gold - (vector('oracle_bridge_q') - vector('oracle_bridge_en'))
    langs = np.array([labels[q]['question_language'] for q in ids])
    non_en = langs != 'en'
    clean = [i for i, q in enumerate(ids) if labels[q]['status']=='accepted'
             and len(rows[i]['candidates'])==10 and evals['all_q'][i]['parse_ok'] and evals['all_en'][i]['parse_ok']]
    by_lang = {lang:float(np.mean(diff[langs==lang])) for lang in sorted(set(langs)-{'en'})}
    tests = dict(alignment=test(diff), non_en=test(diff[non_en]), accepted_parse10=test(diff[clean]),
                 language=test(list(by_lang.values())), target_role=test(interaction[non_en]),
                 gold_target=test(gold[non_en]), rala_heur=test(vector('pred_ra_alloc')-vector('pred_ent_script_2hop_q')),
                 rala_none=test(vector('pred_ra_alloc')-vector('none')),
                 rala_all=test(vector('pred_ra_alloc')-vector('all_q')),
                 complete10=test(diff[[i for i,row in enumerate(rows) if len(row['candidates'])==10]]))
    same_inputs = np.array([equal_input(row) for row in rows])
    latin = np.array([lang not in EXP_SCRIPT for lang in langs])
    assert all(a['cold']==b['cold'] for i,(a,b) in enumerate(zip(evals['all_en'],evals['all_q'])) if same_inputs[i])
    tests['equal_input'] = test(diff[same_inputs])
    tests['gold_both'] = test((vector('oracle_both_q') - vector('oracle_both_en'))[non_en])
    tests['latin'] = test(diff[latin & non_en])
    tests['nonlatin'] = test(diff[~latin])
    tests['accepted'] = test(diff[[labels[q]['status']=='accepted' for q in ids]])
    tests['self_none'] = test(vector('self_para_q') - vector('none'))
    for metric in ('sup_f1','ans_em','joint_f1'):
        tests[metric] = test([a[metric]-b[metric] for a,b in zip(evals['all_q'],evals['all_en'])])
    if 'native' in evals:
        for a,b in [('native','none'),('native','pred_ra_alloc'),('native','pred_ent_script_2hop_q'),
                    ('gate_pred_script_top2_q','none'),('gate_pred_script_top2','none'),
                    ('gate_pred_script_top2_q','gate_pred_script_top2')]:
            tests[a+'_vs_'+b] = test(vector(a)-vector(b))
    mirror=ROOT/'runs/mirror_enq'
    post=read(mirror/('posthoc_translation_'+model+'.json'))['policies']
    original=set(ids)
    nonoverlap=[q for q in post['all_q']['per_item_f1_post'] if q.split('__')[0] not in original]
    tests['mirror_no_overlap']=test([post['self_para_q']['per_item_f1_post'][q]-post['q_en']['per_item_f1_post'][q] for q in nonoverlap])
    mix=ROOT/'runs/hotpot_multi'
    lab=read(mix/'labels.json')
    def gold_scores(pol):
        raw=read(mix/('preds_v3_'+model)/(pol+'.json'))['records']
        return {q:score_item_v3(rec,lab[q],lab[q]['question_language'])['ans_f1'] for q,rec in raw.items()}
    a,b=gold_scores('oracle_answer_q'), gold_scores('oracle_answer_en')
    tests['multi_no_overlap']=test([a[q]-b[q] for q in a if q.split('__')[0] not in original])
    return tests,by_lang


def allocate(order, costs, budget):
    if budget < 0 or np.any(costs < 0):
        raise ValueError('Negative budget or source cost')
    remaining = len(order)*budget
    decision = np.zeros(len(order), dtype=bool)
    for i in order:
        if 0 < costs[i] <= remaining:
            decision[i] = True
            remaining -= costs[i]
    assert costs[decision].sum() <= len(order)*budget
    return decision


def matched_replay(ids, evals, flags):
    """Reserve only source tokens. All decisions precede the join to the QA scores."""
    rng = np.random.default_rng(20261219)
    random_orders = [rng.permutation(len(ids)) for _ in range(100)]
    base = np.array([x['ans_f1'] for x in evals['none']])
    output = {}
    for fallback in ('self_para_q','all_q','native','pred_script_top2_q','pred_script_top2'):
        if fallback not in evals:
            continue
        costs = np.array([x['cold'] for x in evals[fallback]], dtype=int)
        by_cost = sorted(range(len(ids)), key=lambda i:(costs[i],ids[i]))
        orders = {'short':by_cost, 'mismatch':sorted(by_cost,key=lambda i:-flags[i]['drift']),
                  'uncertain':sorted(by_cost,key=lambda i:-flags[i]['uncertainty'])}
        arm = {}
        for budget in BUDGETS:
            decisions = {name:allocate(order,costs,budget) for name,order in orders.items()}
            decisions['random'] = np.mean([allocate(order,costs,budget) for order in random_orders],axis=0)
            gain = np.array([x['ans_f1'] for x in evals[fallback]]) - base
            arm[budget] = {name:dict(cost=round(float(np.mean(take*costs)),3),
                                      f1=round(100*float(np.mean(base+take*gain)),4),
                                      rate=round(float(take.mean()),5)) for name,take in decisions.items()}
        output[fallback] = arm
    return output


def main():
    OUT.mkdir(exist_ok=True)
    rows,labels = read(VAL/'sample.json'), read(VAL/'labels.json')
    if not __debug__:
        raise RuntimeError('Validation requires assertions. Disable -O.')
    ids = [row['id'] for row in rows]
    assert len(set(ids)) == len(ids) == 960
    for split in ('train24','dev338','calib48'):
        assert not set(ids).intersection(x['id'] for x in read(ROOT/'runs'/split/'sample.json'))
    roles, banks, sentences = [read(VAL/(name+'.json')) for name in ('roles_v2','mt','pred_ra_sent_units')]
    hashes = {name+'_sha': sha(VAL/(name+'.json')) for name in ('sample','labels','mt','mt_q','qmt','roles_v2')}
    for model in MODELS:
        provenance = read(VAL / ('eval_v3_summary_' + model + '.json'))['provenance']
        assert all(provenance[key] == digest for key, digest in hashes.items()), model
    local_banks = read(VAL/'mt_q.json')
    for row in rows:
        if equal_input(row):
            q = row['id']
            en = {k: rec['src'] for k,rec in banks[q].items()}
            local = {k: rec['src'] for k,rec in local_banks[q].items()}
            assert en == local, q
    del local_banks
    output = {}
    for model in MODELS:
        evals,flags,count = records(model,ids,roles,banks,sentences,labels)
        tests,lang = subset_results(model,ids,labels,rows,evals)
        table = {p:metrics(entries) for p,entries in evals.items()}
        grid = matched_replay(ids,evals,flags)
        output[model] = dict(records_verified=count, metrics=table, tests=tests, language=lang, replay=grid)
        print(model,count,'ok',tests['alignment'],flush=True)
    for test_name in output[MODELS[1]]['tests']:
        adjusted = holm({m:out['tests'][test_name]['p'] for m,out in output.items()})
        for m in MODELS:
            output[m]['tests'][test_name]['p_holm_4readers'] = adjusted[m]
    for family in ('native_vs_', 'gate_'):
        primary = output[MODELS[0]]['tests']
        pvals = {k: row['p'] for k,row in primary.items() if k.startswith(family)}
        for key, value in holm(pvals).items():
            primary[key]['p_holm_primary'] = value
    write(OUT/'evidence.json',output)
    for name in ('metrics','tests','replay'):
        records_out = []
        for m, result in output.items():
            for policy, row in result[name].items():
                if name=='replay':
                    for budget, arms in row.items():
                        for method, values in arms.items():
                            records_out.append(dict(model=m,policy=policy,budget=budget,method=method,**values))
                else:
                    records_out.append(dict(model=m,policy=policy,**row))
        fields = list(dict.fromkeys(k for rec in records_out for k in rec))
        with (OUT/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as handle:
            writer=csv.DictWriter(handle,fieldnames=fields)
            writer.writeheader()
            writer.writerows(records_out)


if __name__ == '__main__':
    main()
