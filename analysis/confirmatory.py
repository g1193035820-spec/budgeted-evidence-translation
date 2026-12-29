"""Reconcile the preregistered comparisons against immutable and resumed records.

An interim run always retains the full family size and labels missing results.
Use --complete to require every planned comparison and extended control.
"""
import argparse
from collections import defaultdict
import numpy as np

from analysis.submission import VAL, OUT, MODELS, read, write, test
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT
from scripts.reproduce.replication18 import OUT as REP, POLICIES
from src.allocation.accounting import marginal_probe, include_first_pass, extra_router_ms
from src.common.common import ROOT, SEED, sha, require
from src.evaluation.evaluate_v3 import score_item_v3, quantile, uncert_score, synthesize_luar, holm

EXT = ROOT/'runs/extension'
PRIMARY = MODELS[0]
HYPOTHESES = {
    'H1': [('oracle_answer_en','oracle_bridge_en'), ('oracle_answer_en','random_tok_answer_en'),
           ('oracle_bridge_en','random_tok_bridge_en')],
    'H2': [('oracle_both_en','all_en'), ('oracle_both_en','oracle_both_plus_dist1_en'),
           ('oracle_both_en','oracle_both_plus_dist3_en'), ('all_minus_gold_en','none')],
    'H3': [('oracle_answer_q','oracle_answer_en'), ('oracle_both_q','oracle_both_en')],
    'H4': [('q_en','none'), ('q_en_oracle_answer_en','oracle_answer_en'),
           ('q_en_oracle_both_en','oracle_both_en')],
    'H5': [('oracle_answer_sent_en','none'), ('oracle_answer_sent_en','oracle_answer_en'),
           ('oracle_answer_title_en','none'), ('oracle_both_sents_en','oracle_both_en')],
}
SECONDARY = {'none','all_en','all_q','oracle_bridge_en','oracle_answer_en','oracle_both_en',
             'oracle_answer_q','oracle_both_q','q_en','pred_ra_alloc',*POLICIES}
BASELINES = ('random_2p','pred_script_top2','pred_ent_script_2hop','luar_uncert_script2','q_en')
EXTRA = [('pred_ra_alloc','pred_ent_script_2hop_q'), ('pred_ra_alloc','pred_script_top2_q'),
         ('pred_native_q','pred_ra_alloc'), ('pred_native_q','none'),
         ('pilot_script2_q','luar_uncert_script2'), ('self_para_q','pred_ra_alloc')]


def efficiency(a,b,none):
    """Swap (score, cost) jointly within pairs and bootstrap questions, not ratios."""
    x,y = a['ans_f1'],b['ans_f1']
    u,v = a['cost'],b['cost']
    if not min(u.sum(),v.sum())>0:
        raise ValueError('Unit cost undefined for an untranslated arm')
    # Points of answer F1 per 100 source tokens. Charge zero-cost questions in
    # the policy's aggregate score, with a separate baseline-adjusted analysis.
    def delta(s,t,c,d,z):
        return np.stack([s/c-t/d,(s-z)/c-(t-z)/d],axis=-1)*10000
    observed = delta(x.sum(),y.sum(),u.sum(),v.sum(),none.sum())
    draws = []
    extreme = np.zeros(2,dtype=int)
    rng = np.random.default_rng(SEED)
    for _ in range(100):
        idx = rng.integers(0,len(x),size=(100,len(x)))
        draws.append(delta(*(field[idx].sum(axis=1) for field in (x,y,u,v,none))))
        swap = rng.integers(0,2,size=idx.shape,dtype=np.int8)
        sx = x.sum() + (swap*(y-x)).sum(axis=1)
        sc = u.sum() + (swap*(v-u)).sum(axis=1)
        null = delta(sx,(x+y).sum()-sx,sc,(u+v).sum()-sc,none.sum())
        extreme += (np.abs(null)>=np.abs(observed)-1e-10).sum(axis=0)
    bounds = np.percentile(np.vstack(draws),[2.5,97.5],axis=0)
    return {k:dict(n=len(x), delta=float(observed[i]), ci=bounds[:,i].tolist(),
                   p=float((1+extreme[i])/10001)) for i,k in enumerate(('gross','gain'))}


def sources(model):
    base = VAL/('preds_v3_'+model)
    meta = read(VAL/('eval_v3_summary_'+model+'.json'))['policy_meta']
    for p, info in meta.items():
        if info.get('pred_sha') in (None,'derived') or p.startswith('cascade_'):
            continue
        path = base/(p+'.json')
        require(sha(path)==info['pred_sha'],str(path))
        yield p,path
    if model==PRIMARY:
        yield 'pred_native_q',VAL/'supplement/native_qwen15b.json'
    else:
        for p in POLICIES:
            path = REP/base.name/(p+'.json')
            if path.is_file():
                yield p,path
        for p in ('pred_native_q','pred_script_top2_q'):
            path = EXT/model/(p+'.json')
            if path.is_file():
                yield p,path


def calibration(model, first, static):
    folder = ROOT/'runs/pilot01'
    path = folder/('preds_'+model)/'none.json'
    if not path.exists():
        path = EXT/model/'pilot_none.json'
    if not path.exists():
        return None,{}
    data = read(path)
    records = data['records']
    require(data['sample_sha']==sha(folder/'sample.json'),'Different pilot')
    require(set(records)=={r['id'] for r in read(folder/'sample.json')} and len(records)==48,'Bad IDs')
    require(not records.keys() & first.keys(),'Pilot overlap')
    tau = quantile([uncert_score(rec) for rec in records.values()],.5)
    gated = {k:synthesize_luar(first,bank,tau)[0] for k,bank in static.items()}
    return dict(threshold=tau,triggered=sum(uncert_score(r)>=tau for r in first.values()),
                source=path.relative_to(ROOT).as_posix(),sha=sha(path)),gated


def evaluate(model, sample, labels, roles, banks, sentences, hashes):
    first = read(VAL/('preds_v3_'+model)/'none.json')['records']
    from src.allocation.policies_v3 import select_units_v3, summarize_mt_cost_v3
    local, questions = read(VAL/'mt_q.json'), read(VAL/'qmt.json')
    choices = read(VAL/'supplement/native_choices.json')
    ids = [r['id'] for r in sample]
    data, summary, static, inputs = {},{},{},{}

    def score(p,records):
        values = []
        for q in ids:
            pred = records[q]
            if p=='self_para_q':
                pred = include_first_pass(first[q],pred)
            row = score_item_v3(pred,labels[q],labels[q]['question_language'])
            units = set(sentences[q]['top2']) if p=='pred_ra_sent_q' else {
                unit for unit in banks[q] if unit.split('.')[0] in pred['selected_pids']}
            extra, ms = marginal_probe(p,roles[q],banks[q],units,pred['channel'])
            row['cost'] = row['mt_src_tokens']+extra
            require(pred.get('cold_src_tokens',row['cost'])==row['cost'],(p,q))
            if 'probe_ms' not in pred:
                row['total_ms'] += ms + extra_router_ms(p,roles[q])
            if p=='self_para_q' and not first[q]['pred_support'] and not pred['router_ms']:
                row['total_ms'] += roles[q]['e5_ms_static']
            row['full_chain'] = int(set(labels[q]['support']).issubset(pred['pred_support']))
            values.append(row)
        fields = ['ans_f1','ans_em','sup_f1','para_f1','joint_f1','joint_em','full_chain',
                  'parse_ok','qa_capped','hit_both','mt_src_tokens','cost','total_ms','prompt_tokens']
        vectors = {k:np.array([v[k] for v in values],dtype=float) for k in fields}
        data[p] = vectors
        summary[p] = {k:float(v.mean()*(100 if k in fields[:10] else 1)) for k,v in vectors.items()}

    for p,path in sources(model):
        require(p not in data,'Duplicate policy')
        obj = read(path)
        records = obj['records']
        require(obj['policy']==p and obj['n']==960 and records.keys()==labels.keys(),path)
        for k,expected in hashes.items():
            if k=='roles_v2_sha' and obj.get(k)=='missing' and model==PRIMARY:
                # The 24 early policies preceded router extraction. Reconstruct
                # their choices with no role map, down to the selected unit count.
                for row in sample:
                    q = row['id']
                    sel = select_units_v3(p,row,None,banks,local,label=labels[q] if obj.get('labels_sha') else None)
                    cost = summarize_mt_cost_v3(sel,row,banks,local,questions)
                    rec = records[q]
                    require(sel['pids']==rec['selected_pids'] and len(sel['units'])==rec['n_units']
                            and cost['mt_src_tokens']==rec['mt_src_tokens'],(p,q))
                continue
            if k in obj:
                require(obj[k]==expected,(path,k))
        if p in POLICIES and model!=PRIMARY:
            require(all(k in obj for k in hashes if k!='labels_sha'),path)
        if p=='pred_native_q':
            require(all(choices[q]['pids']==records[q]['selected_pids'] for q in ids),'Choice mismatch')
        if p=='pred_script_top2':
            static['luar_uncert_script2'] = records
        if p=='pred_script_top2_q':
            static['pilot_script2_q'] = records
        inputs[p] = dict(path=path.relative_to(ROOT).as_posix(),sha=sha(path))
        score(p,records)
    pilot,gates = calibration(model,first,static)
    for p,records in gates.items():
        score(p,records)
    for p,stats in summary.items():
        if stats['cost']>0:
            stats['gross'] = 100*stats['ans_f1']/stats['cost']
            stats['gain'] = 100*(stats['ans_f1']-summary['none']['ans_f1'])/stats['cost']
    return data,dict(inputs=inputs,pilot=pilot,metrics=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--complete',action='store_true')
    args = parser.parse_args()
    sample,labels,roles,banks,sentences = [read(VAL/(n+'.json')) for n in
        ('sample','labels','roles_v2','mt','pred_ra_sent_units')]
    ids = [r['id'] for r in sample]
    require(len(set(ids))==len(ids)==len(labels)==960 and set(ids)==labels.keys(),'Validation ID mismatch')
    hashes = {n+'_sha':sha(VAL/(n+'.json')) for n in ('sample','labels','roles_v2','mt','mt_q','qmt')}
    lang = np.array([r['question_language'] for r in sample])
    nonlatin = np.isin(lang,list(EXP_SCRIPT))
    accepted = np.array([labels[q]['status']=='accepted' for q in ids])
    answer_lang = np.array([next(c['language_code'] for c in row['candidates']
                         if c['paragraph_id']==labels[row['id']]['answer_doc']) for row in sample])
    subsets = {'accepted':accepted,'latin':~nonlatin & (lang!='en'),'nonlatin':nonlatin,
               'A_nonlatin':np.isin(answer_lang,list(EXP_SCRIPT)), 'A_L':answer_lang==lang,
               'A_other':answer_lang!=lang, **{l:lang==l for l in sorted(set(lang))}}
    models = {}
    families = defaultdict(dict)
    missing = []
    primary = {}
    for model in MODELS:
        data,report = evaluate(model,sample,labels,roles,banks,sentences,hashes)
        models[model] = report
        for p in sorted(SECONDARY | {'pred_native_q','pred_script_top2_q','luar_uncert_script2'}):
            if p not in data:
                missing.append([model,p])
        def comparison(family,a,b,parent=None):
            name = '/'.join([model,a,b])
            if a not in data or b not in data:
                families[family][name] = None
                return
            x,y = data[a],data[b]
            mask = lang!='en' if (parent or family)=='H3' else np.ones(len(ids),bool)
            d = x['ans_f1']-y['ans_f1']
            gap = x['cost']-y['cost']
            result = test(d[mask])
            result.update(cost_difference=float(gap[mask].mean()),mean_abs_gap=float(abs(gap[mask]).mean()),
                          equal_cost=int((gap[mask]==0).sum()))
            if parent:
                result['hypothesis'] = parent
                result['same_direction'] = bool(d[mask].mean()*primary[a,b].mean()>0)
                result['smaller'] = bool(abs(d[mask].mean())<abs(primary[a,b].mean()))
                result['paired_change'] = test(d[mask]-primary[a,b])
            elif family in HYPOTHESES:
                primary[a,b] = d[mask]
            paired_ok = (x['parse_ok']>0)&(y['parse_ok']>0)
            result['strata'] = {}
            for k,subset in {**subsets,'parsed':paired_ok}.items():
                values = d[mask & subset]
                if values.size:
                    result['strata'][k] = dict(n=len(values),delta=float(100*values.mean()))
            families[family][name] = result
        for h,pairs in HYPOTHESES.items():
            for a,b in pairs:
                if model==PRIMARY:
                    comparison(h,a,b)
                elif {a,b}<=SECONDARY:
                    comparison('H6',a,b,h)
        for a,b in EXTRA:
            comparison('explore',a,b)
        if model==PRIMARY:
            comparison('pair','pred_ra_alloc_v2','pred_ra_alloc')
        for baseline in BASELINES:
            ratio = efficiency(data['pred_ra_alloc'],data[baseline],data['none']['ans_f1']) if baseline in data else {}
            for measure in ('gross','gain'):
                families['H7_'+measure][model+'/'+baseline] = ratio.get(measure)
        print(model,len(report['inputs']),'files',report['pilot'] and report['pilot']['triggered'],flush=True)
    for h,entries in families.items():
        adjusted = holm({k:v['p'] if v else 1.0 for k,v in entries.items()})
        for k,v in entries.items():
            if v is not None:
                v['p_holm'] = adjusted[k]
        if h=='H6':
            changes = holm({k:v['paired_change']['p'] if v else 1.0 for k,v in entries.items()})
            for k,v in entries.items():
                if v is not None:
                    v['paired_change']['p_holm'] = changes[k]
    if args.complete and (missing or any(v is None for values in families.values() for v in values.values())):
        raise ValueError(('Incomplete hypotheses',missing))
    OUT.mkdir(exist_ok=True)
    output = OUT/('confirmatory_interim.json' if missing else 'confirmatory.json')
    write(output,dict(complete=not missing,missing=missing,hashes=hashes,models=models,families=families))
    print(output.name,'missing',len(missing),flush=True)


if __name__=='__main__':
    main()
