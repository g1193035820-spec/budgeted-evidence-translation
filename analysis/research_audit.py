"""Evaluate additional exploratory diagnostics without changing the stored runs."""
import os
os.environ['PILOT_RUN'] = 'val24'
import numpy as np
from analysis.submission import MODELS, read, write, test, VAL, ROOT, OUT, equal_input
from analysis.mechanism.analyze_script_drift import EXP_SCRIPT
from analysis.mechanism.analyze_mediation import decompose
from analysis.mechanism.analyze_error_taxonomy import analyze_model
from src.common.common import SEED, require
from src.evaluation.evaluate_v3 import holm, tokenize_ml, score_item_v3, score_answer_ml
from src.allocation.policies import build_context

LADDER = ('none','oracle_answer_sent_q','oracle_answer_q','oracle_both_q','all_q')


def fit(x,y,drop=None):
    # Hold F(0) at the observed zero-cost baseline. Profile out G conditional
    # on tau. The grid is fixed across readers, resamples and validation folds.
    scale = np.geomspace(5,5000,501)
    weights = np.ones(x.shape[-1])
    if drop is not None:
        weights[drop] = 0
    shape = -np.expm1(-x[...,None,:]/scale[:,None])
    target = y-y[...,0:1]
    g = np.maximum(0,(shape*target[...,None,:]*weights).sum(-1)/(shape**2*weights).sum(-1))
    residual = target[...,None,:]-g[...,None]*shape
    best = (weights*residual**2).sum(-1).argmin(-1)
    tau = scale[best]
    gain = np.take_along_axis(g,best[...,None],axis=-1)[...,0]
    pred = y[...,0:1] + gain[...,None]*(-np.expm1(-x/tau[...,None]))
    return tau,gain,pred


def saturation(per,ids):
    x,y = [np.array([[per[p][q][field] for p in LADDER] for q in ids])
           for field in ('mt_src_tokens','ans_f1')]
    x,y = x.astype(float),y*100
    xx,yy = x.mean(0),y.mean(0)
    tau,gain,pred = fit(xx,yy)
    loo = []
    for i in range(1,len(xx)):
        keep = np.arange(len(xx))!=i
        compare = [fit(xx,yy,i)[2][i]]
        for xx_alt in (xx,np.log1p(xx)):
            slope = (xx_alt[keep]*(yy[keep]-yy[0])).sum()/(xx_alt[keep]**2).sum()
            compare.append(yy[0]+slope*xx_alt[i])
        loo.append(np.asarray(compare)-yy[i])
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(20):
        idx = rng.integers(0,len(ids),size=(100,len(ids)))
        draws.extend(fit(x[idx].mean(1),y[idx].mean(1))[0].tolist())
    return dict(cost=xx.tolist(),score=yy.tolist(),tau=float(tau),gain=float(gain),
                tau_ci=np.percentile(draws,[2.5,97.5]).tolist(),bound_hits=sum(t in [5.,5000.] for t in draws),
                loo_mae=np.abs(loo).mean(0).tolist(),loo_errors=np.array(loo).tolist(),
                fitted=pred.tolist(),last_step=test((y[:,4]-y[:,3])/100),
                additivity=test((y[:,3]-y[:,2]+y[:,0])/100 - np.array([per['oracle_bridge_q'][q]['ans_f1'] for q in ids])))


def materialized(row, bank, pid, answer):
    # Search within title or a single sentence, never across sentence boundaries.
    lang = row['question_language']
    gold = tokenize_ml(answer,lang)
    doc = next(p for p in row['candidates'] if p['paragraph_id']==pid)
    passage = build_context({'candidates':[doc]},bank,set(bank))
    for line in passage.splitlines():
        tokens = tokenize_ml(line.partition('] ')[2],lang)
        if gold and any(tokens[j:j+len(gold)]==gold for j in range(len(tokens)-len(gold)+1)):
            return True
    return False


def availability(sample,labels,en,local):
    strata = {}
    for row in sample:
        if row['question_language']=='en':
            continue
        q = row['id']
        a = labels[q]['answer_doc']
        flags = [materialized(row,bank[q],a,labels[q]['answer']) for bank in (en,local)]
        strata[q] = ('neither','local_only','en_only','both')[int(flags[0])*2+int(flags[1])]
    return strata


def surface(per,groups):
    out = {}
    for group in ('neither','local_only','en_only','both'):
        ids = [q for q,s in groups.items() if s==group]
        diffs = [per['oracle_answer_q'][q]['ans_f1']-per['oracle_answer_en'][q]['ans_f1'] for q in ids]
        if ids:
            out[group] = dict(n=len(ids),delta=100*sum(diffs)/len(ids),contribution=100*sum(diffs)/len(groups))
    return out


def instruction():
    pilot = ROOT/'runs/pilot130'
    labels = read(pilot/'labels.json')
    names = ('oracle_answer_en','oracle_answer_q','instrL_oracle_answer_en','instrL_oracle_answer_q')
    preds = [read(pilot/'preds_v3_qwen15b'/(k+'.json'))['records'] for k in names]
    require(all(p.keys()==labels.keys() for p in preds),'Different instruction pairs')
    out = {}
    for group,qs in [('all',list(labels)),('nonlatin',[q for q,x in labels.items() if x['question_language'] in EXP_SCRIPT])]:
        a,b,c,d = scores = np.array([[score_item_v3(p[q],labels[q],labels[q]['question_language'])['ans_f1'] for q in qs] for p in preds])
        out[group] = dict(n=len(qs),means=(100*scores.mean(1)).tolist(),en=test(b-a),localized=test(d-c),interaction=test(d-c-b+a))
    return out


def attention():
    result = {}
    for suffix in ('','_qwen3b_4bit'):
        data = read(VAL/('attention_probe'+suffix+'.json'))
        ids = sorted(set.intersection(*(set(v) for v in data.values())))
        for layers in ('share_last','share_mean'):
            def share(policy):
                return np.array([data[policy][q][layers].get('answer_doc_gold_sent',0.) for q in ids])
            for p in ('oracle_answer','all'):
                a,b = share(p+'_q'),share(p+'_en')
                key = (suffix.lstrip('_') or MODELS[0])+'/'+layers+'/'+p
                result[key] = dict(test(a-b),L=float(100*a.mean()),EN=float(100*b.mean()))
    adjusted = holm({k:t['p'] for k,t in result.items()})
    for k,v in result.items():
        v['p_holm'] = adjusted[k]
    return result


def alt_mt(labels):
    values = []
    for model in MODELS:
        data = read(VAL/'alt_mt_qwen7b'/('preds_'+model+'.json'))
        keys = sorted(data['llm_answer_en'])
        if not values:
            ids = keys
        require(len(ids)==120 and ids==keys==sorted(data['llm_answer_q']),'Alternative MT pairing failed')
        def quality(arm):
            return np.asarray([score_answer_ml(data[arm][q]['pred_answer'],labels[q]['answer'],labels[q]['question_language'])[1] for q in ids])
        values.append(quality('llm_answer_q')-quality('llm_answer_en'))
    out = {m:test(d) for m,d in zip(MODELS,values)}
    out['paired'] = test(np.mean(values,axis=0))
    return out


def matched_roles(per,ids):
    # Allocate a common source-token budget in expectation within each pair.
    # Realized policies choose either one whole paragraph or the unaltered prompt.
    a,b = (per['oracle_'+name+'_en'] for name in ('answer','bridge'))
    x,y = (np.array([p[q]['mt_src_tokens'] for q in ids]) for p in (a,b))
    require(min(x.min(),y.min())>0,'English oracle must have positive cost')
    t = np.minimum(x,y)
    def gain(p):
        return np.array([p[q]['ans_f1']-per['none'][q]['ans_f1'] for q in ids])
    diff = gain(a)*t/x-gain(b)*t/y
    return dict(test(diff),budget=float(t.mean()),active_a=float(np.mean(t/x)),active_b=float(np.mean(t/y)),
                close=test((gain(a)-gain(b))[np.abs(x-y)<=20]))


def main():
    sample,labels,en,local = [read(VAL/(n+'.json')) for n in ('sample','labels','mt','mt_q')]
    ids = [r['id'] for r in sample]
    group = availability(sample,labels,en,local)
    equal = {r['id'] for r in sample if equal_input(r)}
    out = dict(instruction=instruction(),attention=attention(),alt=alt_mt(labels),models={})
    for model in MODELS:
        per = read(VAL/('per_item_eval_v3_'+model+'.json'))
        scores = {}
        for p in ('none','all_en','all_q','oracle_answer_en','oracle_answer_q','pred_ra_alloc','self_para_q'):
            post = read(VAL/('posthoc_translation_'+model+'.json'))['policies'][p]
            orig = np.mean([per[p][q]['ans_f1'] for q in ids])
            require(abs(np.mean([per[p][q]['ans_f1'] for q in ids if labels[q]['question_language'] in EXP_SCRIPT])-post['f1_orig'])<1e-5,'OLN mismatch')
            scores[p] = dict(raw=float(100*orig),post=float(100*(orig+(post['f1_post']-post['f1_orig'])*post['n']/len(ids))),
                             triggered=post['n_latin_only'])
        components = decompose(model)['pairs']
        for d in components.values():
            require(d['kitagawa']['total']==d['kitagawa']['observed'],'Kitagawa mismatch')
        errors = analyze_model(model,sample,labels,(en,local))
        require(all(sum(d['counts'].values())==960 for d in errors.values()),'Nonexclusive counts')
        out['models'][model] = dict(matched_roles=matched_roles(per,ids),saturation=saturation(per,ids),OLN=scores,errors=errors,kitagawa=components,
             surface=surface(per,group),surface_equal=surface(per,{q:g for q,g in group.items() if q in equal}))
        print(model,'OK',flush=True)
    pvals = {m:v['matched_roles']['p'] for m,v in out['models'].items()}
    for m,p in holm(pvals).items():
        out['models'][m]['matched_roles']['p_holm'] = p
    write(OUT/'research_audit.json',out)


if __name__=='__main__':
    main()
