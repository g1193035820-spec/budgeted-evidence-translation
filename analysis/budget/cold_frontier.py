"""Replay cold-start B-RALA with a two-stage hard source-token ledger.

Preliminary English translations are charged upon admission, even if the
chosen final action is none. Online shadow prices and mismatch rates come from
other folds. Outcomes are joined only after the complete decision vector.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','3')
import numpy as np
from analysis.budget.analyze_knapsack_frontier import (get_drift_map, calibrate_train_gains,
                                                     compute_rala_probs_val24, _item_hull)
from analysis.submission import MODELS, VAL, OUT, read, write
from src.common.common import SEED, digest, require
from src.allocation.accounting import marginal_probe

ACTIONS = ['none','pred_ra_sent_q','pred_ra_alloc','all_q']
GRID = [0,30,50,75,100,125,150,175,200,225,250,275,300,400,500,750,1000,1500,2000]
RESERVE = 100


def ledger(ids,banks,roles):
    sents = read(VAL/'pred_ra_sent_units.json')
    preview = np.array([marginal_probe('pred_ra_alloc',roles[q],banks[q],set(),'en')[0] for q in ids])
    # Every arm uses the same paid previews. Only English final translations
    # can reuse those units. Validate the costs across all four readers.
    prices = []
    for model in MODELS:
        columns = [np.zeros(len(ids),dtype=int)]
        for policy in ACTIONS[1:]:
            preds = read(VAL/('preds_v3_'+model)/(policy+'.json'))['records']
            cost = []
            for i,q in enumerate(ids):
                r = preds[q]
                final = set(sents[q]['top2']) if policy=='pred_ra_sent_q' else {
                    k for k in banks[q] if k.split('.')[0] in r['selected_pids']}
                extra = marginal_probe('pred_ra_alloc',roles[q],banks[q],final,r['channel'])[0]
                cost.append(r['mt_src_tokens']+extra-preview[i])
            columns.append(cost)
        prices.append(np.column_stack(columns))
    require(all(np.array_equal(c,prices[0]) for c in prices),'Reader-dependent costs')
    require(np.all(prices[0]>=0),'Overcredited duplicate translation')
    return preview,prices[0]


def values(cal,probs,drift,rate,with_roles=True):
    gamma = cal['gamma_drift'] * min(1,rate/max(cal['train_drift_rate'],1e-4))
    mult = 1+gamma*drift
    if with_roles:
        pa,pb = probs.T
        a = (.5+pa)*cal['mean_ans']
        both = a+(.5+pb)*cal['mean_brg']
        all_value = both+.4*cal['mean_ans']*np.maximum(.05,1-pa)
    else:
        a = np.full(len(drift),cal['mean_ans'])
        both = np.full(len(drift),cal['mean_both'])
        all_value = both+.005
    return mult[:,None]*np.column_stack([np.zeros(len(drift)),.8*a,both,all_value])


def offline(cost,utility,admitted,remaining):
    choices = np.zeros(len(admitted),dtype=int)
    segments = []
    for i in np.flatnonzero(admitted):
        hull = _item_hull([dict(cost=int(c),score=float(s),index=j) for j,(c,s) in enumerate(zip(cost[i],utility[i]))])
        choices[i] = hull[0]['index']
        require(hull[0]['cost']==0,'Missing default')
        for a,b in zip(hull,hull[1:]):
            gap = b['cost']-a['cost']
            segments.append((-(b['score']-a['score'])/gap,i,a['index'],b['index'],gap))
    for _,i,src,dst,gap in sorted(segments):
        if choices[i]==src and gap<=remaining:
            remaining -= gap
            choices[i] = dst
    return choices


def price(cost,utility,cap):
    if cap<=0 or len(cost)==0:
        return 1e6
    lo,hi = 0.,float(np.max(utility))+1
    for _ in range(38):
        mid = (lo+hi)/2
        decision = (utility-mid*cost).argmax(axis=1)
        if cost[np.arange(len(cost)),decision].sum()>cap:
            lo = mid
        else:
            hi = mid
    return hi


def replay(model,ids,preview,cost,probs,cal):
    drift_map,nl,rate = get_drift_map(VAL,model)
    drift = np.array([drift_map[q] for q in ids])
    monitored = np.array([nl[q] for q in ids])
    n = len(ids)
    order = np.array(sorted(range(n),key=lambda i:digest(f'stream/{SEED}/{ids[i]}')))
    u = np.array([int(digest(f'gate/{SEED}/{q}')[:12],16)/2**48 for q in ids])
    fold = np.empty(n,dtype=int)
    fold[order] = np.arange(n)%5
    utility = values(cal,probs,drift,rate)
    simple = values(cal,probs,drift,rate,False)
    decisions = {}
    for budget in GRID:
        cap = budget*n
        active = np.zeros(n,dtype=bool)
        remaining = cap
        # Deterministic preselection using only English preview lengths.
        for i in order:
            if preview[i]+RESERVE<=remaining:
                active[i] = True
                remaining -= preview[i]+RESERVE
        left = cap-preview[active].sum()
        for name,scores in [('offline',utility),('no_roles',simple)]:
            decisions[name,budget] = (active,offline(cost,scores,active,left))
        # Held-out decisions are made in stream order. Only training folds
        # determine admission rates, drift scale and multiplier.
        parameters = []
        for k in range(5):
            tr = fold!=k
            r = drift[tr & monitored].mean()
            scores = values(cal,probs,drift,r)
            frac = min(1,budget/(preview[tr].mean()+RESERVE))
            used = tr & (u<frac)
            target = budget*tr.sum()-preview[used].sum()
            lam = price(cost[used],scores[used],target)
            parameters.append((frac,lam,scores))
        active = np.zeros(n,dtype=bool)
        selected = np.zeros(n,dtype=int)
        remaining = cap
        for i in order:
            frac,lam,scores = parameters[fold[i]]
            if u[i]>=frac or preview[i]>remaining:
                continue
            remaining -= preview[i]
            active[i] = True
            net = np.where(cost[i]<=remaining,scores[i]-lam*cost[i],-np.inf)
            selected[i] = int(net.argmax())
            remaining -= cost[i,selected[i]]
        decisions['online',budget] = (active,selected)
    gold = read(VAL/('per_item_eval_v3_'+model+'.json'))
    outcomes = np.array([[gold[p][q]['ans_f1'] for p in ACTIONS] for q in ids])
    results = {}
    for (name,budget),(active,choice) in decisions.items():
        charged = preview*active
        incremental = cost[np.arange(n),choice]
        actual = charged+incremental
        require(np.all(choice[~active]==0) and actual.sum()<=budget*n,'Hard cap exceeded')
        results.setdefault(name,{})[budget] = dict(f1=float(100*outcomes[np.arange(n),choice].mean()),
            cost=float(actual.mean()),preview=float(charged.mean()),admitted=int(active.sum()),
            preview_only=int(np.sum(active & (choice==0))),
            counts=np.bincount(choice,minlength=len(ACTIONS)).tolist())
    return results


def main():
    ids = sorted(read(VAL/'labels.json'))
    preview,cost = ledger(ids,read(VAL/'mt.json'),read(VAL/'roles_v2.json'))
    params = calibrate_train_gains()
    posteriors = compute_rala_probs_val24()
    probs = np.array([[posteriors[q]['p_ans'],posteriors[q]['p_brg']] for q in ids])
    report = dict(full_preview=float(preview.mean()),reserve=RESERVE,actions=ACTIONS,
                  mean_cold=(cost.mean(axis=0)+preview.mean()).tolist(),models={})
    for model in MODELS:
        result = replay(model,ids,preview,cost,probs,params)
        report['models'][model] = result
        print(model,'100/300',[(k, round(v[100]['f1'],2),round(v[300]['f1'],2)) for k,v in result.items()],flush=True)
    write(OUT/'cold_frontier.json',report)


if __name__=='__main__':
    main()
