"""Train the V3 role- and language-aware translation-budget allocator (H7) on TRAIN-split data only.

Data: runs/train24 (23 non-English question languages, n=920) + runs/dev338 (English, n=338).
Never touches validation (val24) labels or predictions.

Two candidate listwise role scorers over the non-English candidate paragraphs of a question,
predicting which paragraph is the answer_doc and which is the bridge_doc:
  (a) conditional-logit linear scorer (softmax over candidates, L2), and
  (b) gradient-boosted trees on candidate-level features (sklearn HistGradientBoostingClassifier).
Model choice uses 5-fold cross-validation grouped by question language.  The chosen scorer is
frozen into ra_alloc_params.json (+ ra_alloc_model.pkl for the tree model).
"""
import argparse
import json
import pickle

import numpy as np

from src.common.common import ROOT, sha
from src.routing.ra_features import FEATURE_NAMES, build_candidate_features

RUNS = [('train24', ROOT / 'runs' / 'train24'), ('dev338', ROOT / 'runs' / 'dev338')]


def load_train_data(runs):
    items = []
    for name, base in runs:
        if not (base / 'roles_v2.json').is_file():
            print(f'  [skip] {name}: no roles_v2.json', flush=True)
            continue
        sample = json.loads((base / 'sample.json').read_bytes())
        labels = json.loads((base / 'labels.json').read_bytes())
        roles = json.loads((base / 'roles_v2.json').read_bytes())
        for row in sample:
            qid = row['id']
            lab = labels[qid]
            role = roles.get(qid)
            if role is None:
                continue
            pids, X = build_candidate_features(row, role)
            if lab['answer_doc'] not in pids or lab['bridge_doc'] not in pids:
                continue
            items.append(dict(
                run=name, qid=qid, qlang=row.get('question_language', 'en'),
                pids=pids, X=X,
                y_ans=pids.index(lab['answer_doc']),
                y_brg=pids.index(lab['bridge_doc']),
            ))
    return items


def flatten(items):
    X, g, ya, yb = [], [], [], []
    for k, it in enumerate(items):
        for i, x in enumerate(it['X']):
            X.append(x)
            g.append(k)
            ya.append(1 if i == it['y_ans'] else 0)
            yb.append(1 if i == it['y_brg'] else 0)
    return np.asarray(X, dtype=np.float64), np.asarray(g), np.asarray(ya), np.asarray(yb)


def evaluate_scores(items, sa_list, sb_list):
    n = len(items)
    ah = bh = both = a_top1 = b_top1 = 0
    for k, it in enumerate(items):
        sa, sb = sa_list[k], sb_list[k]
        a = int(np.argmax(sa))
        rem = [i for i in range(len(sa)) if i != a]
        b = max(rem, key=lambda i: sb[i]) if rem else a
        pair = {a, b}
        a_top1 += (a == it['y_ans'])
        b_top1 += (b == it['y_brg'])
        ah += it['y_ans'] in pair
        bh += it['y_brg'] in pair
        both += (it['y_ans'] in pair and it['y_brg'] in pair)
    return dict(n=n, ans_top1=round(a_top1 / n, 4), brg_top1=round(b_top1 / n, 4),
                ans_in_pair=round(ah / n, 4), brg_in_pair=round(bh / n, 4), both_in_pair=round(both / n, 4))


def heuristic_baseline(items):
    def hit(it, names, target):
        inds = [i for i, x in enumerate(it['X']) if any(x[FEATURE_NAMES.index(nm)] > 0.5 for nm in names)]
        return int(target in inds)
    out = {}
    for name, names in [
        ('pred_ent_script_2hop (centered_hop1 + ent_mt_best_script_prior)',
         ['is_pred_centered_hop1', 'is_ent_mt_best_script_prior']),
        ('pred_script_top2-ish (script top1 + ent_mt_best_script_prior)',
         ['is_pred_script_top1', 'is_ent_mt_best_script_prior']),
        ('ent_mt_best_script_prior only', ['is_ent_mt_best_script_prior']),
        ('pred_centered_hop1 only', ['is_pred_centered_hop1']),
    ]:
        out[name] = dict(ans_hit=round(sum(hit(it, names, it['y_ans']) for it in items) / len(items), 4),
                         brg_hit=round(sum(hit(it, names, it['y_brg']) for it in items) / len(items), 4))
    return out


def fit_logreg_listwise(items, key, lam=3.0, max_iter=200):
    import torch
    d = len(FEATURE_NAMES)
    vals = np.concatenate([np.asarray(it['X'], dtype=np.float64) for it in items], axis=0)
    mean = vals.mean(axis=0)
    std = np.maximum(vals.std(axis=0), 1e-6)
    Xs = [torch.tensor((np.asarray(it['X']) - mean) / std, dtype=torch.float64) for it in items]
    ys = [it[key] for it in items]
    w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=max_iter, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        loss = 0.0
        for X, y in zip(Xs, ys):
            s = X @ w
            loss = loss + (torch.logsumexp(s, dim=0) - s[y])
        loss = loss / len(Xs) + 0.5 * lam * (w @ w) / len(Xs)
        loss.backward()
        return loss

    opt.step(closure)
    return dict(kind='logreg_listwise', mean=mean.tolist(), std=std.tolist(), w=w.detach().numpy().tolist())


def score_logreg(model, items):
    mean = np.asarray(model['mean']); std = np.asarray(model['std']); w = np.asarray(model['w'])
    return [((np.asarray(it['X']) - mean) / std @ w).tolist() for it in items]


def fit_hgb(items, key, seed=0):
    from sklearn.ensemble import HistGradientBoostingClassifier
    X, g, ya, yb = flatten(items)
    y = ya if key == 'y_ans' else yb
    clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                         l2_regularization=1.0, random_state=seed)
    clf.fit(X, y)
    return clf


def score_hgb(clf, items):
    out = []
    for it in items:
        p = clf.predict_proba(np.asarray(it['X'], dtype=np.float64))[:, 1]
        out.append(p.tolist())
    return out


def cv_folds(items, n_folds=5):
    langs = sorted({it['qlang'] for it in items})
    rng = np.random.default_rng(12345)
    perm = rng.permutation(len(langs))
    lang_fold = {langs[i]: int(perm[i] % n_folds) for i in range(len(langs))}
    return np.array([lang_fold[it['qlang']] for it in items]), langs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lams', type=float, nargs='*', default=[0.3, 1.0, 3.0, 10.0])
    ap.add_argument('--no-dev338', action='store_true')
    args = ap.parse_args()

    runs = RUNS[:1] if args.no_dev338 else RUNS
    items = load_train_data(runs)
    print(f'Loaded {len(items)} train items from {[r[0] for r in runs]}', flush=True)
    fold, langs = cv_folds(items)
    cv_report = {}

    # (a) listwise logistic regression
    for lam in args.lams:
        sa = [None] * len(items); sb = [None] * len(items)
        for f in range(5):
            tr = [it for i, it in enumerate(items) if fold[i] != f]
            te_idx = [i for i, it in enumerate(items) if fold[i] == f]
            ma = fit_logreg_listwise(tr, 'y_ans', lam=lam)
            mb = fit_logreg_listwise(tr, 'y_brg', lam=lam)
            sa_te = score_logreg(ma, [items[i] for i in te_idx])
            sb_te = score_logreg(mb, [items[i] for i in te_idx])
            for j, i in enumerate(te_idx):
                sa[i] = sa_te[j]; sb[i] = sb_te[j]
        r = evaluate_scores(items, sa, sb)
        cv_report[f'logreg_lam{lam}'] = r
        print(f'  CV logreg lam={lam}: {r}', flush=True)

    # (b) gradient-boosted trees
    sa = [None] * len(items); sb = [None] * len(items)
    for f in range(5):
        tr = [it for i, it in enumerate(items) if fold[i] != f]
        te_idx = [i for i, it in enumerate(items) if fold[i] == f]
        ca = fit_hgb(tr, 'y_ans'); cb = fit_hgb(tr, 'y_brg')
        sa_te = score_hgb(ca, [items[i] for i in te_idx])
        sb_te = score_hgb(cb, [items[i] for i in te_idx])
        for j, i in enumerate(te_idx):
            sa[i] = sa_te[j]; sb[i] = sb_te[j]
    cv_report['hgb'] = evaluate_scores(items, sa, sb)
    print(f'  CV hgb: {cv_report["hgb"]}', flush=True)
    heur = heuristic_baseline(items)
    print('  heuristics (in-sample):', json.dumps(heur), flush=True)

    def cv_key(r):
        return r['ans_in_pair'] + r['brg_in_pair'] + 0.5 * r['both_in_pair']

    best_name = max(cv_report, key=lambda k: cv_key(cv_report[k]))
    print('Best CV model:', best_name, flush=True)

    params = dict(
        version='ra_alloc_v1',
        trained_on=[r[0] for r in runs],
        n_train_items=len(items),
        languages=langs,
        features=FEATURE_NAMES,
        train_sample_sha={r[0]: sha(r[1] / 'sample.json') for r in runs},
        train_roles_sha={r[0]: sha(r[1] / 'roles_v2.json') for r in runs},
        # allocation rule (overridden by calibrate_ra_alloc.py using train-split reader outcomes)
        target_rule='en',
        include_bridge=True,
        q_en=False,
    )
    if best_name == 'hgb':
        ca = fit_hgb(items, 'y_ans'); cb = fit_hgb(items, 'y_brg')
        with open(ROOT / 'models/routing/ra_alloc_model.pkl', 'wb') as fh:
            pickle.dump(dict(answer=ca, bridge=cb), fh)
        params.update(mode='learned_hgb', model_file='ra_alloc_model.pkl')
    else:
        lam = float(best_name.split('lam')[1])
        ma = fit_logreg_listwise(items, 'y_ans', lam=lam)
        mb = fit_logreg_listwise(items, 'y_brg', lam=lam)
        params.update(mode='learned_linear', mean=ma['mean'], std=ma['std'], w_answer=ma['w'],
                      w_bridge=mb['w'], lambda_l2=lam)

    (ROOT / 'configs/allocation/ra_alloc_params.json').write_text(json.dumps(params, indent=1), encoding='utf-8')
    report = dict(cv=cv_report, best_model=best_name, heuristics=heur,
                  train_sample_sha=params['train_sample_sha'], train_roles_sha=params['train_roles_sha'])
    (ROOT / 'models/routing/ra_alloc_model_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print('Saved ra_alloc_params.json / ra_alloc_model_report.json')


if __name__ == '__main__':
    main()
