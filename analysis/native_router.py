"""Retrain the selector on source-only features and evaluate one frozen 960-item QA comparison."""
import os
import sys
import json
import time

os.environ.setdefault('OMP_NUM_THREADS', '3')
os.environ.setdefault('PILOT_RUN', 'val24')
from src.common.common import ROOT, RUN, load, save, sha
from scripts.train.train_ra_alloc import RUNS, fit_hgb, load_train_data, evaluate_scores
from src.routing.ra_features import FEATURE_NAMES, build_candidate_features
import numpy as np


def original_features(role):
    # Do not expose the pretranslated entity, its scores, or the dynamic English hop.
    keys = ('sim_q', 'sim_q_centered', 'sim_q_script_prior', 'sim_h2_orig_joint',
            'ent_h2_from_cent1_orig', 'luar_ppl', 'ent_cent1_orig', 'pred_centered_hop1',
            'pred_script_top1', 'pred_hop1')
    return {key: role[key] for key in keys}


def fit_selectors():
    train = load_train_data(RUNS)
    rows, roles = load('sample.json'), load('roles_v2.json')
    assert len(train) == 1258 and len(rows) == 960
    assert not {row['id'] for row in rows}.intersection(t['qid'] for t in train)
    native = [i for i, name in enumerate(FEATURE_NAMES) if 'mt' not in name and 'dyn' not in name]
    groups = {'native': native, 'full': list(range(len(FEATURE_NAMES))),
              'no_ppl': [i for i, name in enumerate(FEATURE_NAMES) if 'fertility' not in name and 'nll' not in name],
              'no_entity': [i for i, name in enumerate(FEATURE_NAMES) if 'ent_' not in name and 'entmt' not in name and 'title_bonus' not in name]}
    summaries = {}
    for name, indexes in groups.items():
        samples = [dict(t, X=np.asarray(t['X'])[:, indexes]) for t in train]
        ca, cb = [fit_hgb(samples, target) for target in ('y_ans','y_brg')]
        features = []
        start = time.perf_counter()
        for row in rows:
            role = roles[row['id']]
            if name == 'native':
                role = original_features(role)
            ids, x = build_candidate_features(row, role)
            features.append(dict(qid=row['id'], pids=ids, X=np.asarray(x)[:, indexes]))
        matrix = np.vstack([t['X'] for t in features])
        cuts = np.cumsum([len(t['X']) for t in features])[:-1]
        sa, sb = [np.split(clf.predict_proba(matrix)[:, 1], cuts) for clf in (ca, cb)]
        ms = 1000 * (time.perf_counter() - start) / len(rows)
        choices = {}
        for t, a, b in zip(features, sa, sb):
            ia = int(np.argmax(a))
            ib = max((i for i in range(len(b)) if i != ia), key=lambda i: b[i])
            role = roles[t['qid']]
            router_ms = (role['e5_ms_h2_orig'] + role['e5_ms_titles'] + role['ent_cent1_orig']['ms']
                         + role['ent_h2_from_cent1_orig']['e5_ms'] + role['luar_ppl_ms'] + ms)
            choices[t['qid']] = dict(pids=[t['pids'][ia], t['pids'][ib]], router_ms=round(router_ms, 3))
        if name == 'native':
            save('supplement/native_choices.json', choices)
        # Load held-out labels only after choices have been made.
        labels = load('labels.json')
        for t in features:
            lab = labels[t['qid']]
            t.update(y_ans=t['pids'].index(lab['answer_doc']), y_brg=t['pids'].index(lab['bridge_doc']))
        scores = evaluate_scores(features, sa, sb)
        summaries[name] = dict(features=[FEATURE_NAMES[i] for i in indexes], scores=scores)
        print(name, len(indexes), scores, flush=True)
    save('supplement/feature_ablation.json', summaries)


def main():
    if RUN.name != 'val24':
        raise ValueError('Use the frozen val24 split')
    folder = RUN / 'supplement'
    folder.mkdir(exist_ok=True)
    required = ['native_choices.json', 'feature_ablation.json']
    if '--resume' not in sys.argv or not all((folder / f).exists() for f in required):
        fit_selectors()
    if '--roles-only' in sys.argv:
        return
    from src.inference.answer_v3 import open_reader_v3, run_policy_v3
    choices = load('supplement/native_choices.json')
    cache_file = 'supplement/native_cache.json'
    base_cache = 'qa_cache_v3_qwen15b.json'
    cache = load(base_cache) if (RUN / base_cache).exists() else {}
    if (RUN / cache_file).exists():
        cache.update(load(cache_file))
    tok, model, repo = open_reader_v3('qwen15b')
    print('Reader ready', repo, flush=True)
    result = run_policy_v3('pred_native_q', 'deployable_method', 'Original-language router, translate selected pair to L',
                           load('sample.json'), {}, None, load('mt.json'), load('mt_q.json'), load('qmt.json'),
                           tok, model, cache, cache_name=cache_file, params={'native_choices':choices})
    result['choice_sha'] = sha(folder / 'native_choices.json')
    assert result['n'] == 960
    save('supplement/native_qwen15b.json', result)
    print('COMPLETE',result['n'],result['cache_hits'],result['cache_misses'],flush=True)


if __name__ == '__main__':
    main()
