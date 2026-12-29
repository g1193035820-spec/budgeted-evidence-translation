"""Resume the 18 missing English controls without modifying the frozen val24 run."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

from src.common.common import ROOT, sha

BASE = ROOT / 'runs/val24'
OUT = ROOT / 'runs/replication18'
MODELS = ('qwen3b_4bit', 'qwen7b_4bit', 'mistral7b_4bit')
POLICIES = ('oracle_answer_sent_en', 'oracle_both_plus_dist1_en', 'random_tok_answer_en',
            'random_2p', 'pred_script_top2', 'pred_ent_script_2hop')


def stage(name, cache=False):
    original = BASE / name
    dest = OUT / name
    if not dest.exists():
        tmp = dest.with_suffix('.copy')
        shutil.copyfile(original, tmp)
        if sha(tmp) != sha(original):
            raise ValueError(name)
        tmp.replace(dest)
    if not cache and sha(dest) != sha(original):
        raise ValueError('Frozen input changed: ' + name)


def main():
    OUT.mkdir(exist_ok=True)
    guard = (OUT / 'runner.lock').open('a+b')
    if os.name == 'nt':
        import msvcrt
        guard.seek(0)
        msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with guard, (OUT/'progress.log').open('a',encoding='utf8',buffering=1) as log:
        def note(*parts):
            print(datetime.now().isoformat(timespec='seconds'), *parts, file=log, flush=True)
        note('START',os.getpid())
        for name in ('sample','labels','mt','mt_q','qmt','roles_v2','audit'):
            stage(name+'.json')
        labels = json.loads((OUT/'labels.json').read_bytes())
        if len(labels) != 960:
            raise ValueError('Unexpected question count')
        env = dict(os.environ, PILOT_RUN=OUT.name, PYTHONUNBUFFERED='1')
        for model in MODELS:
            cache_name = 'qa_cache_v3_' + model + '.json'
            if (BASE / cache_name).is_file():
                stage(cache_name, cache=True)
            folder = OUT / ('preds_v3_'+model)
            missing = [p for p in POLICIES if not (folder/(p+'.json')).is_file()]
            if missing:
                cmd = [sys.executable,'-B','-u','-X','utf8','-m','src.inference.answer_v3',
                       '--model',model,'--policies',*missing]
                note('INFERENCE',model,missing)
                rc = subprocess.call(cmd, cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                if rc:
                    note('FAILED',model,rc)
                    raise SystemExit(rc)
            for policy in POLICIES:
                obj = json.loads((folder/(policy+'.json')).read_bytes())
                if obj['policy'] != policy or obj['records'].keys() != labels.keys():
                    raise ValueError((model,policy))
                for key in ('sample','mt','mt_q','roles_v2','qmt'):
                    if obj[key+'_sha'] != sha(BASE/(key+'.json')):
                        raise ValueError((model,policy,key))
                note('CHECKED',model,policy,len(obj['records']))
        note('COMPLETE', len(MODELS)*len(POLICIES)*len(labels))


if __name__ == '__main__':
    main()
