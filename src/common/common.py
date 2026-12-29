"""Project paths, input integrity checks and atomic run output."""
from pathlib import Path
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parents[2]
RXTRACE = Path(os.environ.get('RXTRACE', ROOT))
MODEL_CACHE = Path(os.environ.get('BET_MODEL_CACHE', ROOT / 'cache'))
RESULTS = Path(os.environ.get('BET_RESULTS', ROOT / 'results'))
DATA = ROOT / 'data'
RUN = ROOT / 'runs' / os.environ.get('PILOT_RUN', 'pilot01')
if RUN.resolve().parent != (ROOT / 'runs').resolve():
    raise ValueError('Use one directory name for PILOT_RUN')
REV = '1d29e7918cf1acc045726c70fddba82371833090'
CONFIG = 'xhotpotqa_v1_1_audited'
MANIFEST_SHA = 'a2cd65a6f77d4019b72bf83473987e0f6b83a948f277833d6cba53662ff56414'
SEED = 20261219
SIZES = {'accepted': 40, 'quarantined': 8}


def digest(text):
    return hashlib.sha256(text.encode('utf8')).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(name):
    return json.loads((RUN / name).read_bytes())


def save(name, obj):
    RUN.mkdir(parents=True, exist_ok=True)
    file = RUN / name
    tmp = file.with_suffix(file.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    tmp.replace(file)


def require(cond, msg):
    if not cond:
        raise ValueError(msg)
