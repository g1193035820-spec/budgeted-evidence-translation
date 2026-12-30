"""Offline inference only. Model files and optional python libraries are read-only."""
from src.common.common import RXTRACE
import os
import sys
import time
from pathlib import Path
from src.common.common import ROOT, RUN, SEED, require, save, sha

rx = RXTRACE
cache = Path(os.environ.get('BET_HF_CACHE', ROOT / 'cache' / 'hf'))
(cache / 'hub').mkdir(exist_ok=True, parents=True)
os.environ.update(
    HF_HOME=str(cache),
    HF_HUB_OFFLINE='1',
    TRANSFORMERS_OFFLINE='1',
    TOKENIZERS_PARALLELISM='false',
    HF_HUB_DISABLE_TELEMETRY='1',
)

import torch
import transformers as hf
import tokenizers

torch.set_num_threads(int(os.environ.get('TORCH_THREADS', '3')))
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
dtype = torch.float16 if device == 'cuda' else torch.float32

WEIGHTS = {
    'nllb': (
        'cache/models/nllb',
        'facebook/nllb-200-distilled-600M',
        'f8d333a098d19b4fd9a8b18f94170487ad3f821d',
        'c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42',
    ),
    'e5': (
        'cache/models/e5',
        'intfloat/multilingual-e5-small',
        '614241f622f53c4eeff9890bdc4f31cfecc418b3',
        '1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477',
    ),
    'qwen': (
        '.runtime/qwen',
        'Qwen/Qwen2.5-1.5B-Instruct',
        '989aa7980e4cf806f80c7fef2b1adb7bc71aa306',
        'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee',
    ),
}


def clock():
    if device == 'cuda':
        torch.cuda.synchronize()
    return time.perf_counter()


def open_model(key, *, save_metadata=True):
    folder, repo, revision, expected = WEIGHTS[key]
    base = rx / folder
    weights = 'pytorch_model.bin' if key == 'nllb' else 'model.safetensors'
    files = [
        weights,
        'tokenizer.json',
        'config.json',
        'tokenizer_config.json',
        'special_tokens_map.json',
        'generation_config.json',
    ]
    hashes = {f: sha(base / f) for f in files if (base / f).is_file()}
    require(hashes.get(weights) == expected, repo + ' weights do not match')
    tokenizer = hf.AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=True)
    if key == 'nllb':
        state = torch.load(base / weights, map_location='cpu', weights_only=True)
        config = hf.AutoConfig.from_pretrained(base, local_files_only=True)
        model = hf.AutoModelForSeq2SeqLM.from_pretrained(
            None, config=config, state_dict=state, torch_dtype=dtype
        )
        del state
        model.generation_config = hf.GenerationConfig.from_pretrained(base, local_files_only=True)
    else:
        loader = hf.AutoModel if key == 'e5' else hf.AutoModelForCausalLM
        model = loader.from_pretrained(
            base,
            torch_dtype=dtype,
            local_files_only=True,
            use_safetensors=True,
            low_cpu_mem_usage=True,
        )
    model.to(device).eval()
    if not save_metadata:
        return tokenizer, model
    save(
        key + '_model.json',
        dict(
            model=repo,
            revision=revision,
            files=hashes,
            torch=torch.__version__,
            python=sys.version,
            transformers=hf.__version__,
            tokenizers=tokenizers.__version__,
            device=torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
            dtype=str(dtype),
            sample_sha=sha(RUN / 'sample.json'),
        ),
    )
    return tokenizer, model
