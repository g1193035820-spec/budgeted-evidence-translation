"""Fetch a pinned reader and save the downloaded file checksums."""
import argparse
import json
from huggingface_hub import snapshot_download
from src.common.common import MODEL_CACHE, sha

TARGETS = {
    'qwen7b': ('Qwen/Qwen2.5-7B-Instruct', 'a09a35458c702b33eeacc393d103063234e8bc28', MODEL_CACHE / 'qwen7b'),
    'qwen3b': ('Qwen/Qwen2.5-3B-Instruct', 'aa8e72537993ba99e69dfaafa59ed015b17504d1', MODEL_CACHE / 'qwen3b'),
    'mistral7b': ('mistralai/Mistral-7B-Instruct-v0.3', 'c170c708c41dac9275d15a8fff4eca08d52bab71', MODEL_CACHE / 'mistral7b'),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('target', choices=sorted(TARGETS))
    args = parser.parse_args()
    repo, rev, dest = TARGETS[args.target]
    dest.mkdir(parents=True, exist_ok=True)
    print(f'Downloading {repo} @ {rev} -> {dest} ...', flush=True)
    snapshot_download(repo_id=repo, revision=rev, local_dir=str(dest))
    files = sorted(
        [p for p in dest.iterdir() if p.is_file() and p.name != 'download_manifest.json' and p.name.endswith(('.safetensors', '.json', '.txt', '.model'))],
        key=lambda p: p.name,
    )
    manifest = dict(repo=repo, revision=rev, files={p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in files})
    (dest / 'download_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf8')
    print(f'Verified {len(files)} files in {dest}', flush=True)


if __name__ == '__main__':
    main()
