"""Fetch pinned official PathGen-LLaVA sources and weights, checking complete LFS hashes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

from huggingface_hub import HfApi
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parent
ENDPOINT = os.environ.get('HF_ENDPOINT', 'https://huggingface.co')


def fetch_part(task):
    url, start, end, path = task
    if path.exists() and path.stat().st_size == end-start+1:
        return path
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1)))
    response = session.get(url, headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=120)
    response.raise_for_status()
    assert response.status_code == 206 and response.headers['content-range'].startswith(f'bytes {start}-{end}/')
    with path.open('wb') as output:
        for chunk in response.iter_content(4*1024*1024):
            output.write(chunk)
    assert path.stat().st_size == end-start+1
    print('Downloaded', path.parent.name, path.name, flush=True)
    return path


def main():
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1)))
    api = HfApi(token=False, endpoint=ENDPOINT)
    source = {'repo': 'haotian-liu/LLaVA', 'revision': '806cfe03d8419a28276065bd923274dbb11b66e2'}
    (ROOT/'vendor_source_manifest.json').write_text(json.dumps(source, indent=2))
    if not (ROOT/'vendor/LLaVA/llava/model/language_model/llava_llama.py').exists():
        response = session.get(f"https://codeload.github.com/{source['repo']}/tar.gz/{source['revision']}", timeout=120)
        response.raise_for_status()
        with tarfile.open(fileobj=io.BytesIO(response.content)) as archive:
            for member in archive.getmembers():
                parts = Path(member.name).parts[1:]
                if not member.isfile() or '..' in parts:
                    continue
                target = ROOT/'vendor/LLaVA'/Path(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.extractfile(member).read())
    specifications = [('jamessyx/PathGen-LLaVA', '783890f0e2aca42ad0329660bea48af89829a74d', 'pathgen')]
    manifest_path = ROOT/'model_manifest.json'
    frozen = {m['repo']: m['revision'] for m in json.loads(manifest_path.read_text())} if manifest_path.exists() else {}
    manifests, tasks, large = [], [], []
    for repo, revision, local in specifications:
        info = api.model_info(repo, revision=revision or frozen.get(repo), files_metadata=True)
        records = []
        for item in info.siblings:
            name = item.rfilename
            include = (('/' not in name and name.endswith(('.json', '.model', '.md', '.safetensors')))
                       or name in ['pathgenclip-vit-large-patch14/config.json',
                                   'pathgenclip-vit-large-patch14/preprocessor_config.json',
                                   'pathgenclip-vit-large-patch14/pytorch_model.bin'])
            if not include:
                continue
            target = ROOT/'models'/local/name
            target.parent.mkdir(parents=True, exist_ok=True)
            digest = item.lfs.sha256 if item.lfs else None
            records.append({'file': name, 'bytes': item.size, 'official_lfs_sha256': digest})
            if item.size <= 128*1024*1024:
                if target.exists() and target.stat().st_size == item.size:
                    continue
                response = session.get(f'{ENDPOINT}/{repo}/resolve/{info.sha}/{name}', timeout=120)
                response.raise_for_status()
                target.write_bytes(response.content)
                continue
            if target.exists() and target.stat().st_size == item.size:
                h = hashlib.sha256()
                with target.open('rb') as handle:
                    for chunk in iter(lambda: handle.read(8*1024*1024), b''):
                        h.update(chunk)
                assert h.hexdigest() == digest
                continue
            parts = target.parent/'.parts'/name
            parts.mkdir(parents=True, exist_ok=True)
            paths = []
            for i, start in enumerate(range(0, item.size, 128*1024*1024)):
                end = min(item.size-1, start+128*1024*1024-1)
                path = parts/f'{i:04d}.part'
                paths.append(path)
                tasks.append((f'{ENDPOINT}/{repo}/resolve/{info.sha}/{name}?part={i}', start, end, path))
            large.append((target, paths, digest, item.size))
        manifests.append({'repo': repo, 'revision': info.sha, 'directory': f'models/{local}', 'files': records})
        print('Manifest', repo, info.sha, flush=True)
    manifest_path.write_text(json.dumps(manifests, indent=2))
    with ThreadPoolExecutor(12) as pool:
        completed = set()
        for future in as_completed([pool.submit(fetch_part, task) for task in tasks]):
            completed.add(future.result())
            for specification in list(large):
                target, paths, digest, size = specification
                if not set(paths) <= completed:
                    continue
                temporary = target.with_suffix('.assembling')
                h = hashlib.sha256()
                with temporary.open('wb') as output:
                    for path in paths:
                        with path.open('rb') as source:
                            for chunk in iter(lambda: source.read(8*1024*1024), b''):
                                h.update(chunk)
                                output.write(chunk)
                assert temporary.stat().st_size == size and h.hexdigest() == digest
                temporary.replace(target)
                for path in paths:
                    path.unlink()
                large.remove(specification)
                print('Verified', target.name, flush=True)
    verified = []
    for model in manifests:
        for item in model['files']:
            if not item['official_lfs_sha256']:
                continue
            target = ROOT/model['directory']/item['file']
            h = hashlib.sha256()
            with target.open('rb') as handle:
                for chunk in iter(lambda: handle.read(8*1024*1024), b''):
                    h.update(chunk)
            actual = h.hexdigest()
            assert actual == item['official_lfs_sha256']
            verified.append({'repo': model['repo'], 'file': item['file'], 'sha256': actual, 'matches': True})
    (ROOT/'weight_verification.json').write_text(json.dumps({'all_match': True, 'files': verified}, indent=2))


if __name__ == '__main__':
    main()
