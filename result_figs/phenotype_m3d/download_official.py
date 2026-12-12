"""Fetch only the authorized public M3D model and official example/source."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import requests

ROOT = Path(__file__).resolve().parent
REPO = 'GoodBaiBai88/M3D-LaMed-Phi-3-4B'
REVISION = '329bed510c2cff0ad3fe6f2a1a7075f45e2706e9'
SOURCE_REVISION = '63e72005a2304eda74579870239bfc7b04b0edae'


def fetch_part(task):
    url, start, end, path = task
    if path.exists() and path.stat().st_size == end - start + 1:
        return
    response = requests.get(url, headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=180)
    response.raise_for_status()
    assert response.status_code == 206
    assert response.headers['content-range'].startswith(f'bytes {start}-{end}/')
    with path.open('wb') as output:
        for chunk in response.iter_content(4*1024*1024):
            output.write(chunk)
    assert path.stat().st_size == end - start + 1
    print('part', path.name, flush=True)


def main():
    target = ROOT/'models/m3d'
    target.mkdir(parents=True, exist_ok=True)
    response = requests.get(f'https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true', timeout=60)
    response.raise_for_status()
    metadata = response.json()
    assert metadata['sha'] == REVISION
    (ROOT/'model_metadata.json').write_text(json.dumps(metadata, indent=2))
    records = []
    for item in metadata['siblings']:
        name = item['rfilename']
        if name in ('model.bin', 'mm_projector.bin'):
            continue
        if not name.endswith(('.py', '.json', '.model', '.txt', '.md', '.safetensors', '.bin')):
            continue
        path = target/name
        path.parent.mkdir(parents=True, exist_ok=True)
        size = item.get('size', 0)
        expected = item.get('lfs', {}).get('sha256')
        url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
        if not path.exists() or (size and path.stat().st_size != size):
            if size > 128*1024*1024:
                parts = target/'.parts'/name
                parts.mkdir(parents=True, exist_ok=True)
                tasks = [(url+f'?part={i}', start, min(size-1, start+128*1024*1024-1), parts/f'{i:04}.part')
                         for i, start in enumerate(range(0,size,128*1024*1024))]
                with ThreadPoolExecutor(12) as pool:
                    list(pool.map(fetch_part, tasks))
                with path.open('wb') as output:
                    for task in tasks:
                        with task[3].open('rb') as source:
                            shutil.copyfileobj(source, output)
                shutil.rmtree(parts)
            else:
                response = requests.get(url, timeout=120)
                response.raise_for_status()
                path.write_bytes(response.content)
        h = hashlib.sha256()
        with path.open('rb') as source:
            for chunk in iter(lambda:source.read(8*1024*1024), b''):
                h.update(chunk)
        digest = h.hexdigest()
        if expected:
            assert digest == expected, name
        records.append({'file': name, 'bytes':path.stat().st_size, 'sha256':digest, 'official_lfs_sha256':expected})
        print('verified', name, flush=True)
    archive = ROOT/'vendor/m3d.tar.gz'
    archive.parent.mkdir(exist_ok=True)
    if not archive.exists():
        response = requests.get(f'https://codeload.github.com/BAAI-DCAI/M3D/tar.gz/{SOURCE_REVISION}', timeout=180)
        response.raise_for_status()
        archive.write_bytes(response.content)
    with tarfile.open(archive) as source:
        source.extractall(ROOT/'vendor', filter='data')
    (ROOT/'revisions_manifest.json').write_text(json.dumps({'model_repo': REPO, 'model_revision':REVISION,
        'source_repo':'BAAI-DCAI/M3D', 'source_revision': SOURCE_REVISION, 'source_archive_sha256':hashlib.sha256(archive.read_bytes()).hexdigest(), 'files':records}, indent=2))


if __name__ == '__main__':
    main()
