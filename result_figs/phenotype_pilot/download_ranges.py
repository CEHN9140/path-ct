"""Resume public checkpoint downloads in parallel byte ranges, verifying LFS hashes."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import shutil
import requests

ROOT = Path(__file__).resolve().parent


def fetch_part(task):
    url, start, end, path = task
    expected = end-start+1
    if path.exists() and path.stat().st_size == expected:
        return path
    response = requests.get(url, headers={"Range":f"bytes={start}-{end}"}, stream=True, timeout=120)
    assert response.status_code == 206, (response.status_code, path.name)
    assert response.headers['content-range'].startswith(f'bytes {start}-{end}/')
    with path.open('wb') as output:
        for chunk in response.iter_content(4*1024*1024):output.write(chunk)
    assert path.stat().st_size == expected
    print(f'Completed {path.parent.name}/{path.name}',flush=True)
    return path


def assemble_file(specification):
    target,prefix,parts,digest,size = specification
    temporary=target.with_suffix(target.suffix+'.assembling')
    with temporary.open('wb') as output:
        for source in ([prefix] if prefix else [])+parts:
            with source.open('rb') as input_file:shutil.copyfileobj(input_file,output,8*1024*1024)
    assert temporary.stat().st_size==size
    h=hashlib.sha256()
    with temporary.open('rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''):h.update(chunk)
    assert h.hexdigest()==digest,(target.name,'LFS SHA256 mismatch')
    temporary.replace(target)
    shutil.rmtree(parts[0].parent)
    if prefix:prefix.unlink()
    print('Verified',target.name,flush=True)


if __name__ == '__main__':
    models = [
        ('lingshu-medical-mllm/Lingshu-7B','b98aecd41dfd9d7545a6b8e2f4743ae8471bd7a9',ROOT/'models/Lingshu-7B'),
        ('stanfordmimi/Merlin','66dd07585de79e4d8d70d67806da88f3ccaa5a0c',ROOT/'vendor/Merlin/merlin/models/checkpoints')]
    tasks, files = [], []
    for repo, revision, directory in models:
        response = requests.get(f'https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true',timeout=60)
        response.raise_for_status()
        for item in response.json():
            name = item['path']
            if not (name.endswith('.safetensors') or name=='resnet_gpt2_best_stanford_report_generation_average_mtl.pt'):
                continue
            target = directory/name
            if target.exists() and target.stat().st_size==item['size']:continue
            candidates = list((directory/'.cache/huggingface/download').glob('*.'+item['lfs']['oid']+'.incomplete'))
            prefix = max(candidates,key=lambda p:p.stat().st_size) if candidates else None
            start = prefix.stat().st_size if prefix else 0
            parts = directory/'.range_parts'/name/str(start);parts.mkdir(parents=True,exist_ok=True)
            paths = []
            for index, offset in enumerate(range(start,item['size'],256*1024*1024)):
                end=min(offset+256*1024*1024,item['size'])-1
                path=parts/f'{index:04d}.part';paths.append(path)
                url=f'https://huggingface.co/{repo}/resolve/{revision}/{name}?part={index}'
                tasks.append((url,offset,end,path))
            files.append((target,prefix,paths,item['lfs']['oid'],item['size']))
            print(f'Resume {name}: {start/1e9:.2f}/{item["size"]/1e9:.2f} GB',flush=True)
    with ThreadPoolExecutor(12) as pool:
        futures=[pool.submit(fetch_part,task) for task in tasks]
        completed = set()
        for future in as_completed(futures):
            completed.add(future.result())
            for specification in list(files):
                if set(specification[2]) <= completed:
                    assemble_file(specification)
                    files.remove(specification)
