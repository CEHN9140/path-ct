"""Download the explicitly authorized repositories; keep credentials out of artifacts."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil

from huggingface_hub import HfApi, get_token, hf_hub_download
import requests

ROOT=Path(__file__).resolve().parent


def fetch_part(task):
    url,start,end,path=task
    if path.exists() and path.stat().st_size==end-start+1:return path
    response=requests.get(url,headers={"Authorization":f"Bearer {get_token()}","Range":f"bytes={start}-{end}"},stream=True,timeout=120)
    response.raise_for_status()
    assert response.status_code==206 and response.headers['content-range'].startswith(f'bytes {start}-{end}/')
    with path.open('wb') as output:
        for chunk in response.iter_content(4*1024*1024):output.write(chunk)
    assert path.stat().st_size==end-start+1
    print('Downloaded',path.parent.name,path.name,flush=True)
    return path


def main():
    specifications=[('google/medgemma-1.5-4b-it','medgemma'),('MahmoodLab/CONCH','conch'),
                    ('General-Medical-AI/SlideChat_Weight','slidechat')]
    api=HfApi();api.whoami()
    manifests=[];large=[];tasks=[]
    manifest_path=ROOT/'authorized_model_manifest.json'
    frozen={m['repo']:m['revision'] for m in json.loads(manifest_path.read_text())} if manifest_path.exists() else {}
    for repo,local in specifications:
        info=api.model_info(repo,revision=frozen.get(repo),files_metadata=True)
        files=[]
        for item in info.siblings:
            name=item.rfilename
            include=(name=='stage2_pth/mp_rank_00_model_states.pt' or name=='README.md') if local=='slidechat' else (
                name.endswith(('.json','.model','.jinja','.txt','.md')) or
                (name.endswith('.safetensors') if local=='medgemma' else name=='pytorch_model.bin'))
            if not include:continue
            directory=ROOT/'models'/local;target=directory/name;target.parent.mkdir(parents=True,exist_ok=True)
            digest=item.lfs.sha256 if item.lfs else None
            files.append({'file':name,'bytes':item.size,'official_lfs_sha256':digest})
            if item.size>128*1024*1024:
                if target.exists() and target.stat().st_size==item.size:
                    assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
                    continue
                parts=directory/'.parts'/name.replace('/','_');parts.mkdir(parents=True,exist_ok=True)
                paths=[]
                for i,start in enumerate(range(0,item.size,128*1024*1024)):
                    end=min(item.size-1,start+128*1024*1024-1);path=parts/f'{i:04d}.part';paths.append(path)
                    tasks.append((f'https://huggingface.co/{repo}/resolve/{info.sha}/{name}?part={i}',start,end,path))
                large.append((target,paths,digest,item.size))
            else:
                hf_hub_download(repo,name,revision=info.sha,local_dir=directory)
        manifests.append({'repo':repo,'revision':info.sha,'directory':f'models/{local}','files':files})
        print('Prepared download',repo,info.sha,flush=True)
    (ROOT/'authorized_model_manifest.json').write_text(json.dumps(manifests,indent=2))
    with ThreadPoolExecutor(12) as pool:
        completed=set()
        for future in as_completed([pool.submit(fetch_part,t) for t in tasks]):
            completed.add(future.result())
            for target,paths,digest,size in list(large):
                if not set(paths)<=completed:continue
                temporary=target.with_suffix(target.suffix+'.assembling')
                h=hashlib.sha256()
                with temporary.open('wb') as output:
                    for path in paths:
                        with path.open('rb') as source:
                            for chunk in iter(lambda:source.read(8*1024*1024),b''):h.update(chunk);output.write(chunk)
                assert temporary.stat().st_size==size and h.hexdigest()==digest
                temporary.replace(target);shutil.rmtree(paths[0].parent)
                large.remove((target,paths,digest,size))
                print('Verified',target.name,flush=True)


if __name__=='__main__':
    main()
