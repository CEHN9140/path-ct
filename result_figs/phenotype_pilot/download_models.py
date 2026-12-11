"""Download only the public inference weights needed by the pilot."""
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['HF_HUB_DOWNLOAD_TIMEOUT'] = '120'
from huggingface_hub import snapshot_download, hf_hub_download

ROOT = Path(__file__).resolve().parent


def download_model(name):
    if name == 'merlin':
        return hf_hub_download('stanfordmimi/Merlin',
            'resnet_gpt2_best_stanford_report_generation_average_mtl.pt',
            revision='66dd07585de79e4d8d70d67806da88f3ccaa5a0c',
            local_dir=ROOT/'vendor/Merlin/merlin/models/checkpoints', token=False)
    repo, revision, directory = {
        'lingshu': ('lingshu-medical-mllm/Lingshu-7B', 'b98aecd41dfd9d7545a6b8e2f4743ae8471bd7a9', ROOT/'models/Lingshu-7B'),
        'radllama': ('StanfordAIMI/RadLLaMA-7b', 'bf6783d7d4a845159ebb6c2cccca0001cd1336cb', ROOT/'models/checkpoints'),
    }[name]
    return snapshot_download(repo, revision=revision, cache_dir=directory if name=='radllama' else ROOT/'models/cache',
        local_dir=directory if name=='lingshu' else None, token=False, max_workers=2,
        allow_patterns=['*.json','*.txt','*.model','*.py'] + (['*.safetensors'] if name=='lingshu' else []))


if __name__ == '__main__':
    with ThreadPoolExecutor(3) as pool:
        futures = {name: pool.submit(download_model, name) for name in ['lingshu','merlin','radllama']}
        for name, future in futures.items():
            print(name, future.result(), flush=True)
