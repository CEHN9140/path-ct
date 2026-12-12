"""Run a fixed caption on the untouched official M3D example, without patient data."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zero-control', action='store_true')
    args = parser.parse_args()
    prefix = 'zero_control' if args.zero_control else 'official_example'
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    model_path = ROOT/'models/m3d'
    image_path = ROOT/'inputs/example_03.npy'
    image_np = np.load(image_path, allow_pickle=False)
    assert image_np.shape == (1,32,256,256)
    assert np.isfinite(image_np).all()
    if args.zero_control:
        image_np = np.zeros_like(image_np)
    question = 'Can you provide a caption consists of findings for this medical image?'
    packages = ['torch', 'transformers', 'tokenizers', 'monai', 'einops', 'accelerate', 'numpy', 'safetensors', 'sentencepiece', 'huggingface-hub']
    record = {'scope':'official example technical smoke test only; no patient data or morphology accuracy assessment',
        'model_revision':'329bed510c2cff0ad3fe6f2a1a7075f45e2706e9',
        'source_revision':'63e72005a2304eda74579870239bfc7b04b0edae',
        'python':platform.python_version(), 'packages':{name:importlib.metadata.version(name) for name in packages},
        'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'), 'gpu':torch.cuda.get_device_name(0),
        'cuda_runtime':torch.version.cuda, 'question':question, 'prompt_prefix':'<im_patch>'*256,
        'input':{'file':str(image_path.relative_to(ROOT)), 'sha256':hashlib.sha256(image_path.read_bytes()).hexdigest(),
            'shape':list(image_np.shape), 'dtype':str(image_np.dtype), 'is_zero_control':args.zero_control,
            'array_c_order_sha256':hashlib.sha256(image_np.tobytes(order='C')).hexdigest(), 'min':float(image_np.min()),
            'max':float(image_np.max()), 'processing':('replace original array by zeros_like; no anatomy remains; ' if args.zero_control else 'untouched original npy; ')+'torch.from_numpy then unsqueeze(0); cast bfloat16; no resize/normalization'},
        'generation':{'max_new_tokens':256,'do_sample':False,'seed':42},'dtype':'bfloat16','attention_implementation':'eager'}
    (ROOT/('zero_control_runtime_manifest.json' if args.zero_control else 'runtime_manifest.json')).write_text(json.dumps(record,indent=2))
    tokenizer = AutoTokenizer.from_pretrained(model_path, model_max_length=512,padding_side='right',use_fast=False,
        trust_remote_code=True, local_files_only=True)
    start = time.monotonic()
    model, loading = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16,
        device_map={'':'cuda:0'},trust_remote_code=True,local_files_only=True,output_loading_info=True,
        attn_implementation='eager')
    model.eval()
    loading = {k:[str(item) for item in v] for k,v in loading.items()}
    (ROOT/('zero_control_loading_info.json' if args.zero_control else 'loading_info.json')).write_text(json.dumps(loading,indent=2))
    assert not loading['missing_keys'] and not loading['unexpected_keys'] and not loading['mismatched_keys'] and not loading['error_msgs'], loading
    record['load_seconds'] = time.monotonic()-start
    record['model_class'] = type(model).__name__
    record['model_training'] = model.training
    record['parameter_count'] = sum(p.numel() for p in model.parameters())
    input_ids = tokenizer(record['prompt_prefix']+question,return_tensors='pt')['input_ids'].to('cuda')
    record['input_token_ids'] = input_ids.cpu().tolist()
    record['image_patch_token_id'] = tokenizer.convert_tokens_to_ids('<im_patch>')
    image = torch.from_numpy(image_np).unsqueeze(0).to(device='cuda',dtype=torch.bfloat16)
    record['input']['bfloat16_tensor_bytes_sha256'] = hashlib.sha256(image.detach().cpu().view(torch.uint8).numpy().tobytes(order='C')).hexdigest()
    record['input']['tensor_shape'] = list(image.shape)
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(image,input_ids,max_new_tokens=256,do_sample=False)
    torch.cuda.synchronize()
    record['generation_seconds'] = time.monotonic()-start
    record['output_token_ids'] = output.cpu().tolist()
    record['raw_answer'] = tokenizer.batch_decode(output,skip_special_tokens=True)
    record['output_with_special_tokens'] = tokenizer.batch_decode(output,skip_special_tokens=False)
    record['peak_cuda_memory_allocated_bytes'] = torch.cuda.max_memory_allocated()
    record['status'] = 'success'
    (ROOT/(prefix+'_result.json')).write_text(json.dumps(record,indent=2))
    print(json.dumps({'status':record['status'],'raw_answer':record['raw_answer'], 'generation_seconds':record['generation_seconds']},indent=2),flush=True)


if __name__ == '__main__':
    main()
