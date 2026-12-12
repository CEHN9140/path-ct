"""Run frozen true-case inputs with the existing fixed M3D checkpoint, loaded once."""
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

ROOT=Path(__file__).resolve().parent

def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--model',type=Path,default=ROOT.parent/'phenotype_m3d/models/m3d')
 parser.add_argument('--vqa-space',action='store_true',help='Sensitivity: official Bench VQA uses one ASCII space after image tokens')
 args=parser.parse_args()
 suffix='_vqa_space' if args.vqa_space else ''
 random.seed(42);np.random.seed(42);torch.manual_seed(42);torch.cuda.manual_seed_all(42)
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 questions={
 'open':'Describe the visible morphology of the right renal mass in this CT volume. Focus on its boundary, internal attenuation or composition, and relationship to the renal contour. State what cannot be assessed from this single volume.',
 'boundary':'For the right renal mass, is the visible boundary well-defined or ill-defined? Describe the image evidence briefly. Answer indeterminate if the boundary cannot be assessed.',
 'composition':'For the right renal mass, describe the visible internal attenuation and whether the mass appears predominantly solid or cystic. Answer indeterminate if it cannot be assessed. Do not infer enhancement dynamics or histologic necrosis from this single volume.',
 'growth':'For the right renal mass, describe its relation to the renal contour: entirely endophytic, less than 50% exophytic, or at least 50% exophytic. Give brief visual evidence, or answer indeterminate if the kidney contour or mass is insufficiently visible.'}
 packages=['torch','transformers','tokenizers','monai','einops','accelerate','numpy','safetensors','sentencepiece','huggingface-hub']
 runtime={'model_revision':'329bed510c2cff0ad3fe6f2a1a7075f45e2706e9','source_revision':'63e72005a2304eda74579870239bfc7b04b0edae','python':platform.python_version(),'packages':{x:importlib.metadata.version(x) for x in packages},'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES'),'gpu':torch.cuda.get_device_name(0),'cuda_runtime':torch.version.cuda,'attention_implementation':'eager','dtype':'bfloat16','generation':{'do_sample':False,'max_new_tokens':256,'seed':42},'scope':'exploratory single-volume visible morphology; patient-only expert linkage; no accuracy denominator; no subtype, genomic data or expert answer in prompts'}
 tokenizer=AutoTokenizer.from_pretrained(args.model,model_max_length=512,padding_side='right',use_fast=False,trust_remote_code=True,local_files_only=True)
 start=time.monotonic()
 model,loading=AutoModelForCausalLM.from_pretrained(args.model,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},trust_remote_code=True,local_files_only=True,output_loading_info=True,attn_implementation='eager')
 model.eval();runtime['load_seconds']=time.monotonic()-start
 runtime['loading_info']={k:[str(v) for v in vals] for k,vals in loading.items()}
 assert not any(runtime['loading_info'].values()),runtime['loading_info']
 runtime['model_class']=type(model).__name__;runtime['parameter_count']=sum(p.numel() for p in model.parameters())
 (ROOT/f'runtime_manifest{suffix}.json').write_text(json.dumps(runtime,indent=2))
 results=[]
 for inp in json.loads((ROOT/'inputs_manifest.json').read_text()):
  a=np.load(ROOT/inp['file'],allow_pickle=False);assert hashlib.sha256(a.tobytes()).hexdigest()==inp['array_sha256']
  image=torch.from_numpy(a).unsqueeze(0).to(device='cuda',dtype=torch.bfloat16)
  for field,q in questions.items():
   prompt='<im_patch>'*256+(' ' if args.vqa_space else '')+q
   ids=tokenizer(prompt,return_tensors='pt')['input_ids'].to('cuda')
   start=time.monotonic()
   with torch.inference_mode():out=model.generate(image,ids,max_new_tokens=256,do_sample=False)
   torch.cuda.synchronize()
   row={'analysis_id':inp['analysis_id'],'view':inp['view'],'question_id':field,'question':q,'full_prompt':prompt,'input_file':inp['file'],'input_array_sha256':inp['array_sha256'],'tensor_shape':list(image.shape),'tensor_bfloat16_bytes_sha256':hashlib.sha256(image.cpu().view(torch.uint8).numpy().tobytes()).hexdigest(),'input_token_ids':ids.cpu().tolist(),'output_token_ids':out.cpu().tolist(),'raw_text':tokenizer.batch_decode(out,skip_special_tokens=True),'raw_text_with_special_tokens':tokenizer.batch_decode(out,skip_special_tokens=False),'generation_seconds':time.monotonic()-start,'peak_cuda_memory_allocated_bytes':torch.cuda.max_memory_allocated(),'reference_alignment':'patient_only_not_scan_or_target_gold','evaluation':'not_evaluable'}
   results.append(row);(ROOT/f'raw_results{suffix}.json').write_text(json.dumps(results,indent=2))
   print(json.dumps({k:row[k] for k in ['analysis_id','view','question_id','raw_text','generation_seconds']}),flush=True)
 print('Completed',len(results),'tasks',flush=True)

if __name__=='__main__':main()
