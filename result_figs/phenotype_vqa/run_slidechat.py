"""Use official SlideChat components with a checked PyTorch attention kernel."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from accelerate import init_empty_weights
from mmengine.config import ConfigDict
from mmengine.logging.history_buffer import HistoryBuffer
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'vendor/SlideChat/xtuner/model'
sys.path.insert(0,str(SOURCE));sys.path.insert(0,str(SOURCE/'modules'))
from torchscale.model.LongNet import make_longnet_from_name
from torchscale.component import multihead_attention
from projector import ProjectorConfig, ProjectorModel

QUESTIONS={
    'path_architecture':'Describe the tissue architecture supported by this sequence of sampled H&E patches. '
        'Discuss visible evidence for nests, acini/tubules, papillary structures, solid sheets or another pattern, '
        'and mixed or normal tissue when applicable. Do not assume all patches are tumor or infer a cancer diagnosis.',
    'path_cytoplasm':'Describe the cytoplasm of the principal cell populations supported by this sequence of sampled H&E patches. '
        'Is it optically clear, eosinophilic, mixed, or not assessable? Describe the appearance and any apparent heterogeneity. '
        'Do not infer a cancer diagnosis or formal nuclear grade.',
}


def native_flash_attention(q,k,v,dropout=0.,bias=None,softmax_scale=None,is_causal=False):
    assert bias is None
    out,lse,*_=torch.ops.aten._scaled_dot_product_flash_attention(
        q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),dropout,is_causal,scale=softmax_scale)
    return out.transpose(1,2),lse


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--limit',type=int,default=10)
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--kidney-context',action='store_true');args=parser.parse_args()
    torch.manual_seed(20261212);torch.set_num_threads(4)
    assert json.loads((ROOT/'attention_kernel_check.json').read_text())['max_abs_output_error']<0.003
    multihead_attention.flash_attn_func=native_flash_attention
    checkpoint=ROOT/'models/slidechat/stage2_pth/mp_rank_00_model_states.pt'
    # The verified official checkpoint contains training metadata with these types.
    with torch.serialization.safe_globals([ConfigDict,HistoryBuffer,getattr,np.ndarray,np.dtype,
            np._core.multiarray.scalar,np._core.multiarray._reconstruct,np.dtypes.Float64DType,np.dtypes.Int64DType]):
        data=torch.load(checkpoint,map_location='cpu',mmap=True,weights_only=True)
    state=data['module']
    config=AutoConfig.from_pretrained(ROOT/'models/qwen25_config',local_files_only=True)
    with init_empty_weights():
        llm=AutoModelForCausalLM.from_config(config,dtype=torch.float16,attn_implementation='sdpa')
    encoder=make_longnet_from_name('LongNet_2_layers_512_dim').half()
    projector=ProjectorModel(ProjectorConfig(visual_hidden_size=512,llm_hidden_size=config.hidden_size,depth=2)).half()
    counts={}
    for prefix,model in [('llm.',llm),('LongNet_encoder.',encoder),('projector.',projector)]:
        weights={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        model.load_state_dict(weights,strict=True,assign=True);counts[prefix]=len(weights)
        model.to(device='cuda',dtype=torch.float16).eval()
    assert sum(counts.values())==len(state),(counts,len(state))
    del state,data
    tokenizer=AutoTokenizer.from_pretrained(ROOT/'models/qwen25_config',local_files_only=True)
    view='kidney_context' if args.kidney_context else 'conch_sequence'
    output=ROOT/'results'/('slidechat_kidney_context' if args.kidney_context else 'slidechat')
    output.mkdir(parents=True,exist_ok=True)
    (output/'deployment.json').write_text(json.dumps({'model':'SlideChat stage2','strict_loaded_parameter_keys':counts,
        'attention_kernel':'PyTorch native flash output and logsumexp; small numerical check recorded separately',
        'longnet_input_permutation':'N,1,512 as in official evaluate_chat_hook.py',
        'precision':'float16','max_new_tokens':512,'do_sample':False,
        'input_scope':'all existing candidate coordinates expanded to 256um fields; not complete whole-slide tissue'},indent=2))
    aids=[c['analysis_id'] for c in json.loads((ROOT/'inputs_manifest.json').read_text())['cases']]
    tasks=[(aid,q,'actual') for aid in aids[args.start:args.start+args.limit] for q in QUESTIONS]
    tasks.extend(('P001',q,'blank') for q in QUESTIONS)
    for aid,question,condition in tasks:
        path=output/f'{aid}_{question}_{condition}.json'
        if path.exists():continue
        feature_path=ROOT/'conch_features'/f"{aid}{'_blank' if condition=='blank' else ''}.npy"
        # Wait for each complete feature file; extractor writes metadata after the array.
        while not (ROOT/'conch_features'/f'{aid}.json').exists():time.sleep(5)
        array=np.load(feature_path)
        prompt=(('The sampled tissue is from the kidney. This does not specify a diagnosis. ' if args.kidney_context else '')+
                QUESTIONS[question]+' State uncertainty explicitly; if content or scale is inadequate say not assessable '
                'rather than claiming absence. You cannot directly refer to patch coordinates from this interface; '
                'do not invent patch indices. Answer in English in at most 160 words, describing observation and limitations. '
                'No JSON or molecular subtype prediction.')
        prefix='<|im_start|>user\n';suffix='\n'+prompt+'<|im_end|>\n<|im_start|>assistant\n'
        before=torch.tensor([tokenizer.encode(prefix)],device='cuda')
        after=torch.tensor([tokenizer.encode(suffix,add_special_tokens=False)],device='cuda')
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            # Match the original evaluation's permutation, without an architectural correction.
            visual=encoder(src_tokens=None,token_embeddings=torch.from_numpy(array).cuda().unsqueeze(0).permute(1,0,2))['encoder_out']
            visual=projector(visual.permute(1,0,2))
            embed=llm.get_input_embeddings()
            inputs=torch.cat([embed(before),visual,embed(after)],dim=1)
            generated=llm.generate(inputs_embeds=inputs,attention_mask=torch.ones(inputs.shape[:2],device='cuda',dtype=torch.long),
                                   do_sample=False,max_new_tokens=512,use_cache=True,pad_token_id=tokenizer.eos_token_id)
        response=tokenizer.decode(generated[0],skip_special_tokens=True)
        record={'analysis_id':aid,'model':'slidechat','question':question,'condition':condition,'input_view_set':view,
                'raw_response':response,'prompt':prompt,'prefix':prefix,'suffix':suffix,
                'feature_file':str(feature_path.relative_to(ROOT)),'feature_shape':list(array.shape),
                'feature_sha256':hashlib.sha256(feature_path.read_bytes()).hexdigest(),
                'elapsed_seconds':time.monotonic()-start,'generated_tokens':generated.shape[1],
                'hit_token_limit':generated.shape[1]==512,'review_status':'unreviewed_model_output'}
        path.write_text(json.dumps(record,indent=2));print(path.name,f"seconds={record['elapsed_seconds']:.1f}",flush=True)
        del inputs,visual,generated
        torch.cuda.empty_cache()


if __name__=='__main__':
    main()
