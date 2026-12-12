"""Run the pinned local SlideChat stage-2 release on ten anonymized WSI feature inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from accelerate import init_empty_weights
from mmengine.config import ConfigDict
from mmengine.logging.history_buffer import HistoryBuffer
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent / "phenotype_vqa"
WORK = HERE / "inputs"
sys.path.insert(0,str(RUNTIME))
from run_slidechat import native_flash_attention, make_longnet_from_name, multihead_attention, ProjectorConfig, ProjectorModel

PILOT = [f"WSI-{i:02d}" for i in range(1,11)]


def load():
    kernel = json.loads((RUNTIME/"attention_kernel_check.json").read_text())
    assert kernel["max_abs_output_error"]<.003
    multihead_attention.flash_attn_func = native_flash_attention
    checkpoint = RUNTIME/"models/slidechat/stage2_pth/mp_rank_00_model_states.pt"
    with torch.serialization.safe_globals([ConfigDict,HistoryBuffer,getattr,np.ndarray,np.dtype,
           np._core.multiarray.scalar,np._core.multiarray._reconstruct,np.dtypes.Float64DType,np.dtypes.Int64DType]):
        state = torch.load(checkpoint,map_location="cpu",mmap=True,weights_only=True)["module"]
    config = AutoConfig.from_pretrained(RUNTIME/"models/qwen25_config",local_files_only=True)
    with init_empty_weights():
        llm = AutoModelForCausalLM.from_config(config,dtype=torch.float16,attn_implementation="sdpa")
    encoder = make_longnet_from_name("LongNet_2_layers_512_dim").half()
    projector = ProjectorModel(ProjectorConfig(visual_hidden_size=512,llm_hidden_size=config.hidden_size,depth=2)).half()
    counts = {}
    for prefix, model in [("llm.",llm),("LongNet_encoder.",encoder),("projector.",projector)]:
        params = {k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
        model.load_state_dict(params,strict=True,assign=True)
        counts[prefix] = len(params)
        model.cuda().half().eval()
    assert sum(counts.values())==len(state)
    tokenizer = AutoTokenizer.from_pretrained(RUNTIME/"models/qwen25_config",local_files_only=True)

    manifest = json.loads((RUNTIME/"authorized_weight_verification.json").read_text())
    verified = [x for x in manifest["files"] if x["repo"] in (
        "General-Medical-AI/SlideChat_Weight","MahmoodLab/CONCH","MahmoodLab/CONCH-v1")]
    (HERE/"pilot_runtime.json").write_text(json.dumps({
        "model":"General-Medical-AI/SlideChat_Weight stage2",
        "verified_weight_records_from_prior_download":verified,
        "checkpoint_bytes":checkpoint.stat().st_size,
        "pinned_sources":json.loads((RUNTIME/"vendor_source_manifest.json").read_text()),
        "strict_weight_counts":counts,"device":torch.cuda.get_device_name(),
        "torch":torch.__version__,"dtype":"float16","max_new_tokens":512,
        "layout":"public WSI test_full.py layout N,1,512 for LongNet then transpose",
        "attention":"PyTorch native flash kernel with prior small-tensor verification",
    },indent=2)+"\n")
    return llm,encoder,projector,tokenizer


def reply(name, llm, encoder, projector, tokenizer, prompt):
    path = WORK/f"{name}.npy"
    features = np.load(path)
    source = "WSI-01" if name=="blank" else name
    meta = json.loads((WORK/f"{source}.json").read_text())
    assert features.shape == (meta["selected_tiles"],512)
    prefix = "<|im_start|>user\n"
    suffix = "\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n"
    before = torch.tensor([tokenizer.encode(prefix)],device="cuda")
    after = torch.tensor([tokenizer.encode(suffix,add_special_tokens=False)],device="cuda")
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        image = torch.from_numpy(features).cuda().half().unsqueeze(0)
        visual = encoder(src_tokens=None,token_embeddings=image.permute(1,0,2))["encoder_out"]
        visual = projector(visual.permute(1,0,2))
        embed = llm.get_input_embeddings()
        inputs = torch.cat((embed(before),visual,embed(after)),dim=1)
        tokens = llm.generate(inputs_embeds=inputs,attention_mask=torch.ones(inputs.shape[:2],device="cuda",dtype=torch.long),
                              do_sample=False,max_new_tokens=512,use_cache=True,pad_token_id=tokenizer.eos_token_id)
    ids = tokens[0].tolist()
    return {
        "pilot_id":name,"condition":"same_length_white_control" if name=="blank" else "wsi",
        "prompt":prompt,"raw_response":tokenizer.decode(ids,skip_special_tokens=True),
        "generated_token_ids":ids,"generated_tokens":len(ids),"hit_token_limit":len(ids)==512,
        "visual_tokens":int(visual.shape[1]),"feature_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
        "coordinates_sha256":None if name=="blank" else hashlib.sha256((WORK/f"{source}_coords.npy").read_bytes()).hexdigest(),
        "input_provenance":meta if name!="blank" else {"matched_wsi_id":source,"white_tiles":len(features)},
        "peak_gpu_gib":round(torch.cuda.max_memory_allocated()/2**30,2),"seconds":round(time.monotonic()-start,2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-minutes",type=int,default=20)
    args = parser.parse_args()
    torch.set_num_threads(4)
    prompt = (HERE/"prompt_en.txt").read_text().rstrip("\n")
    results = {}
    files = {
        "wsi":HERE/"wsi_pilot_descriptions.jsonl",
        "same_length_white_control":HERE/"image_dependence_control.jsonl",
    }
    for path in files.values():
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                assert row["prompt"]==prompt
                results[row["pilot_id"]] = row
    targets = PILOT+["blank"]
    models = load()
    deadline = time.monotonic()+60*args.wait_minutes
    while any(key not in results for key in targets):
        ready = [key for key in targets if key not in results and (WORK/f"{key}.npy").is_file()
                 and (WORK/f"{'WSI-01' if key=='blank' else key}.json").is_file()]
        if not ready:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Feature files still pending: {sorted(set(targets)-results.keys())}")
            time.sleep(3)
            continue
        for key in ready:
            row = reply(key,*models,prompt)
            results[key] = row
            with files[row["condition"]].open("a") as stream:
                stream.write(json.dumps(row,ensure_ascii=False)+"\n")
            print(key,row["visual_tokens"],row["generated_tokens"],row["seconds"],flush=True)
    for condition,path in files.items():
        rows = [results[key] for key in targets if results[key]["condition"]==condition]
        path.write_text("".join(json.dumps(row,ensure_ascii=False)+"\n" for row in rows))


if __name__=="__main__":
    main()
