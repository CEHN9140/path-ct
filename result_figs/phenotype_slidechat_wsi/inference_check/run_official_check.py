"""Execute upstream test_full.main with local stage-2 loading and diagnostic hooks."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from accelerate import init_empty_weights
import h5py
from mmengine.config import ConfigDict
from mmengine.logging.history_buffer import HistoryBuffer
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

OUT = Path(__file__).resolve().parent
PILOT = OUT.parent
RUNTIME = PILOT.parent / "phenotype_vqa"
UPSTREAM = RUNTIME / "vendor/SlideChat"
sys.path.insert(0, str(UPSTREAM))
from xtuner.model import LLaVAModel
from xtuner.tools import test_full as upstream
from xtuner.utils import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX, PROMPT_TEMPLATE

CASES = ["T1_official", "T2_WSI-01", "T3_WSI-02", "T4_blank"]
QUESTION = "Describe the histological features of this slide."


def statistics(tensor):
    x = tensor.detach().float()
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), mean=float(x.mean()), std=float(x.std(correction=0)),
                min=float(x.min()), max=float(x.max()), rms=float(x.square().mean().sqrt()),
                finite_fraction=float(x.isfinite().float().mean()))


def difference(a, b):
    dif = a.float()-b.float()
    norm = torch.linalg.vector_norm(dif)
    return dict(l2=float(norm), rms=float(dif.square().mean().sqrt()), max_abs=float(dif.abs().max()),
                relative_to_real=float(norm/torch.linalg.vector_norm(a.float())))


def sequence_summary(tensor):
    if tensor is None:
        return None
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype), min=int(tensor.min()), max=int(tensor.max()),
                sequential=bool(torch.equal(tensor.reshape(-1), torch.arange(tensor.numel(),device=tensor.device))),
                all_one=bool(tensor.eq(1).all()))


def main():
    torch.set_num_threads(4)
    torch.manual_seed(20261213)
    checkpoint = RUNTIME / "models/slidechat/stage2_pth/mp_rank_00_model_states.pt"
    config_path = UPSTREAM / "xtuner/configs/slidechat/stage_2.py"
    tokenizer_path = RUNTIME / "models/qwen25_config"
    original_tokenizer = AutoTokenizer.from_pretrained
    old_tokenizer = original_tokenizer(tokenizer_path,local_files_only=True)

    def local_tokenizer(path, *args, **kwargs):
        assert str(path) == "Qwen/Qwen2.5-7B-Instruct"
        return original_tokenizer(tokenizer_path,*args,local_files_only=True,**kwargs)

    with TemporaryDirectory(prefix="slidechat-official-") as temp:
        temp = Path(temp)
        demo = json.loads((UPSTREAM/"dataset/train_data_example.json").read_text())[1]
        demo_question = demo["conversations"][0]["value"]
        input_files = [UPSTREAM/"dataset/WSI_feat"/demo["image"][0]]
        records = []
        for name in ("WSI-01","WSI-02","blank"):
            source = PILOT/"inputs"/f"{name}.npy"
            data = np.load(source)
            target = temp/f"{name}.h5"
            with h5py.File(target,"w") as f:
                f.create_dataset("features",data=data)
            input_files.append(target)
        questions = [demo_question.removesuffix("\n<image>")] + [QUESTION]*3
        cases = [dict(ID=name,Question=q,case_name=[str(f)]) for name,q,f in zip(CASES,questions,input_files)]
        input_json = temp/"cases.json"
        input_json.write_text(json.dumps(cases))
        raw = {}
        refs = {}
        kernel_checks = []
        tensor_stats = {}
        weights = {}
        previous = {}
        current = None

        def measure(stage, tensor):
            tensor_stats[current][stage] = statistics(tensor)
            if current==CASES[-1]:
                for name, stages in refs.items():
                    if stage in stages:
                        previous.setdefault(name,{})[stage] = difference(stages.pop(stage),tensor.cpu())
            if current in CASES[1:3]:
                refs.setdefault(current,{})[stage] = tensor.detach().cpu()

        def native_flash(q,k,v,dropout=0.,bias=None,softmax_scale=None,is_causal=False):
            assert bias is None and dropout==0 and not is_causal
            out,lse,*_ = torch.ops.aten._scaled_dot_product_flash_attention(
                q.transpose(1,2),k.transpose(1,2),v.transpose(1,2),dropout,is_causal,scale=softmax_scale)
            key = (current,list(q.shape),list(k.shape))
            if not any((d["case"],d["q_shape"],d["k_shape"])==key for d in kernel_checks):
                length = min(q.shape[1],8)
                scale = softmax_scale if softmax_scale is not None else q.shape[-1]**-.5
                query,k0,v0 = [x[0].transpose(0,1).float() for x in (q,k,v)]
                scores = (query[:,:length] @ k0.transpose(1,2))*scale
                expected = scores.softmax(-1) @ v0
                kernel_checks.append(dict(case=current,q_shape=list(q.shape),k_shape=list(k.shape),
                    compared_rows=length,output_max_abs=float((out[0,:,:length].float()-expected).abs().max()),
                    lse_max_abs=float((lse[0,:,:length].float()-scores.logsumexp(-1)).abs().max())))
            return out.transpose(1,2),lse

        actual_build = upstream.build_image_tensor
        def build_features(paths,**kwargs):
            nonlocal current
            current = CASES[input_files.index(Path(paths[0]))]
            tensor_stats[current] = {}
            image = actual_build(paths,**kwargs)
            measure("conch_input",image)
            return image

        official_merge = upstream.prepare_inputs_labels_for_multimodal
        def record_merge(*args,**kwargs):
            result = official_merge(*args,**kwargs)
            ids = kwargs["input_ids"]
            image = kwargs["pixel_values"]
            old_prefix = "<|im_start|>user\n"
            old_suffix = "\n"+questions[CASES.index(current)]+"<|im_end|>\n<|im_start|>assistant\n"
            a = old_tokenizer.encode(old_prefix)
            b = old_tokenizer.encode(old_suffix,add_special_tokens=False)
            old = torch.tensor([a+b],device=ids.device)
            embedding = kwargs["llm"].get_input_embeddings()(old)
            old_embedding = torch.cat((embedding[:,:len(a)],image,embedding[:,len(a):]),dim=1)
            packed = result["inputs_embeds"]
            locations = torch.where(ids[0]==IMAGE_TOKEN_INDEX)[0].tolist()
            raw.setdefault(current,{})["input"] = dict(
                image_marker_offsets=locations, text_token_ids=ids[0].tolist(),
                matches_4d2a03d3_manual_text_ids=ids[0].tolist()==a+[IMAGE_TOKEN_INDEX]+b,
                matches_4d2a03d3_manual_embeddings=torch.equal(old_embedding,packed),
                merges_visual_tokens_exactly=torch.equal(packed[:,locations[0]:locations[0]+image.shape[1]],image),
                multimodal_kwargs=sorted(result), merged_shape=list(packed.shape),
                position_ids=sequence_summary(result["position_ids"]), attention_mask=sequence_summary(result["attention_mask"]))
            return result

        def read_state(path):
            assert Path(path).resolve()==checkpoint
            safe = [ConfigDict,HistoryBuffer,getattr,np.ndarray,np.dtype,np._core.multiarray.scalar,
                    np._core.multiarray._reconstruct,np.dtypes.Float64DType,np.dtypes.Int64DType]
            with torch.serialization.safe_globals(safe):
                state = torch.load(path,map_location="cpu",weights_only=True,mmap=True)["module"]
            weights["total_state_keys"] = len(state)
            return state

        def inference_runner(cfg):
            assert cfg.SYSTEM=="" and cfg.model.train_stage=="2"
            llm_cfg = AutoConfig.from_pretrained(tokenizer_path,local_files_only=True)
            with init_empty_weights():
                llm = AutoModelForCausalLM.from_config(llm_cfg,dtype=torch.float16,attn_implementation="sdpa")
            model = LLaVAModel(llm=llm,freeze_llm=cfg.model.freeze_llm,train_stage=cfg.model.train_stage,
                               pretrained_pth=None,use_activation_checkpointing=False)
            for layer in model.LongNet_encoder.layers:
                layer.self_attn.attention_ops.__func__.__globals__["flash_attn_func"] = native_flash
            load = model.load_state_dict
            def strict_load(state,strict=False):
                status = load(state,strict=True,assign=True)
                weights.update(upstream_requested_strict=strict,strict_checked=True,
                               missing_keys=list(status.missing_keys),unexpected_keys=list(status.unexpected_keys))
                return status
            model.load_state_dict = strict_load
            model.LongNet_encoder.register_forward_hook(lambda module,args,out:measure("longnet_output",out["encoder_out"]))
            model.projector.register_forward_hook(lambda module,args,out:measure("projector_output",out))
            gen = llm.generate
            def run_generation(*args,**kwargs):
                row = raw[current]
                spec = kwargs["generation_config"]
                row["generation"] = dict(max_new_tokens=spec.max_new_tokens,do_sample=spec.do_sample,
                    pad_token=spec.pad_token_id,eos_token=spec.eos_token_id,use_cache=kwargs["use_cache"],
                    stop_strings=upstream.PROMPT_TEMPLATE.qwen_chat.get("STOP_WORDS",[]))
                def hook(module,args,fkwargs,output):
                    if "prefill" in row:
                        return
                    logits = output.logits[0,-1].detach().float()
                    measure("first_next_token_logits",logits)
                    values, indices = logits.topk(5)
                    row["prefill"] = dict(position_ids=sequence_summary(fkwargs.get("position_ids")),
                        attention_mask=sequence_summary(fkwargs.get("attention_mask")),
                        logit_vocabulary=logits.numel(),
                        top5=[dict(token_id=i,text=old_tokenizer.decode([i]),logit=v)
                              for i,v in zip(indices.tolist(),values.tolist())])
                with llm.register_forward_hook(hook,with_kwargs=True):
                    answer = gen(*args,**kwargs)
                ids = answer.sequences[0].tolist()
                row.update(case=current,question=questions[CASES.index(current)],token_ids=ids,
                    raw_text=old_tokenizer.decode(ids),text_without_special_tokens=old_tokenizer.decode(ids,skip_special_tokens=True),
                    finish_reason=("eos_token" if ids[-1]==spec.eos_token_id else
                                   "max_new_tokens" if len(ids)==spec.max_new_tokens else "stopping_criteria"),
                    input_source=input_files[0].name if current==CASES[0] else cases[CASES.index(current)]["case_name"][0].split("/")[-1])
                row["stages"] = tensor_stats[current]
                with (OUT/"raw_results.jsonl").open("a") as stream:
                    stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                return answer
            llm.generate = run_generation
            return SimpleNamespace(model=model,cfg={"SYSTEM":cfg.SYSTEM,"sample_type":cfg.sample_type})

        opts = [str(upstream.__file__),str(config_path),"--checkpoint",str(checkpoint),
                "--test_json",str(input_json),"--test_output_csv",str(temp/"official_output.csv")]
        (OUT/"raw_results.jsonl").write_text("")
        with patch.object(sys,"argv",opts), patch.object(upstream.Runner,"from_cfg",side_effect=inference_runner), \
             patch.object(upstream,"guess_load_checkpoint",side_effect=read_state), \
             patch.object(upstream.AutoTokenizer,"from_pretrained",side_effect=local_tokenizer), \
             patch.object(upstream,"build_image_tensor",side_effect=build_features), \
             patch.object(upstream,"prepare_inputs_labels_for_multimodal",side_effect=record_merge):
            upstream.main()
        assert list(raw)==CASES and all("prefill" in row for row in raw.values())
        audit = dict(official_sample_id=demo["id"],official_question_original_with_placeholder=demo_question,
            official_reference_answer=demo["conversations"][1]["value"],weights=weights,raw_source_sha256={
                "test_full":hashlib.sha256(Path(upstream.__file__).read_bytes()).hexdigest(),
                "stage2_config":hashlib.sha256(config_path.read_bytes()).hexdigest()},
            control_differences=previous,
            flash_attention_compatibility=kernel_checks,hardware=torch.cuda.get_device_name(),
            model_input_marker=DEFAULT_IMAGE_TOKEN,template_system_empty=True,
            no_new_patch_extraction=True,runtime={"torch":torch.__version__,"qwen_attention":"sdpa"})
        (OUT/"diagnostics.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
