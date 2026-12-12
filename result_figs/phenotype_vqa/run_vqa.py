"""Run independent focused questions; retain free text rather than enforce JSON."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE","1")
os.environ.setdefault("TRANSFORMERS_OFFLINE","1")
import torch
from PIL import Image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration, Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration

ROOT = Path(__file__).resolve().parent
QUESTIONS = {
    "path_architecture": "Describe the tissue architecture actually visible in these four sampled H&E regions. "
        "Which cell arrangement, if any, is supported: nests, acini/tubules, papillary structures, solid sheets, or another pattern? "
        "Describe visible supporting structures and their image labels; distinguish mixed regions, normal tissue and artifact when possible. "
        "Do not infer a cancer diagnosis from the question or assume every region is tumor.",
    "path_cytoplasm": "Describe the visible cytoplasm of the principal cell populations in these four sampled H&E regions. "
        "Is it optically clear, eosinophilic, mixed, or not assessable? Explain the directly visible appearance with image labels "
        "and regional differences. Separate cell cytoplasm from empty space, vessels, artifact or background when possible. "
        "Do not infer a cancer diagnosis or a formal nuclear grade.",
    "ct_shape": "Describe only the shape and boundary of the target indicated by the red box in the localization image(s). "
        "Use the corresponding unmarked CT image(s) as visual evidence. Describe whether a distinct lesion is actually identifiable, "
        "its visible contour and relation to adjacent renal tissue, with specific image labels. "
        "A red box is an automatic suggestion and may point to the wrong location; it does not prove a lesion exists.",
    "ct_density": "Describe only the visible internal attenuation distribution of the target indicated by the red box. "
        "Use the corresponding unmarked CT image(s) as visual evidence: homogeneous or heterogeneous appearance, "
        "and the location of any directly visible relatively low or high attenuation areas, with image labels. "
        "Do not turn low attenuation into a diagnosis of necrosis or cyst, or infer enhancement from a single acquisition. "
        "A red box is an automatic suggestion and may point to the wrong location; it does not prove a lesion exists.",
}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=["qwen","lingshu","medgemma"],required=True)
    parser.add_argument("--model-path",type=Path,required=True)
    parser.add_argument("--limit",type=int,default=10)
    parser.add_argument("--start",type=int,default=0)
    parser.add_argument("--controls-only",action="store_true")
    parser.add_argument("--ct-recipe",action="store_true")
    parser.add_argument("--manifest",default="")
    parser.add_argument("--output-tag",default="")
    parser.add_argument("--conditions",nargs='+',choices=['actual','blank','wrong_location'])
    args=parser.parse_args()
    torch.set_num_threads(4);torch.manual_seed(20261212)
    processor=AutoProcessor.from_pretrained(args.model_path,local_files_only=True,use_fast=False,
                                            min_pixels=256*256,max_pixels=1024*1024)
    model_class={"qwen":Qwen3VLForConditionalGeneration,"lingshu":Qwen2_5_VLForConditionalGeneration,
                 "medgemma":Gemma3ForConditionalGeneration}[args.model]
    load={"device_map":"auto","max_memory":{i:"35GiB" for i in range(torch.cuda.device_count())}} if args.model=="qwen" else {"device_map":"cuda"}
    model=model_class.from_pretrained(args.model_path,dtype=torch.bfloat16,attn_implementation="sdpa",
                                     local_files_only=True,**load).eval()
    output_name=args.model+('_ct_recipe' if args.ct_recipe else '')
    if args.output_tag:output_name+='_'+args.output_tag
    output=ROOT/"results"/output_name;output.mkdir(parents=True,exist_ok=True)
    deployment={"model_path":str(args.model_path.resolve()),"device_map":getattr(model,"hf_device_map",{}),
                "model_class":model_class.__name__,"dtype":"bfloat16",
                "processor_image_configuration":processor.image_processor.to_dict(),
                "seed":20261212,"do_sample":False,"max_new_tokens":512,
                "model_configuration_files":[{"file":p.name,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()}
                    for p in args.model_path.glob('*.json')]}
    (output/"deployment.json").write_text(json.dumps(deployment,indent=2,default=str))
    manifest_name=args.manifest or ("ct_recipe_manifest.json" if args.ct_recipe else "inputs_manifest.json")
    cases=json.loads((ROOT/manifest_name).read_text())["cases"]
    questions=[q for q in QUESTIONS if q.startswith('ct_')] if args.ct_recipe else list(QUESTIONS)
    tasks=[]
    if not args.controls_only:
        tasks.extend((case,question,"actual") for case in cases[args.start:args.start+args.limit] for question in questions)
    tasks.extend((cases[0],question,"blank") for question in questions)
    tasks.extend((cases[0],question,"wrong_location") for question in ["ct_shape","ct_density"])
    if args.conditions:tasks=[task for task in tasks if task[2] in args.conditions]
    for case,question,condition in tasks:
        path=output/f"{case['analysis_id']}_{question}_{condition}.json"
        if path.exists():
            print("Existing result retained:",path.name,flush=True);continue
        entries=case[question] if question.startswith("path_") else case["ct_wrong" if condition=="wrong_location" else "ct"]
        prompt=(QUESTIONS[question]+"\nState uncertainty explicitly. If image content, scale or field is inadequate, "
                "say not assessable rather than claiming absence. Do not invent findings or use outside patient information. "
                "Answer in English, at most 160 words, as a short observation with supporting image labels and limitations. "
                "No JSON and no molecular subtype prediction.")
        if question.startswith("ct_"):
            if not args.ct_recipe:
                prompt+=" Display window: -150 to 250 HU. Views follow canonical RAS positive display axes; do not infer laterality."
            elif condition!='wrong_location':
                prompt+=" Views follow canonical RAS positive display axes; do not infer laterality."
                prompt+=(" The first image is a grayscale localization image (-150 to 250 HU) with an automatic red box. "
                         "The subsequent original axial slices use the official MedGemma CT window encoding: "
                         "R=-1024..1024 HU, G=-135..215 HU, B=0..80 HU; their colors encode HU windows, not tissue color or an overlay. "
                         "Assess the same target across slices, using relative intensity within each encoded window.")
            else:prompt+=" Views follow canonical RAS positive display axes; do not infer laterality. Display window: -150 to 250 HU."
        content=[{"type":"text","text":prompt}];images=[];input_records=[]
        for entry in entries:
            image=Image.open(ROOT/entry["image"]).convert("RGB")
            assert hashlib.sha256((ROOT/entry["image"]).read_bytes()).hexdigest()==entry["sha256"]
            if condition=="blank":image=Image.new("RGB",image.size,"white")
            label=entry["label"]
            if "field_width_um" in entry:label+=f"; field width {entry['field_width_um']} micrometers"
            content.extend([{"type":"text","text":label},{"type":"image"}]);images.append(image)
            input_records.append({**entry,"actual_rgb_bytes_sha256":hashlib.sha256(image.tobytes()).hexdigest(),
                                  "actual_size":list(image.size)})
        messages=[{"role":"system","content":"Describe only visible image evidence. Preserve uncertainty and do not assume supplied target localization is correct."},
                  {"role":"user","content":content}]
        text=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=processor(text=[text],images=images,padding=True,return_tensors="pt").to(model.device)
        for gpu in range(torch.cuda.device_count()):torch.cuda.reset_peak_memory_stats(gpu)
        start=time.monotonic()
        with torch.inference_mode():generated=model.generate(**inputs,do_sample=False,max_new_tokens=512)
        new_tokens=generated[0,inputs.input_ids.shape[1]:]
        response=processor.decode(new_tokens,skip_special_tokens=True)
        record={"analysis_id":case["analysis_id"],"question":question,"condition":condition,"model":args.model,
                "input_view_set":args.output_tag or ("ct_recipe" if args.ct_recipe else "common_views"),
                "messages":messages,"chat_template_sha256":hashlib.sha256(text.encode()).hexdigest(),
                "inputs":input_records,"processed_image_grid_thw":inputs.image_grid_thw.tolist() if args.model!="medgemma" else None,
                "raw_response":response,"generated_tokens":len(new_tokens),"hit_token_limit":len(new_tokens)==512,
                "elapsed_seconds":time.monotonic()-start,
                "peak_cuda_memory_bytes":[torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())],
                "review_status":"unreviewed_model_output"}
        path.write_text(json.dumps(record,ensure_ascii=False,indent=2))
        print(path.name,f"tokens={len(new_tokens)} seconds={record['elapsed_seconds']:.1f}",flush=True)
        del inputs,generated
        torch.cuda.empty_cache()


if __name__=="__main__":
    main()
