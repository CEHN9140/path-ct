"""Run a label-blinded technical pilot with the public Lingshu-7B model."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

ROOT = Path(__file__).resolve().parent
FEATURES = {
    "pathology": ["nested_architecture", "acinar_or_tubular_architecture", "papillary_architecture",
                  "solid_sheet_architecture", "clear_cytoplasm", "eosinophilic_cytoplasm",
                  "nuclear_pleomorphism", "conspicuous_nucleoli", "necrosis", "hemorrhage",
                  "fibrous_stroma", "vascular_network", "lymphocytic_infiltration"],
    "ct": ["well_defined_margin", "lobulated_contour", "solid_component", "cystic_or_low_attenuation_component",
           "internal_heterogeneity", "calcification", "perinephric_extension_suspicion"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--modalities", nargs="+", default=["pathology", "ct"], choices=list(FEATURES))
    parser.add_argument("--blank-control", action="store_true")
    parser.add_argument("--manifest", default="inputs_manifest.json")
    parser.add_argument("--output-tag", default="")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261211)
    model_path = ROOT / "models/Lingshu-7B"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False,
                                             min_pixels=64*28*28, max_pixels=256*28*28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
    manifest = json.loads((ROOT/args.manifest).read_text())
    output = ROOT / "results" / ("lingshu_"+args.output_tag if args.output_tag else "lingshu")
    output.mkdir(parents=True, exist_ok=True)
    for case in manifest["cases"][args.start:args.start+args.limit]:
        for modality in args.modalities:
            items = case["pathology_images" if modality=="pathology" else "ct_images"]
            scope = ("H&E kidney tissue, four spatially separated regions, each with a 512-micrometer context view "
                     "and a 128-micrometer detail view. Describe only what these sampled regions support; do not infer a whole-slide prevalence."
                     if modality=="pathology" else
                     "Ordered axial CT slices spanning an automatically localized renal lesion. The single display window is -150 to 250 HU. "
                     "A single acquisition cannot establish dynamic enhancement or prove that low attenuation is necrosis. "
                     "Do not estimate physical size from screen pixels or presume surgical status.")
            prompt = ("For a research morphology assessment, review the supplied images independently. "
                      + scope + " Do not predict molecular subtype, mutations, stage, outcome, or a formal nuclear grade. "
                      "Do not assume a feature must be present. If the field, resolution, phase, or anatomy is inadequate, use not_assessable. "
                      "Return exactly one JSON object with keys features and summary. features must be an object with exactly these keys: "
                      + ", ".join(FEATURES[modality]) + ". Each feature must have keys status, evidence, observation. "
                      "status must be present, absent, indeterminate, or not_assessable. "
                      "evidence must be a list of the supplied image labels supporting that finding; use [] if not_assessable. "
                      "observation must be at most 12 words describing visible evidence, not general medical knowledge. "
                      "summary must be at most 50 words. No Markdown or additional text.")
            content = [{"type":"text", "text":prompt}]
            images = []
            for item in items:
                label = item["label"]
                if modality=="pathology":label += f"; field width {item['field_width_um']:g} micrometers"
                else:label += f"; axial slice index {item['axial_index']}"
                content.extend([{"type":"text", "text":label}, {"type":"image"}])
                image = Image.open(ROOT/item["image"]).convert("RGB")
                images.append(Image.new("RGB", image.size, "white") if args.blank_control else image)
            messages = [{"role":"system", "content":"You describe visible image evidence carefully and preserve uncertainty."},
                        {"role":"user", "content":content}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=images, padding=True, return_tensors="pt").to("cuda")
            torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            with torch.inference_mode():
                generated = model.generate(**inputs, do_sample=False, max_new_tokens=1600)
            new_tokens = generated[0,inputs.input_ids.shape[1]:]
            response = processor.decode(new_tokens, skip_special_tokens=True)
            record = {"analysis_id":case["analysis_id"], "modality":modality,
                      "model":"lingshu-medical-mllm/Lingshu-7B",
                      "revision":"b98aecd41dfd9d7545a6b8e2f4743ae8471bd7a9",
                      "prompt":prompt, "prompt_sha256":hashlib.sha256(text.encode()).hexdigest(),
                      "input_images":items, "raw_response":response,
                      "image_condition":"blank_white_negative_control" if args.blank_control else "actual_patient_images",
                      "input_manifest":args.manifest, "input_view_set":args.output_tag or "full_context",
                      "elapsed_seconds":time.monotonic()-start, "generated_tokens":len(new_tokens),
                      "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated(),
                      "status":"unreviewed_model_output"}
            try:
                cleaned = response.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                parsed = json.loads(cleaned)
                record["parsed_response"] = parsed
                valid_labels = {item["label"] for item in items}
                valid = set(parsed["features"]) == set(FEATURES[modality])
                for feature in parsed["features"].values():
                    valid &= set(feature) == {"status","evidence","observation"}
                    valid &= feature.get("status") in {"present","absent","indeterminate","not_assessable"}
                    valid &= isinstance(feature.get("evidence"),list) and set(feature["evidence"]) <= valid_labels
                    valid &= isinstance(feature.get("observation"),str)
                record.update(parsed_response=parsed, schema_valid=bool(valid))
            except (json.JSONDecodeError, KeyError, TypeError) as error:
                record.update(schema_valid=False, parsing_error=str(error))
            suffix = "_blank_control" if args.blank_control else ""
            (output/f"{case['analysis_id']}_{modality}{suffix}.json").write_text(json.dumps(record,ensure_ascii=False,indent=2))
            print(f"{case['analysis_id']} {modality}: schema_valid={record['schema_valid']}, "
                  f"tokens={len(new_tokens)}, seconds={record['elapsed_seconds']:.1f}",flush=True)
            del inputs, generated
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
