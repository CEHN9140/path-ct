"""Use the official Quilt builder, prompt template and image preprocessing."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'vendor/quilt-llava'))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import torch
from PIL import Image
from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates, SeparatorStyle
from llava.mm_utils import process_images, tokenizer_image_token, KeywordsStoppingCriteria
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

QUESTIONS = {
    'architecture': 'Describe the tissue architecture directly visible in this H&E image. Describe cell arrangement and supporting structures. '
                    'Distinguish identifiable tissue, empty spaces and artifact. Do not assume a cancer diagnosis. '
                    'State if the image does not support an assessment. Answer briefly in English, at most 100 words.',
    'cytoplasm': 'Describe the visible cytoplasm of the principal cell populations in this H&E image. '
                 'Is it optically clear, eosinophilic, mixed, or not assessable? Explain the visible evidence. '
                 'Do not infer a cancer diagnosis or nuclear grade. State if resolution is inadequate. '
                 'Answer briefly in English, at most 100 words.'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--kidney-context', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(20261212)
    # Local path redirection only: keep downloaded official config unmodified.
    model_dir = ROOT/'models/Quilt-Llava-v1.5-7b'
    model_dir.mkdir(exist_ok=True)
    for source in (ROOT/'models/quilt').iterdir():
        if source.is_file() and source.name != 'config.json':
            target = model_dir/source.name
            if not target.exists():
                target.symlink_to(source.resolve())
    config = json.loads((ROOT/'models/quilt/config.json').read_text())
    config['mm_vision_tower'] = str((ROOT/'models/clip').resolve())
    (model_dir/'config.json').write_text(json.dumps(config, indent=2))
    disable_torch_init()
    tokenizer, model, processor, context_len = load_pretrained_model(str(model_dir), None, 'Quilt-Llava-v1.5-7b', device='cuda')
    model.eval()
    index = json.loads((ROOT/'models/quilt/pytorch_model.bin.index.json').read_text())['weight_map']
    missing = sorted(set(index)-set(model.state_dict()))
    assert not missing, missing
    # The official builder initializes the delayed visual tower separately.
    # Quilt stores bf16-rounded CLIP values; the official builder casts fp32 CLIP
    # directly to fp16. Verify both routes without changing the official loader.
    runtime_state = model.state_dict()
    vision_keys = [key for key in index if 'vision_tower' in key]
    vision_mismatches = []
    clip_state = torch.load(ROOT/'models/clip/pytorch_model.bin', map_location='cpu', weights_only=True, mmap=True)
    for shard_name in sorted({index[key] for key in vision_keys}):
        shard = torch.load(ROOT/'models/quilt'/shard_name, map_location='cpu', weights_only=True, mmap=True)
        for key in vision_keys:
            if index[key] != shard_name:
                continue
            source = clip_state[key.removeprefix('model.vision_tower.vision_tower.')]
            assert torch.equal(source.to(torch.float16), runtime_state[key].cpu()), key
            assert torch.equal(source.to(shard[key].dtype), shard[key]), key
            if not torch.equal(shard[key].to(torch.float16), runtime_state[key].cpu()):
                vision_mismatches.append(key)
        del shard
    del clip_state
    deployment = {'model_manifest': json.loads((ROOT/'model_manifest.json').read_text()),
                  'source': json.loads((ROOT/'vendor_source_manifest.json').read_text()),
                  'packages': {name: importlib.metadata.version(name) for name in ['torch', 'torchvision', 'transformers', 'tokenizers', 'accelerate', 'Pillow']},
                  'model_class': type(model).__name__, 'context_len': context_len,
                  'dtype': 'float16', 'quantization': False, 'conversation': 'llava_v1',
                  'official_checkpoint_keys': len(index), 'checkpoint_keys_absent_from_runtime': missing,
                  'vision_checkpoint_keys_compared': len(vision_keys),
                  'runtime_matches_official_clip_at_float16': True, 'quilt_matches_official_clip_at_checkpoint_dtype': True,
                  'fp32_to_fp16_vs_bfloat16_to_fp16_differing_key_count': len(vision_mismatches),
                  'image_processor': processor.to_dict(), 'max_new_tokens': 256, 'do_sample': False,
                  'official_eval_preprocessing': 'processor.preprocess; resize and center crop',
                  'pad_sensitivity_preprocessing': 'official process_images with model.config.image_aspect_ratio=pad',
                  'config_change': 'mm_vision_tower redirected to pinned local official CLIP directory only',
                  'expert_accuracy_assessed': False}
    deployment['organ_context'] = 'kidney, no diagnosis' if args.kidney_context else 'not supplied'
    output = ROOT/('results_kidney_context' if args.kidney_context else 'results')
    output.mkdir(exist_ok=True)
    (output/'deployment.json').write_text(json.dumps(deployment, indent=2))
    refs = json.loads((ROOT/'reference_inputs.json').read_text())
    tasks = [('official_example', 'inputs/official_example.jpg', 'overview', 'actual', 'official_eval')]
    tasks += [(r['id'], r['file'], q, 'actual', view) for r in refs for q in QUESTIONS for view in ['official_eval', 'pad']]
    tasks += [('R02', refs[1]['file'], q, condition, 'official_eval') for q in QUESTIONS for condition in ['blank', 'low_resolution']]
    if args.kidney_context:
        tasks = [(r['id'], r['file'], q, 'actual', 'official_eval') for r in refs if r['id'] in ['R01', 'R02', 'R05'] for q in QUESTIONS]
        tasks += [('R02', refs[1]['file'], q, 'blank', 'official_eval') for q in QUESTIONS]
    for rid, filename, question, condition, view in tasks:
        path = output/f'{rid}_{question}_{condition}_{view}.json'
        if path.exists():
            continue
        original = Image.open(ROOT/filename).convert('RGB')
        image = original
        if condition == 'blank':
            image = Image.new('RGB', image.size, 'white')
        elif condition == 'low_resolution':
            image = image.resize((16, 16), Image.Resampling.BOX).resize(image.size, Image.Resampling.NEAREST)
        question_text = 'Can you describe this image in detail?' if question == 'overview' else QUESTIONS[question]
        if args.kidney_context:
            question_text = 'This H&E specimen is from the kidney. This context does not establish a tumor diagnosis. '+question_text
        conv = conv_templates['llava_v1'].copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN+'\n'+question_text)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        pixels = processor.preprocess(image, return_tensors='pt')['pixel_values'] if view == 'official_eval' else process_images([image], processor, model.config)
        pixels = pixels.to(device='cuda', dtype=torch.float16)
        # Save the actual post-transform image as an input QC artifact.
        decoded = pixels[0].float().cpu()
        decoded = decoded*torch.tensor(processor.image_std)[:, None, None]+torch.tensor(processor.image_mean)[:, None, None]
        decoded = decoded.clamp(0, 1).permute(1, 2, 0).mul(255).round().to(torch.uint8).numpy()
        processed = ROOT/'processed_inputs'/f'{rid}_{condition}_{view}.png'
        processed.parent.mkdir(exist_ok=True)
        Image.fromarray(decoded).save(processed)
        stop = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        start = time.monotonic()
        binding = None
        with torch.inference_mode():
            if args.kidney_context:
                features = model.encode_images(pixels)
                prepared = model.prepare_inputs_labels_for_multimodal(input_ids, None, None, None, pixels)
                location = int((input_ids[0] == IMAGE_TOKEN_INDEX).nonzero()[0])
                inserted = prepared[3][0, location:location+features.shape[1]]
                assert torch.equal(inserted, features[0])
                binding = {'projected_visual_shape': list(features.shape),
                           'projected_visual_sha256': hashlib.sha256(features.cpu().numpy().tobytes()).hexdigest(),
                           'multimodal_embeddings_shape': list(prepared[3].shape), 'visual_vectors_inserted_exactly': True}
                del features, prepared, inserted
            generated = model.generate(input_ids, images=pixels, do_sample=False, num_beams=1,
                                       max_new_tokens=256, use_cache=True,
                                       stopping_criteria=[KeywordsStoppingCriteria([stop], tokenizer, input_ids)])
        assert torch.equal(generated[:, :input_ids.shape[1]], input_ids)
        new_tokens = generated[0, input_ids.shape[1]:]
        raw = tokenizer.decode(new_tokens, skip_special_tokens=True)
        record = {'reference_id': rid, 'question': question, 'condition': condition, 'preprocessing': view,
                  'input_file': filename, 'input_sha256': hashlib.sha256((ROOT/filename).read_bytes()).hexdigest(),
                  'actual_rgb_bytes_sha256': hashlib.sha256(image.tobytes()).hexdigest(), 'original_size': list(image.size),
                  'pixel_values_shape': list(pixels.shape), 'pixel_values_sha256': hashlib.sha256(pixels.cpu().numpy().tobytes()).hexdigest(),
                  'processed_input': str(processed.relative_to(ROOT)), 'prompt': prompt, 'raw_response': raw,
                  'organ_context': deployment['organ_context'], 'visual_token_binding': binding,
                  'generated_tokens': len(new_tokens), 'hit_token_limit': len(new_tokens) == 256,
                  'elapsed_seconds': time.monotonic()-start, 'review_status': 'unreviewed_model_output'}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2))
        print(path.name, raw, flush=True)
    print('Completed', len(tasks), 'responses; no patient inference or expert accuracy claim.', flush=True)


if __name__ == '__main__':
    main()
