"""Run frozen regional references through the official PathGen-compatible LLaVA code."""
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'vendor/LLaVA'))

import numpy as np
from PIL import Image
import torch
import transformers
from transformers import AutoTokenizer
from safetensors import safe_open
from llava.constants import IMAGE_TOKEN_INDEX
from llava.conversation import conv_templates
from llava.mm_utils import process_images, tokenizer_image_token
from llava.model.language_model.llava_llama import LlavaConfig, LlavaLlamaForCausalLM


def main():
    torch.manual_seed(42)
    model_path = ROOT/'models/pathgen'
    config = LlavaConfig.from_pretrained(model_path)
    original_tower = config.mm_vision_tower
    config.mm_vision_tower = str(model_path/'pathgenclip-vit-large-patch14')
    tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    model, loading = LlavaLlamaForCausalLM.from_pretrained(
        model_path, config=config, torch_dtype=torch.float16,
        low_cpu_mem_usage=True, device_map={'': 'cuda:0'},
        attn_implementation='eager', output_loading_info=True)
    (ROOT/'loading_info.json').write_text(json.dumps(loading, indent=2, default=str))
    assert not loading['missing_keys'] and not loading['mismatched_keys'] and not loading['error_msgs'], loading
    assert all(key.startswith('model.vision_tower.vision_tower.') for key in loading['unexpected_keys']), loading
    tower = model.get_vision_tower()
    tower.load_model(device_map={'': 'cuda:0'})
    tower.to(device='cuda:0', dtype=torch.float16)
    # Official LLaVA delays the visual tower; verify its separately loaded weights
    # against the visual tensors also distributed inside the full checkpoint.
    index = json.loads((model_path/'model.safetensors.index.json').read_text())['weight_map']
    visual_keys = [key for key in index if key.startswith('model.vision_tower.vision_tower.')]
    comparisons = []
    state = tower.vision_tower.state_dict()
    source_state = torch.load(model_path/'pathgenclip-vit-large-patch14/pytorch_model.bin',
                              map_location='cpu', weights_only=True)
    for shard in sorted({index[key] for key in visual_keys}):
        with safe_open(model_path/shard, framework='pt', device='cpu') as handle:
            for key in visual_keys:
                if index[key] != shard:
                    continue
                name = key.removeprefix('model.vision_tower.vision_tower.')
                expected = handle.get_tensor(key)
                actual = state[name].cpu()
                exact = torch.equal(expected.to(actual.dtype), actual)
                source = source_state[name]
                bf16_equal = torch.equal(expected.to(torch.bfloat16), source.to(torch.bfloat16))
                loaded_equal = torch.equal(source.to(actual.dtype), actual)
                comparisons.append({'key': key, 'exact_checkpoint_vs_loaded_fp16': exact,
                                    'equal_source_vs_checkpoint_at_training_bf16': bf16_equal,
                                    'loaded_matches_official_source_cast': loaded_equal})
    (ROOT/'vision_checkpoint_comparison.json').write_text(json.dumps(comparisons, indent=2))
    assert visual_keys and all(row['equal_source_vs_checkpoint_at_training_bf16'] and row['loaded_matches_official_source_cast'] for row in comparisons)
    del source_state, state
    model.eval()
    prompts = json.loads((ROOT/'prompts.json').read_text())
    inputs = json.loads((ROOT/'reference_data/model_inputs.json').read_text())
    output = ROOT/'responses.jsonl'
    assert not output.exists(), 'Keep previous responses; choose a new frozen run explicitly.'
    tensors = ROOT/'processed_inputs'
    tensors.mkdir(exist_ok=True)
    manifest = {'torch': torch.__version__, 'transformers': transformers.__version__,
                'device': torch.cuda.get_device_name(), 'dtype': 'float16',
                'original_tower': original_tower, 'local_tower': 'models/pathgen/pathgenclip-vit-large-patch14',
                'conversation': 'llava_v1', 'image_aspect_ratio': config.image_aspect_ratio,
                'do_sample': False, 'max_new_tokens': 256, 'seed': 42,
                'reference_freeze_sha256': hashlib.sha256((ROOT/'reference_data/freeze_manifest.json').read_bytes()).hexdigest(),
                'prompts_sha256': hashlib.sha256((ROOT/'prompts.json').read_bytes()).hexdigest()}
    (ROOT/'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    for item in inputs:
        path = ROOT/'reference_data'/item['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
        image = Image.open(path).convert('RGB')
        pixels = process_images([image], tower.image_processor, config).to('cuda:0', dtype=torch.float16)
        array = pixels.cpu().numpy()
        np.save(tensors/f"{item['id']}.npy", array)
        tensor_hash = hashlib.sha256(array.tobytes()).hexdigest()
        for dimension, question in prompts.items():
            conversation = conv_templates['llava_v1'].copy()
            conversation.append_message(conversation.roles[0], '<image>\n'+question)
            conversation.append_message(conversation.roles[1], None)
            prompt = conversation.get_prompt()
            ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
            start = time.time()
            with torch.inference_mode():
                generated = model.generate(ids, images=pixels, image_sizes=[image.size],
                                           do_sample=False, max_new_tokens=256, use_cache=True)
            record = {'id': item['id'], 'dimension': dimension, 'question': question,
                      'conversation': prompt, 'input_image_sha256': item['sha256'],
                      'processed_tensor_sha256': tensor_hash, 'tensor_shape': list(array.shape),
                      'input_ids': ids[0].tolist(), 'generated_ids': generated[0].tolist(),
                      'answer': tokenizer.decode(generated[0], skip_special_tokens=True).strip(),
                      'seconds': round(time.time()-start, 3)}
            with output.open('a') as handle:
                handle.write(json.dumps(record, ensure_ascii=False)+'\n')
            print(item['id'], dimension, record['answer'], flush=True)


if __name__ == '__main__':
    main()
