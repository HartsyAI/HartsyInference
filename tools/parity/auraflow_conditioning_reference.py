"""AuraFlow text conditioning as diffusers makes it, for the engine's comparison.

    python auraflow_conditioning_reference.py CHECKPOINT TOKENIZER_DIR TEXT_ENCODER_CONFIG_DIR OUT_DIR PROMPT NEGATIVE

Runs diffusers' own AuraFlowPipeline.encode_prompt (tokenizer with max length 256 and padding to it, the encoder with
the attention mask, then prompt_embeds * mask) on the CPU in F32. The Pile-T5-XL weights are read from the bundled
single-file CHECKPOINT (text_encoders.pile_t5xl.transformer.*, F16, Hugging Face key names) into transformers'
UMT5EncoderModel with fal/AuraFlow-v0.3's text_encoder config. Writes ref_{prompt,negative,empty}.f32 and
ref_meta.json (ids and masks). Runs in the hartsy-ref:auraflow image (hartsy-ref:cpu plus diffusers 0.36.0).
"""
import json
import os
import sys

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, UMT5Config, UMT5EncoderModel
from diffusers import AuraFlowPipeline

PREFIX = 'text_encoders.pile_t5xl.transformer.'


def main():
    checkpoint, tokenizer_dir, config_dir, out_dir, prompt, negative = sys.argv[1:7]
    os.makedirs(out_dir, exist_ok=True)
    config = UMT5Config.from_pretrained(config_dir)
    encoder = UMT5EncoderModel(config)
    state = {}
    with safe_open(checkpoint, 'pt') as f:
        for key in f.keys():
            if key.startswith(PREFIX):
                state[key[len(PREFIX):]] = f.get_tensor(key).float()
    if 'shared.weight' in state and 'encoder.embed_tokens.weight' not in state:
        state['encoder.embed_tokens.weight'] = state['shared.weight']
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    print('missing', missing, 'unexpected', unexpected)
    encoder = encoder.float().eval()
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    pipe = AuraFlowPipeline(tokenizer=tokenizer, text_encoder=encoder, vae=None, transformer=None, scheduler=None)
    meta = {}
    with torch.no_grad():
        for name, text in (('prompt', prompt), ('negative', negative), ('empty', '')):
            embeds, mask, _, _ = pipe.encode_prompt(text, do_classifier_free_guidance=False, device='cpu',
                                                    max_sequence_length=256)
            embeds.float().numpy().tofile(os.path.join(out_dir, f'ref_{name}.f32'))
            ids = tokenizer(text, truncation=True, max_length=256, padding='max_length')['input_ids']
            meta[name] = {'text': text, 'ids': ids, 'mask': mask[0].tolist(), 'shape': list(embeds.shape)}
            print(name, int(mask.sum()), list(embeds.shape))
    with open(os.path.join(out_dir, 'ref_meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False)


if __name__ == '__main__':
    main()
