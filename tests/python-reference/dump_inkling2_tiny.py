"""Regenerate Inkling2's tiny GGUF, native safetensors and logits with transformers 5.27.1, CPU torch 2.6.0."""
import struct
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

root = Path(__file__).resolve().parents[1] / "HartsyInference.LLM.Tests/Fixtures/Inkling2"
root.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
torch.manual_seed(2810)
config = Inkling2LoopTextConfig(
    vocab_size=32, unpadded_vocab_size=29, hidden_size=16, num_hidden_layers=8, num_attention_heads=4,
    num_key_value_heads=2, head_dim=4, swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=4,
    sliding_window_size=4, d_rel=2, rel_extent=3, log_scaling_n_floor=3, log_scaling_alpha=0.2,
    layer_types=['hybrid_sliding', 'hybrid'] * 4, max_position_embeddings=256, conv_kernel_size=3,
    moe_intermediate_size=8, n_routed_experts=4, num_experts_per_tok=2, route_scale=2., qk_l2_clip_threshold=1.5,
    rel_l2_clip_threshold=1., n_layers_per_attn_res_block=2, mlp_gate_softcap=4., mlp_up_softcap=5.,
    final_logit_softcapping=3., loop_layer_index_start=2, loop_layer_index_end=6, loop_num_passes=3,
    loop_gate_rank=4, eos_token_id=25, _attn_implementation='eager')
model = Inkling2LoopForCausalLM(config).eval()
with torch.no_grad():
    for name, w in model.named_parameters():
        w.normal_(0, 0.14)
        if 'norm' in name or 'scale' in name:
            w.add_(1.)
    for name, b in model.named_buffers():
        if 'correction' in name:
            b.normal_(0, .025)
    ids = torch.tensor([[1, 8, 15, 4, 12, 20, 8, 10, 6, 3, 4, 2]])
    logits = model(input_ids=ids, use_cache=False).logits
    (root / 'logits.f32').write_bytes(logits.numpy().tobytes())

# A reduced vocabulary and message format for the Engine's synthetic image route.
tokens = list("abcdefghijklmnopqrstu") + [
    "<|message_model|>", "<|content_text|>", "<|content_thinking|>", "<|content_invoke_tool_json|>",
    "<|content_model_end_sampling|>", "<|unused_200054|>", "<|end_message|>", "<|content_image|>",
]
template = ("{% for m in messages %}{% if m.content is string %}{{ m.content }}{% else %}"
            "{% for p in m.content %}{% if p.type == 'image' %}<|content_image|><|unused_200054|><|end_message|>"
            "{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}{% endfor %}")
metadata = {'general.architecture': 'inkling2_loop', 'tokenizer.ggml.model': 'gpt2', 'tokenizer.ggml.pre': 'inkling2',
            'tokenizer.ggml.tokens': tokens, 'tokenizer.ggml.merges': ['a b'],
            'tokenizer.ggml.eos_token_id': 25, 'tokenizer.chat_template': template}
text = {
    'block_count': 8, 'embedding_length': 16, 'context_length': 256, 'attention.head_count': [4] * 8,
    'attention.head_count_kv': [2] * 8, 'attention.key_length': 4, 'attention.value_length': 4,
    'attention.layer_norm_rms_epsilon': 1e-6, 'attention.sliding_window': 4, 'attention.sliding_window_pattern': [True, False] * 4,
    'attention.relative_length': 2, 'attention.relative_extent': 3, 'attention.qk_clip': 1.5, 'attention.relative_clip': 1.,
    'attention.log_scale_floor': 3, 'attention.log_scale_alpha': .2, 'shortconv.l_cache': 3, 'attn_res.block_size': 2,
    'activation.situ_beta': 4., 'activation.situ_linear_beta': 5., 'expert_count': 4, 'expert_used_count': 2,
    'expert_feed_forward_length': 8, 'expert_weights_scale': 2., 'final_logit_softcapping': 3.,
    'loop.start': 2, 'loop.end': 6, 'loop.count': 3, 'loop.gate_rank': 4, 'loop.varying': True,
    'vocab_size': 32, 'vocab_size_unpadded': 29,
}
metadata.update({'inkling2_loop.' + k: v for k, v in text.items()})
w = model.state_dict()
tensors = {'token_embd.weight': w['model.embed_tokens.weight'], 'token_embd_norm.weight': w['model.embed_tokens.embed_norm.weight'],
           'output.weight': torch.nn.functional.pad(w['lm_head.weight'], (0, 0, 0, 3), value=99.),
           'output_norm.weight': w['model.norm.weight'], 'output_res_query.weight': w['model.final_input.query']}
for i in range(8):
    prefix = f'model.layers.{i}.'
    layer = {k[len(prefix):]: v for k, v in w.items() if k.startswith(prefix)}
    attn = {k[len('self_attn.'):]: v for k, v in layer.items() if k.startswith('self_attn.')}
    block = {
        'ffn_res_query': layer['mlp_input.query'], 'attn_output': attn['o_proj.linear.weight'],
        'attn_gate': attn['o_proj.gate_proj.weight'], 'attn_sink_proj': attn['sink_proj.weight'],
        'attn_q_clip': attn['q_proj.norm.scale'], 'attn_rel_bias': attn['relative_position_bias.proj'].T,
        'attn_rel': attn['relative_position_bias.linear.weight'], 'attn_rel_clip': attn['relative_position_bias.norm.scale'],
        'ffn_gate_up_exps': layer['mlp.experts.gate_up_proj'], 'ffn_down_exps': layer['mlp.experts.down_proj'],
        'ffn_gate_inp': layer['mlp.gate.weight'], 'ffn_norm': layer['post_attention_layernorm.weight'],
        'ffn_post_conv': layer['post_mlp_convolution.conv1d.weight'].squeeze(1),
        'attn_post_conv': layer['post_attention_convolution.conv1d.weight'].squeeze(1),
    }
    if i:
        block['attn_res_query'] = layer['attention_input.query']
    for p in 'qkv':
        block[f'attn_{p}'] = attn[f'{p}_proj.linear.weight']
        if i % 2:
            block[f'attn_{p}_inp_norm'] = layer[f'{p}_input_layernorm.weight']
    if i % 2 == 0:
        block['attn_norm'] = layer['input_layernorm.weight']
    for p in 'kv':
        if i % 2:
            block[f'attn_{p}_conv'] = attn[f'{p}_proj.sconv.static_weight'].T.flip(-1)
            block[f'attn_{p}_conv_proj'] = attn[f'{p}_proj.sconv.weight_proj.weight']
        else:
            block[f'attn_{p}_conv'] = attn[f'{p}_proj.sconv.conv1d.weight'].squeeze(1)
    if 2 <= i < 6:
        block['loop_msg_query'] = w['model.message_input.query'][i - 2]
        for name in ['q', 'k', 'v', 'mlp']:
            p = 'ffn' if name == 'mlp' else name
            for key, part in [('down', 'down'), ('forget', 'forget_gate'), ('gain', 'message_gate')]:
                block[f'loop_{p}_ctrl_{key}'] = layer[f'{name}_message_gate.{part}_proj.weight']
    tensors.update({f'blk.{i}.{k}.weight': v for k, v in block.items()})
    tensors[f'blk.{i}.exp_probs_b.bias'] = layer['mlp.gate.e_score_correction_bias']


def string(s):
    b = s.encode()
    return struct.pack('<Q', len(b)) + b


def encode(x):
    if type(x) is list:
        return 9, struct.pack('<IQ', encode(x[0])[0], len(x)) + b''.join(encode(y)[1] for y in x)
    if type(x) is str:
        return 8, string(x)
    n, fmt = {int: (4, '<I'), float: (6, '<f'), bool: (7, '?')}[type(x)]
    return n, struct.pack(fmt, x)


with (root / 'tiny.gguf').open('wb') as f:
    f.write(struct.pack('<4sIQQ', b'GGUF', 3, len(tensors), len(metadata)))
    for k, v in metadata.items():
        code, payload = encode(v)
        f.write(string(k) + struct.pack('<I', code) + payload)
    data = bytearray()
    for k, tensor in tensors.items():
        f.write(string(k) + struct.pack('<I' + 'Q' * tensor.ndim + 'IQ', tensor.ndim, *reversed(tensor.shape), 0, len(data)))
        data.extend(tensor.contiguous().numpy().tobytes())
        data.extend(bytes(-len(data) % 32))
    f.write(bytes(-f.tell() % 32))
    f.write(data)


def native_weights(state):
    """Keep F32 for logit comparison, using the released model.llm names and layout directly from Transformers."""
    messages = state['model.message_input.query']
    weights = {
        'embed.weight': state['model.embed_tokens.weight'],
        'embed_norm.weight': state['model.embed_tokens.embed_norm.weight'],
        'unembed.weight': torch.nn.functional.pad(state['lm_head.weight'], (0, 0, 0, 3), value=99.),
        'norm.weight': state['model.norm.weight'],
        'attn_res.output_query': state['model.final_input.query'],
        'middle_cycle_cross_pass_queries': messages[:, [0, 3]].flatten(0, 1),
        'middle_cycle_cross_pass_kv_queries': messages[:, [1, 2]].flatten(0, 1),
    }
    for i in range(8):
        prefix = f'model.layers.{i}.'
        layer = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        if i:
            weights[f'attn_res.attn_queries.{i - 1}'] = layer['attention_input.query']
        weights[f'attn_res.mlp_queries.{i}'] = layer['mlp_input.query']
        # w13 alternates gate and up rows within each expert.
        gate, up = layer['mlp.experts.gate_up_proj'].chunk(2, dim=1)
        native = {
            'mlp.experts.w13_weight': torch.stack((gate, up), dim=2).flatten(1, 2),
            'mlp.experts.w2_weight': layer['mlp.experts.down_proj'],
            'mlp.gate.weight': layer['mlp.gate.weight'],
            'mlp.gate.bias': layer['mlp.gate.e_score_correction_bias'],
            'mlp_norm.weight': layer['post_attention_layernorm.weight'],
            'mlp_sconv.weight': layer['post_mlp_convolution.conv1d.weight'],
            'attn_sconv.weight': layer['post_attention_convolution.conv1d.weight'],
            'attn.gate_attn.weight': layer['self_attn.o_proj.gate_proj.weight'],
            'attn.attn_sink_proj.weight': layer['self_attn.sink_proj.weight'],
            'attn.q_l2_clip.scale': layer['self_attn.q_proj.norm.scale'],
            'attn.rel_l2_clip.scale': layer['self_attn.relative_position_bias.norm.scale'],
            'attn.rel_logits_proj.proj': layer['self_attn.relative_position_bias.proj'],
            'attn.wr_du.weight': layer['self_attn.relative_position_bias.linear.weight'],
        }
        for name, projection in [('wq_du', 'q'), ('wk_dv', 'k'), ('wv_dv', 'v'), ('wo_ud', 'o')]:
            native[f'attn.{name}.weight'] = layer[f'self_attn.{projection}_proj.linear.weight']
        if i % 2:
            for p in 'qkv':
                native[f'{p}_input_norm.weight'] = layer[f'{p}_input_layernorm.weight']
            for p in 'kv':
                native[f'attn.{p}_sconv.static_w'] = layer[f'self_attn.{p}_proj.sconv.static_weight']
                native[f'attn.{p}_sconv.weight_proj'] = layer[f'self_attn.{p}_proj.sconv.weight_proj.weight']
        else:
            native['attn_norm.weight'] = layer['input_layernorm.weight']
            for p in 'kv':
                native[f'attn.{p}_sconv.weight'] = layer[f'self_attn.{p}_proj.sconv.conv1d.weight']
        if 2 <= i < 6:
            for name, p in [('attn', 'q'), ('k', 'k'), ('v', 'v'), ('mlp', 'mlp')]:
                for key, part in [('down', 'down'), ('forget', 'forget_gate'), ('gain', 'message_gate')]:
                    native[f'controllers.{name}.{key}_weight'] = layer[f'{p}_message_gate.{part}_proj.weight']
        weights.update({f'layers.{i}.{k}': v for k, v in native.items()})
    return {f'model.llm.{k}': v.contiguous() for k, v in weights.items()}


save_file(native_weights(w), root / 'tiny-hf.safetensors')
