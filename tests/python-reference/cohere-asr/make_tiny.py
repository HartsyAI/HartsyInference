"""Builds the tiny Cohere Transcribe checkpoint and its expected tensors, committed under
tests/HartsyInference.Audio.Tests/Fixtures/CohereAsr/tiny/ so CI checks the encoder and decoder stage by stage without the real weights.

The checkpoint has the real key layout and all-BF16 storage with random weights (seed 20261216); the expected tensors come from the same
reference modules ref_dump.py uses on the real model, run in float32 on the BF16-rounded weights.

usage: python make_tiny.py <out_dir>
"""
import json
import os
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_dump  # noqa: E402

ENC, DEC = 64, 32
LAYERS, HEADS, INNER, KERNEL, CH = 3, 4, 96, 9, 16
DEC_LAYERS, DEC_HEADS, DEC_KV, DEC_HD, DEC_INNER, VOCAB = 2, 4, 2, 16, 48, 96

CONFIG = {
    "model_type": "cohere_asr_v2",
    "encoder_config": {
        "hidden_size": ENC, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS, "intermediate_size": INNER,
        "rms_norm_eps": 2.44140625e-10, "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "conv_kernel_size": KERNEL, "subsampling_factor": 8, "subsampling_conv_channels": CH, "subsampling_conv_kernel_size": 3,
        "subsampling_conv_stride": 2, "num_mel_bins": 128, "attention_output_bias": True, "feed_forward_residual_scale": 0.5,
        "qk_norm": True,
    },
    "decoder_config": {
        "vocab_size": VOCAB, "hidden_size": DEC, "num_hidden_layers": DEC_LAYERS, "num_attention_heads": DEC_HEADS,
        "num_key_value_heads": DEC_KV, "head_dim": DEC_HD, "intermediate_size": DEC_INNER, "rms_norm_eps": 2.44140625e-10,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}, "max_position_embeddings": 4096,
        "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3, "encoder_hidden_size": ENC,
    },
    "vocab_size": VOCAB, "tie_word_embeddings": True, "pad_token_id": 2, "bos_token_id": 4, "eos_token_id": 3,
    "decoder_start_token_id": 5,
    "alignment_head_config": {
        "word_timestamp_layer": 1, "vocab_size": 10, "word_boundary_layer": 2, "hidden_size": 8, "kernel_size": 5,
        "word_boundary_dilations": [1, 2],
    },
}


def weights(g):
    w = {}

    def r(name, *shape, scale=0.15):
        w[name] = torch.randn(*shape, generator=g) * scale

    def norm(name, n):
        w[name] = 1.0 + 0.1 * torch.randn(n, generator=g)

    p = "encoder.pre_encode"
    r(f"{p}.conv.0.weight", CH, 1, 3, 3, scale=0.3); r(f"{p}.conv.0.bias", CH, scale=0.1)
    for dw, pw in ((2, 3), (5, 6)):
        r(f"{p}.conv.{dw}.weight", CH, 1, 3, 3, scale=0.3); r(f"{p}.conv.{dw}.bias", CH, scale=0.1)
        r(f"{p}.conv.{pw}.weight", CH, CH, 1, 1, scale=0.25); r(f"{p}.conv.{pw}.bias", CH, scale=0.1)
    r(f"{p}.out.weight", ENC, CH * 16, scale=0.08); r(f"{p}.out.bias", ENC, scale=0.1)
    norm("encoder.final_norm.weight", ENC)
    for i in range(LAYERS):
        q = f"encoder.layers.{i}"
        for f in ("feed_forward1", "feed_forward2"):
            norm(f"{q}.norm_{f}.weight", ENC)
            r(f"{q}.{f}.gate_proj.weight", INNER, ENC); r(f"{q}.{f}.gate_proj.bias", INNER, scale=0.1)
            r(f"{q}.{f}.up_proj.weight", INNER, ENC); r(f"{q}.{f}.up_proj.bias", INNER, scale=0.1)
            r(f"{q}.{f}.down_proj.weight", ENC, INNER); r(f"{q}.{f}.down_proj.bias", ENC, scale=0.1)
        norm(f"{q}.norm_self_att.weight", ENC)
        for n in ("q", "k", "v"):
            r(f"{q}.self_attn.linear_{n}.weight", ENC, ENC, scale=0.12)
        r(f"{q}.self_attn.linear_out.weight", ENC, ENC, scale=0.12); r(f"{q}.self_attn.linear_out.bias", ENC, scale=0.1)
        norm(f"{q}.self_attn.q_norm.weight", ENC // HEADS); norm(f"{q}.self_attn.k_norm.weight", ENC // HEADS)
        norm(f"{q}.norm_conv.weight", ENC)
        r(f"{q}.conv.pointwise_conv1.weight", 2 * ENC, ENC, 1, scale=0.12); r(f"{q}.conv.pointwise_conv1.bias", 2 * ENC, scale=0.1)
        r(f"{q}.conv.depthwise_conv.weight", ENC, 1, KERNEL, scale=0.2); r(f"{q}.conv.depthwise_conv.bias", ENC, scale=0.1)
        norm(f"{q}.conv.batch_norm.weight", ENC); r(f"{q}.conv.batch_norm.bias", ENC, scale=0.1)
        r(f"{q}.conv.batch_norm.running_mean", ENC, scale=0.1)
        w[f"{q}.conv.batch_norm.running_var"] = 0.5 + torch.rand(ENC, generator=g)
        w[f"{q}.conv.batch_norm.num_batches_tracked"] = torch.tensor(7, dtype=torch.int64)
        r(f"{q}.conv.pointwise_conv2.weight", ENC, ENC, 1, scale=0.12); r(f"{q}.conv.pointwise_conv2.bias", ENC, scale=0.1)
    d = "transf_decoder._decoder"
    r(f"{d}.embedding.token_embedding.weight", VOCAB, DEC, scale=0.4)
    r(f"{d}.encoder_bridge.weight", DEC, ENC, scale=0.12)
    norm(f"{d}.final_norm.weight", DEC)
    for i in range(DEC_LAYERS):
        q = f"{d}.layers.{i}"
        for n in ("self_norm", "cross_norm", "ffn_norm"):
            norm(f"{q}.{n}.weight", DEC)
        r(f"{q}.self_attention.q_proj.weight", DEC_HEADS * DEC_HD, DEC, scale=0.2)
        r(f"{q}.self_attention.k_proj.weight", DEC_KV * DEC_HD, DEC, scale=0.2)
        r(f"{q}.self_attention.v_proj.weight", DEC_KV * DEC_HD, DEC, scale=0.2)
        r(f"{q}.self_attention.o_proj.weight", DEC, DEC_HEADS * DEC_HD, scale=0.2)
        r(f"{q}.cross_attention.q_proj.weight", DEC_HEADS * DEC_HD, DEC, scale=0.2)
        r(f"{q}.cross_attention.k_proj.weight", DEC_HEADS * DEC_HD, DEC, scale=0.2)
        r(f"{q}.cross_attention.v_proj.weight", DEC_HEADS * DEC_HD, DEC, scale=0.2)
        r(f"{q}.cross_attention.o_proj.weight", DEC, DEC_HEADS * DEC_HD, scale=0.2)
        for a in ("self_attention", "cross_attention"):
            norm(f"{q}.{a}.q_norm.weight", DEC_HD); norm(f"{q}.{a}.k_norm.weight", DEC_HD)
        r(f"{q}.ffn.gate_proj.weight", DEC_INNER, DEC, scale=0.2)
        r(f"{q}.ffn.up_proj.weight", DEC_INNER, DEC, scale=0.2)
        r(f"{q}.ffn.down_proj.weight", DEC, DEC_INNER, scale=0.2)
    return {k: (v if v.dtype == torch.int64 else v.to(torch.bfloat16).contiguous()) for k, v in w.items()}


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    g = torch.Generator().manual_seed(20261216)
    stored = weights(g)
    save_file(stored, f"{out}/model.safetensors")
    json.dump(CONFIG, open(f"{out}/config.json", "w"), indent=2)

    model = ref_dump.Model.__new__(ref_dump.Model)
    model.cfg = CONFIG
    model.w = {k: v.float() for k, v in stored.items() if v.dtype != torch.int64}
    model.enc, model.dec = CONFIG["encoder_config"], CONFIG["decoder_config"]
    model.tap_layers = (0, LAYERS - 1)

    frames = 80
    mel = torch.randn(1, frames, 128, generator=g)
    ids = [5, 7, 4, 6, 8, 9, 20, 41, 63, 12, 77, 30]
    taps = {}
    with torch.no_grad():
        encoded, _ = model.encoder(mel, frames, taps)
        logits = model.decode_logits(ids, encoded)
    expected = {"mel": mel, "subsample": taps["subsample"], "layer0": taps["layer0"], f"layer{LAYERS - 1}": taps[f"layer{LAYERS - 1}"],
                "encoder_out": encoded, "logits": logits}
    expected = {k: v.contiguous().float() for k, v in expected.items()}
    expected["ids"] = torch.tensor(ids, dtype=torch.int64)
    expected["prompt_len"] = torch.tensor([6], dtype=torch.int64)
    save_file(expected, f"{out}/expected.safetensors")
    print({k: tuple(v.shape) for k, v in expected.items()})


if __name__ == "__main__":
    main()
