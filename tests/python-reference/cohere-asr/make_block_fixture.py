"""Fixture for the shared ConformerLayer, made by the OFFICIAL Cohere Transcribe 2 encoder block (transformers @ 1d95f4f0,
`CohereAsrV2EncoderBlock`, run unchanged in the hartsy-ref:cpu image; see official_ref.py for how the files get there).

A tiny random block (width 32, 4 heads, kernel 5) is run over 11 frames of which 9 are valid, with the padding mask the encoder builds
(`create_bidirectional_mask` for attention, the `(batch, 1, 1, frames)` conv mask for the convolution module). The batch norm has random
running statistics and runs in eval mode. The input is small (std 0.03) so that the RMS norm epsilon (1e-5 here) visibly matters: an
engine using 1e-6 must fail this fixture.

usage (in the container): python make_block_fixture.py <out.safetensors>
"""
import sys

import numpy as np
import torch
from safetensors.numpy import save_file
from transformers.masking_utils import create_bidirectional_mask
from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2 as modeling
from transformers.models.cohere_asr_v2.configuration_cohere_asr_v2 import CohereAsrV2EncoderConfig

FRAMES, VALID = 11, 9


def main():
    torch.manual_seed(1216)
    config = CohereAsrV2EncoderConfig(
        hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=48, conv_kernel_size=5,
        rms_norm_eps=1e-5, num_mel_bins=16, subsampling_conv_channels=8,
    )
    encoder = modeling.CohereAsrV2Encoder(config).eval()
    block = encoder.layers[0]
    # random weights everywhere, including norms, QK norms and the batch norm statistics
    with torch.no_grad():
        for name, parameter in block.named_parameters():
            parameter.copy_(torch.randn_like(parameter) * (0.25 if parameter.dim() > 1 else 0.3) + (1.0 if "norm" in name and name.endswith("weight") else 0.0))
        norm = block.conv.norm
        norm.running_mean.copy_(torch.randn_like(norm.running_mean) * 0.2)
        norm.running_var.copy_(torch.rand_like(norm.running_var) + 0.5)
    x = torch.randn(1, FRAMES, config.hidden_size) * 0.03
    valid = torch.zeros(1, FRAMES, dtype=torch.bool)
    valid[:, :VALID] = True
    position_ids = torch.arange(FRAMES)[None]
    position_embeddings = encoder.rotary_emb(x, position_ids)
    attention_mask = create_bidirectional_mask(config=config, inputs_embeds=x, attention_mask=valid)
    conv_mask = valid[:, None, None, :]
    with torch.inference_mode():
        masked = block(x, attention_mask=attention_mask, conv_mask=conv_mask, position_embeddings=position_embeddings)
        unmasked = block(x, position_embeddings=position_embeddings)
    tensors = {f"w.{name}": parameter.detach().numpy().copy() for name, parameter in block.named_parameters()}
    tensors.update({f"w.{name}": buffer.detach().numpy().copy() for name, buffer in block.named_buffers() if "running" in name})
    tensors["x"] = x[0].numpy().copy()
    tensors["masked"] = masked[0].numpy().copy()
    tensors["unmasked"] = unmasked[0].numpy().copy()
    tensors["valid_frames"] = np.array([VALID], dtype=np.int64)
    save_file(tensors, sys.argv[1])
    print(sorted(tensors), float((masked[0, :VALID] - unmasked[0, :VALID]).abs().max()))
    print("rope", config.rope_parameters, "attention_bias", config.attention_bias)


if __name__ == "__main__":
    main()
