"""Regenerate Inkling2VisionParityTests' tiny native checkpoint and reference rows with transformers 5.27.1, torch 2.6.0 CPU."""
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel

root = Path(__file__).resolve().parents[1] / "HartsyInference.LLM.Tests/Fixtures/Inkling2"
root.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
cfg = Inkling2VisionConfig(hidden_size=8, num_hidden_layers=1, num_attention_heads=2, patch_size=2,
                           posemb_grid_size=2, projection_hidden_dim=8, text_hidden_size=4, mlp_ratio=1.5,
                           _attn_implementation="eager")
model = Inkling2VisionModel(cfg).eval()
params = dict(model.named_parameters())
raw = {}


def assign(name, original, seed, offset=0.0):
    param = params[name]
    i = torch.arange(param.numel(), dtype=torch.int32)
    weight = offset + ((i * 19 + seed * 11 + i * i * 3 + seed * i * 2) % 37 - 18) / 64.0
    if seed == 1:
        # The GGUF convolution in the unit fixture stores CHW patches, the release uses HWC.
        weight = weight.view(8, 3, 4).transpose(1, 2)
    param.data.copy_(weight.reshape_as(param))
    raw["model.visual." + original] = param.detach().bfloat16().contiguous()


assign("embeddings.patch_embedding.weight", "backbone.embeddings.patch_embedding.weight", 1)
assign("embeddings.position_embedding.weight", "backbone.embeddings.position_embedding", 2)
assign("embeddings.class_embedding", "backbone.embeddings.class_embedding", 3)
assign("embeddings.cls_position_embedding", "backbone.embeddings.cls_position_embedding", 4)
for name, original, seed in [
    ("pre_layernorm", "ln_pre", 5),
    ("layers.0.layernorm_before", "layers.0.ln_1", 7),
    ("layers.0.self_attn.q_proj", "layers.0.self_attn.q_proj", 9),
    ("layers.0.self_attn.k_proj", "layers.0.self_attn.k_proj", 11),
    ("layers.0.self_attn.v_proj", "layers.0.self_attn.v_proj", 13),
    ("layers.0.self_attn.out_proj", "layers.0.self_attn.out_proj", 15),
    ("layers.0.layernorm_after", "layers.0.ln_2", 18),
    ("layers.0.mlp.fc1", "layers.0.mlp.c_fc", 20),
    ("layers.0.mlp.fc2", "layers.0.mlp.c_proj", 22),
]:
    assign(name + ".weight", "backbone." + original + ".weight", seed, 1.0 if "norm" in name else 0.0)
    assign(name + ".bias", "backbone." + original + ".bias", seed + 1)
assign("layers.0.lambda_1", "backbone.layers.0.ls_1.gamma", 17)
assign("layers.0.lambda_2", "backbone.layers.0.ls_2.gamma", 24)
assign("merger.linear_1.weight", "proj_in.weight", 25)
assign("merger.linear_2.weight", "proj_out.weight", 26)
assert len(raw) == len(params)

rgb = torch.arange(45).reshape(3, 5, 3).float() * 5
pixels = (torch.nn.functional.pad(rgb, (0, 0, 0, 3, 0, 1), value=-1.0) - 127.5) / 127.5
tiles = pixels.reshape(4, 2, 4, 3).transpose(0, 1)
with torch.no_grad():
    features = model(pixel_values=tiles, image_grid_thw=torch.tensor([[1, 1, 2]])).pooler_output
print(features.flatten().tolist())
save_file(raw, root / "vision.safetensors")
