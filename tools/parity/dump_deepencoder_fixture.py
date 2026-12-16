"""Dumps a tiny DeepEncoder fixture (SAM ViT + CLIP-L trunk) from the upstream baidu/Unlimited-SVG `deepencoder.py`.

The upstream file is loaded as it is (pinned revision cc45db73, MIT); only `easydict` is replaced by a 10-line stand-in because that package
is not installed. Random weights, a saved input and the outputs of each stage go into one safetensors file that the unit tests read, so the
shared ViT parts are checked against upstream code without the 6.7 GB checkpoint.

    python -I tools/parity/dump_deepencoder_fixture.py <deepencoder.py> <out.safetensors>
"""
import importlib.util
import sys
import types

import torch
import torch.nn as nn
from safetensors.torch import save_file


class AttrDict(dict):
    __getattr__ = dict.get

    def __setattr__(self, key, value):
        self[key] = value


sys.modules["easydict"] = types.SimpleNamespace(EasyDict=AttrDict)
spec = importlib.util.spec_from_file_location("deepencoder", sys.argv[1])
de = importlib.util.module_from_spec(spec)
spec.loader.exec_module(de)

torch.manual_seed(1234)


def randomise(module, scale):
    for name, p in module.named_parameters():
        with torch.no_grad():
            if p.ndim == 1 and (name.endswith("norm1.weight") or name.endswith("norm2.weight") or "layer_norm" in name
                                or "layrnorm" in name or name.endswith(".1.weight") or name.endswith(".3.weight")):
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(scale * torch.randn_like(p))


tensors = {}

# --- SAM: pretrain grid 4 (img 64), run at 128 -> grid 8, window 3 (pads 8 -> 9), global blocks 1 and 3, four blocks
sam = de.ImageEncoderViT(img_size=64, patch_size=16, embed_dim=32, depth=4, num_heads=2, mlp_ratio=4, out_chans=16,
                         use_rel_pos=True, window_size=3, global_attn_indexes=[1, 3],
                         norm_layer=lambda d: nn.LayerNorm(d, eps=1e-6))
sam.net_2 = nn.Conv2d(16, 24, kernel_size=3, stride=2, padding=1, bias=False)
sam.net_3 = nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1, bias=False)
randomise(sam, 0.2)
sam.eval()
taps = {}
for i, blk in enumerate(sam.blocks):
    blk.register_forward_hook(lambda m, a, o, i=i: taps.__setitem__(f"sam_block{i}", o.detach().reshape(1, -1, o.shape[-1])))
sam.neck.register_forward_hook(lambda m, a, o: taps.__setitem__("sam_neck", o.detach().flatten(2).permute(0, 2, 1)))
image = torch.randn(1, 3, 128, 128)
with torch.no_grad():
    out = sam(image)
sam_tokens = out.flatten(2).permute(0, 2, 1)
for k, v in sam.state_dict().items():
    tensors["sam." + k] = v.contiguous()
tensors["sam_input"] = image
tensors["sam_output"] = sam_tokens.contiguous()
for k, v in taps.items():
    tensors[k] = v.contiguous()

# --- The same SAM encoder at an input smaller than its pretraining grid (32 px = a 2x2 grid against 4x4): position grid and every
# relative-position table shrink, as for the 640-pixel local tiles of a larger model. Neck output without the stride-2 convs is tapped too.
image_small = torch.randn(1, 3, 32, 32)
with torch.no_grad():
    sam_small = sam(image_small).flatten(2).permute(0, 2, 1)
tensors["sam_small_input"] = image_small
tensors["sam_small_output"] = sam_small.contiguous()
tensors["sam_small_neck"] = taps["sam_neck"].contiguous()

# --- One upstream Block on a grid that is not square (5 x 8), windowed (window 3 pads to 6 x 9) and global (tables trained for 4 x 4)
for name, window in (("nsq_window", 3), ("nsq_global", 0)):
    blk = de.Block(dim=32, num_heads=2, mlp_ratio=4, norm_layer=lambda d: nn.LayerNorm(d, eps=1e-6), use_rel_pos=True,
                   window_size=window, input_size=(4, 4))
    randomise(blk, 0.2)
    blk.eval()
    x = 0.03 * torch.randn(1, 5, 8, 32)   # small variance: a LayerNorm epsilon of 1e-5 instead of 1e-6 then shows as ~0.5% of the normalised input
    with torch.no_grad():
        y = blk(x)
    for k, v in blk.state_dict().items():
        tensors[f"{name}.{k}"] = v.contiguous()
    tensors[f"{name}_input"] = x.reshape(1, 40, 32).contiguous()
    tensors[f"{name}_output"] = y.reshape(1, 40, 32).contiguous()

# --- CLIP-L style trunk: positions trained for a 2x2 grid, fed a 4x4 patch grid
cfg = de.adict(num_layers=2, hidden_size=32, num_heads=2, num_attention_heads=2, ffn_hidden_size=64, seq_length=64,
               max_position_embeddings=64, use_flash_attn=False, understand_projector_stride=2, hidden_dropout=0.0,
               attention_dropout=0.0, no_persist_layer_norm=False, layernorm_epsilon=1e-5, pre_layernorm_epsilon=1e-5,
               image_size=28, patch_size=14, recompute_list=[])
clip = de.VitModel(cfg=cfg)
randomise(clip, 0.2)
clip.eval()
patch_embeds = torch.randn(1, 32, 4, 4)
with torch.no_grad():
    clip_out = clip(torch.zeros(1, 3, 56, 56), patch_embeds)
for k, v in clip.state_dict().items():
    if "position_ids" in k:
        continue
    tensors["clip." + k] = v.contiguous()
tensors["clip_input"] = patch_embeds.flatten(2).permute(0, 2, 1).contiguous()
tensors["clip_output"] = clip_out.contiguous()

# The same trunk at a 1 x 1 patch grid (positions trained for 2 x 2 shrink)
patch_small = torch.randn(1, 32, 1, 1)
with torch.no_grad():
    clip_small = clip(torch.zeros(1, 3, 56, 56), patch_small)
tensors["clip_small_input"] = patch_small.flatten(2).permute(0, 2, 1).contiguous()
tensors["clip_small_output"] = clip_small.contiguous()

# --- Assembly as modeling_unlimitedsvg.py lays it out for the global view: CLIP reads SAM's output as its patch embeddings, the two are
# concatenated per token, a linear projector follows, every grid row gets the row-end token, and the view separator closes the sequence.
sam_grid = sam_tokens.shape[1]
projector = nn.Linear(32 + 32, 24)
randomise(projector, 0.2)
image_newline = 0.2 * torch.randn(24)
view_seperator = 0.2 * torch.randn(24)
with torch.no_grad():
    sam_out = sam(image)                                   # [1, 32, 2, 2]
    clip_asm = clip(torch.zeros(1, 3, 56, 56), sam_out)    # [1, 1 + 4, 32]
    features = torch.cat((clip_asm[:, 1:], sam_out.flatten(2).permute(0, 2, 1)), dim=-1)
    projected = projector(features)
    _, hw, n_dim = projected.shape
    side = int(hw ** 0.5)
    grid_rows = projected.view(side, side, n_dim)
    grid_rows = torch.cat([grid_rows, image_newline[None, None, :].expand(side, 1, n_dim)], dim=1).view(-1, n_dim)
    assembled = torch.cat([grid_rows, view_seperator[None, :]], dim=0)
tensors["asm.projector.layers.weight"] = projector.weight.detach().contiguous()
tensors["asm.projector.layers.bias"] = projector.bias.detach().contiguous()
tensors["asm.image_newline"] = image_newline.contiguous()
tensors["asm.view_seperator"] = view_seperator.contiguous()
tensors["asm_clip_output"] = clip_asm.contiguous()
tensors["asm_output"] = assembled.contiguous()

save_file(tensors, sys.argv[2], metadata={"format": "pt", "source": "baidu/Unlimited-SVG@cc45db73 deepencoder.py"})
print("wrote", len(tensors), "tensors")
