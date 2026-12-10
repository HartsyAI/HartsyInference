"""Dumps upstream MovieRoll's own get_nd_rotary_pos_embed tables (CPU, float32) for given (T,H,W) grids: cos and sin [T*H*W, 128] with each frequency repeated for both elements of its pair.
usage: python -I dump_rope.py <upstream-root> <out.safetensors> T,H,W [T,H,W ...]"""
import importlib.util
import sys

import torch
from safetensors.torch import save_file

root, out = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("posemb_layers", root + "/movieroll/models/transformers/modules/posemb_layers.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
tensors = {}
for arg in sys.argv[3:]:
    t, h, w = (int(v) for v in arg.split(","))
    cos, sin = mod.get_nd_rotary_pos_embed([16, 56, 56], (t, h, w), theta=256.0, theta_rescale_factor=1.0, interpolation_factor=1.0, device="cpu")
    print(arg, tuple(cos.shape), cos.dtype, flush=True)
    tensors[f"cos_{t}_{h}_{w}"] = cos.contiguous()
    tensors[f"sin_{t}_{h}_{w}"] = sin.contiguous()
save_file(tensors, out)
