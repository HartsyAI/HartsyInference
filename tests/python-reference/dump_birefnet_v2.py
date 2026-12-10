"""Offline reference dump for the C# BiRefNet-v2 port (never imported by engine code).

Runs the upstream PyTorch model (remote code of huggingface.co/ZhengPeng7/BiRefNet-V2-DIS5K) in F32 on the weights of the repack the engine loads
(Comfy-Org/BiRefNet-v2), and writes the input, the normalized network input, the taps of every stage, the logits and the 8-bit matte.

    python -I dump_birefnet_v2.py --code-dir <dir with birefnet_v2_pkg/> --timm-dir <a pytorch-image-models source tree, 1.0.23 or newer> \
        --weights birefnet_v2_dis5k_bf16.safetensors --backbone dino_v3_l --image photo.png --out <dir>

<code-dir>/birefnet_v2_pkg/ holds the repo's blocks_birefnet_v2.py, configuration_birefnet_v2.py and modeling_birefnet_v2.py and an empty __init__.py.
The lite checkpoint takes --backbone dino_v3_s_plus. --device cuda also prints forward times and peak memory, in F32 and under the model's own
bfloat16 autocast.
"""

import argparse
import os
import re
import sys
import time

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torchvision import transforms


def repack_name(key: str) -> str:
    """The repack's name of an upstream decoder or squeeze key: Sequential indices that only wrap one module are gone."""
    key = key.replace("squeeze_module.0.", "squeeze_module.").replace("decoder.conv_out1.0.", "decoder.conv_out1.")
    key = re.sub(r"(pyramid_necks\.\d)\.conv\.", r"\1.", key)
    key = key.replace("decoder.or_module.stages.", "decoder.or_module.").replace("gdt_convs_attn.0.", "gdt_convs_attn.")
    # build_norm_layer is Sequential(to_channels_last, LayerNorm, to_channels_first): the LayerNorm is its element 1.
    key = re.sub(r"(norm_in|norm_out|norm1|norm|shortcut\.1|boundary_branch\.[14]|global_avg_pool\.2|[qk]v?_proj\.1|blocks\.[14]|feat\.[14])\.1\.(weight|bias)$",
                 r"\1.\2", key)
    return key


def backbone_state(weights: dict, gated: bool) -> dict:
    """The repack's Hugging Face names as timm's."""
    out = {}
    for key, value in weights.items():
        if not key.startswith("bb."):
            continue
        name = key[3:]
        if name.startswith("embeddings."):
            out[{"embeddings.cls_token": "cls_token", "embeddings.register_tokens": "reg_token",
                 "embeddings.patch_embeddings.weight": "patch_embed.proj.weight",
                 "embeddings.patch_embeddings.bias": "patch_embed.proj.bias"}[name]] = value
            continue
        layer, rest = re.match(r"layer\.(\d+)\.(.+)", name).groups()
        if rest == "attention.q_proj.weight":
            parts = [weights[f"bb.layer.{layer}.attention.{p}_proj.weight"] for p in "qkv"]
            out[f"blocks.{layer}.attn.qkv.weight"] = torch.cat(parts)
        elif re.match(r"attention\.[kv]_proj", rest):
            continue
        else:
            rest = rest.replace("attention.o_proj", "attn.proj").replace("layer_scale1.lambda1", "gamma_1").replace("layer_scale2.lambda1", "gamma_2")
            rest = rest.replace("mlp.gate_proj", "mlp.fc1_g").replace("mlp.up_proj", "mlp.fc1_x" if gated else "mlp.fc1").replace("mlp.down_proj", "mlp.fc2")
            out[f"blocks.{layer}.{rest}"] = value
    return {f"bb.model.{name}": value for name, value in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-dir", required=True)
    parser.add_argument("--timm-dir", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--backbone", default="dino_v3_l", choices=["dino_v3_l", "dino_v3_s_plus"])
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--size", default="1024x1024", help="network input as WIDTHxHEIGHT, both multiples of 32; upstream resizes to its configured size, 1024x1024")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()

    sys.path[:0] = [args.code_dir, args.timm_dir]
    from birefnet_v2_pkg.configuration_birefnet_v2 import BiRefNetV2Config
    from birefnet_v2_pkg.modeling_birefnet_v2 import BiRefNetV2

    torch.set_grad_enabled(False)
    size = tuple(int(side) for side in args.size.split("x"))
    model = BiRefNetV2(BiRefNetV2Config(bb=args.backbone, size=size, ir_size=size)).float().eval()
    weights = {name: value.float() for name, value in load_file(args.weights).items()}
    state, used = backbone_state(weights, args.backbone == "dino_v3_s_plus"), {name for name in weights if name.startswith("bb.")}
    for key in model.state_dict():
        if not key.startswith("bb.") and repack_name(key) in weights:
            state[key] = weights[repack_name(key)]
            used.add(repack_name(key))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [key for key in missing if "conv_ms_spvns" not in key and "gdt_convs_pred" not in key]  # training-only heads
    if missing or unexpected or used != set(weights):
        sys.exit(f"missing={missing[:8]} unexpected={unexpected[:8]} unused={sorted(set(weights) - used)[:8]}")
    model = model.to(args.device)

    rgb = np.asarray(Image.open(args.image).convert("RGB"), dtype=np.uint8)
    transform = transforms.Compose([
        transforms.Resize(size[::-1]), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    pixels = transform(Image.fromarray(rgb)).unsqueeze(0)

    def forward() -> torch.Tensor:
        # The model wraps its forward in bfloat16 autocast on CUDA; its own F32 path is what the C# port is compared with.
        if args.device == "cpu":
            return model(pixels)[-1]
        with torch.autocast("cuda", enabled=False):
            x = pixels.cuda()
            x1, x2, x3, x4 = model.bb(x)
            return model.decoder([x, x1, x2, x3, model.squeeze_module(x4)])[-1].float().cpu()

    if args.device == "cuda":
        # Timed before the taps are attached: they copy every stage to the host. cuDNN convolutions use TF32 unless told not to.
        for label, run, tf32 in (("exact f32", forward, False), ("f32 with TF32", forward, True), ("bf16 autocast", lambda: model(pixels.cuda())[-1].cpu(), True)):
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
            torch.cuda.reset_peak_memory_stats()
            for attempt in range(4):
                started = time.perf_counter()
                run()
                print(f"{label} forward {attempt}: {time.perf_counter() - started:.3f} s")
            print(f"{label} peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")

    taps = {}

    def tap(name):
        return lambda module, inputs, output: taps.__setitem__(name, output.detach().float().cpu().clone())

    model.bb.register_forward_hook(lambda m, i, o: taps.update({f"bb_{n}": t.detach().float().cpu().clone() for n, t in enumerate(o)}))
    model.squeeze_module.register_forward_hook(tap("squeeze_out"))
    for stage in range(5):
        model.decoder.inward_refs[str(stage)].register_forward_hook(tap(f"inward_ref{stage}_out"))
    for stage in range(4):
        model.decoder.decoder_blocks[stage].register_forward_hook(tap(f"decoder_block{stage}_out"))
    for stage in range(3):
        model.decoder.or_module.stages[stage].register_forward_hook(tap(f"or_stage{stage}_out"))

    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        # What the model's own bf16 autocast costs against its F32 path, stage by stage: the yardstick for the engine's default knobs.
        taps.clear()
        half_logits = model(pixels.cuda())[-1].float().cpu()
        half = {**taps, "logits": half_logits}
        taps.clear()
        exact = {"logits": forward(), **taps}
        for name in sorted(exact, key=list(half).index):
            error = (half[name].float() - exact[name].float()).double()
            print(f"bf16 autocast {name}: relRMS {float(error.norm() / exact[name].double().norm()):.2e}")
        levels = [np.asarray(transforms.functional.to_pil_image(value.sigmoid()[0]).resize((rgb.shape[1], rgb.shape[0])), dtype=np.int32)
                  for value in (half["logits"], exact["logits"])]
        print(f"bf16 autocast matte: max {np.abs(levels[0] - levels[1]).max()} levels, {(np.abs(levels[0] - levels[1]) > 1).sum()} pixels off by more than one")
    taps.clear()
    logits = forward()
    matte = transforms.functional.to_pil_image(logits.sigmoid()[0]).resize((rgb.shape[1], rgb.shape[0]))

    tensors = {"input_rgb": torch.from_numpy(rgb.astype(np.float32)), "pixels": pixels, "logits": logits,
               "mask_u8": torch.from_numpy(np.asarray(matte, dtype=np.float32)), **taps}
    os.makedirs(args.out, exist_ok=True)
    save_file({name: value.contiguous() for name, value in tensors.items()}, os.path.join(args.out, "reference.safetensors"))
    print(f"wrote {args.out} with {len(tensors)} tensors; logits range [{float(logits.min()):.4f}, {float(logits.max()):.4f}]")


if __name__ == "__main__":
    main()
