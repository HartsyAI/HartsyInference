"""FLUX.2 Klein 9B on its real weights: diffusers' half of the layer diff, and the score.

Reads what Klein9BRealWeightParityTests wrote to a folder (inputs.safetensors, engine.safetensors, engine.json), runs
diffusers' Flux2Transformer2DModel on the same noise and prompt features with the schedule Flux2KleinPipeline builds,
and prints the relative RMS of every stage of the first forward and of the latent after every step.

The whole model never has to fit: the module tree is built on the meta device, and each block's weights are read from
the checkpoint by offset when the block runs and dropped after it, so a 12 GB card and a small host are enough. A BFL
single file goes through diffusers' own key converter; a diffusers shard folder is read as it is.

It runs the model twice side by side, in bf16 and in fp32. The fp32 run upcasts the bf16 weights, which is exact, so it
is the floor, and diffusers' own bf16 distance from it is the yardstick for the engine's. The two runs share every read,
so a pass costs one read of the checkpoint. --device cpu (the default) is limited by the disk, not the arithmetic.

    python compare_klein_dit.py --dit flux-2-klein-9b.safetensors --run <KLEIN_PARITY_OUT> --vae flux2-vae.safetensors
"""
from __future__ import annotations

import argparse
import json
import struct
import threading
from pathlib import Path

import torch
from diffusers import Flux2Transformer2DModel
from diffusers.loaders.single_file_utils import convert_flux2_transformer_checkpoint_to_diffusers
from safetensors.torch import load_file, save_file

from dump_flux2_edit_tiny import timesteps_and_sigmas

# transformer/config.json of black-forest-labs/FLUX.2-klein-9B and -klein-base-9B.
CONFIG = dict(patch_size=1, in_channels=128, num_layers=8, num_single_layers=24, attention_head_dim=128, num_attention_heads=32,
              joint_attention_dim=12288, timestep_guidance_channels=256, mlp_ratio=3.0, axes_dims_rope=(32, 32, 32, 32),
              rope_theta=2000, eps=1e-6, guidance_embeds=False)
STORED = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


class Checkpoint:
    """Tensors read by offset from one safetensors file or a folder of shards (no mapping: a copy-on-write map of an
    18 GB file is charged to the Windows commit limit)."""

    def __init__(self, path: Path) -> None:
        self.where: dict[str, tuple[Path, int, int, str, list[int]]] = {}
        for file in sorted(path.glob("*.safetensors")) if path.is_dir() else [path]:
            with open(file, "rb") as handle:
                length = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(length))
            for name, info in header.items():
                if name != "__metadata__":
                    begin, end = info["data_offsets"]
                    self.where[name] = (file, 8 + length + begin, end - begin, info["dtype"], info["shape"])
        self.bfl = "x_embedder.weight" not in self.where

    def raw(self, name: str) -> torch.Tensor:
        file, offset, size, stored, shape = self.where[name]
        with open(file, "rb") as handle:
            handle.seek(offset)
            return torch.frombuffer(bytearray(handle.read(size)), dtype=STORED[stored]).reshape(shape)

    def read(self, names: list[str], device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        out = {name: self.raw(name).to(device) for name in names}
        if self.bfl:
            out = convert_flux2_transformer_checkpoint_to_diffusers(out)
        return {name: value.to(dtype) for name, value in out.items()}

    def module(self, prefix: str, device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """The weights of `transformer_blocks.N.` or `single_transformer_blocks.N.`, named as that block names them."""
        source = prefix.replace("single_transformer_blocks", "single_blocks").replace("transformer_blocks", "double_blocks") \
            if self.bfl else prefix
        names = [name for name in self.where if name.startswith(source)]
        return {name.removeprefix(prefix): value for name, value in self.read(names, device, dtype).items()}

    def shared(self, device: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        blocks = ("double_blocks.", "single_blocks.", "transformer_blocks.", "single_transformer_blocks.")
        return self.read([name for name in self.where if not name.startswith(blocks)], device, dtype)


class SharedBlocks:
    """One read per block for two models walking the blocks in the same order: the first to ask reads it, the other takes
    the copy, and neither gets more than one block ahead."""

    def __init__(self, checkpoint: Checkpoint, device: str) -> None:
        self.checkpoint, self.device = checkpoint, device
        self.ready: dict[str, dict[str, torch.Tensor]] = {}
        self.turn = threading.Condition()
        self.failed = False

    def module(self, prefix: str, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        with self.turn:
            while prefix not in self.ready and self.ready and not self.failed:
                self.turn.wait()
            if self.failed:
                raise RuntimeError("the other run failed")
            if prefix in self.ready:
                weights = self.ready.pop(prefix)
            else:
                weights = self.ready[prefix] = self.checkpoint.module(prefix, self.device, torch.bfloat16)
            self.turn.notify_all()
        return {name: value.to(dtype) for name, value in weights.items()}

    def fail(self) -> None:
        with self.turn:
            self.failed = True
            self.turn.notify_all()


def build(checkpoint: Checkpoint, blocks: SharedBlocks, device: str, dtype: torch.dtype, tap) -> Flux2Transformer2DModel:
    with torch.device("meta"):
        model = Flux2Transformer2DModel(**CONFIG).eval()
    missing, unexpected = model.load_state_dict(checkpoint.shared(device, dtype), strict=False, assign=True)
    streamed = ("transformer_blocks.", "single_transformer_blocks.")
    assert not unexpected and all(name.startswith(streamed) for name in missing), (unexpected, missing[:5])
    # Both hold plain attributes, not weights, that the meta construction may have left behind.
    model.pos_embed = type(model.pos_embed)(theta=CONFIG["rope_theta"], axes_dim=list(CONFIG["axes_dims_rope"]))

    def stream(block: torch.nn.Module, prefix: str, name: str) -> None:
        def load(module, *_):
            module.load_state_dict(blocks.module(prefix, dtype), strict=True, assign=True)

        def drop(module, _args, output):
            if isinstance(output, tuple):  # a double block returns (text, image)
                tap(f"{name}.txt", output[0])
                tap(f"{name}.img", output[1])
            else:
                tap(name, output)
            module.to_empty(device="meta")

        block.register_forward_pre_hook(load)
        block.register_forward_hook(drop)

    for i, block in enumerate(model.transformer_blocks):
        stream(block, f"transformer_blocks.{i}.", f"double.{i}")
    for i, block in enumerate(model.single_transformer_blocks):
        stream(block, f"single_transformer_blocks.{i}.", f"single.{i}")
    model.x_embedder.register_forward_hook(lambda _m, _a, output: tap("embed.img", output))
    model.context_embedder.register_forward_hook(lambda _m, _a, output: tap("embed.txt", output))
    return model


def rel_rms(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual, expected = actual.double(), expected.double()
    return float((actual - expected).norm() / expected.norm())


def run_diffusers(checkpoint: Checkpoint, blocks: SharedBlocks, settings: dict, inputs: dict[str, torch.Tensor], unpack,
                  device: str, dtype: torch.dtype, name: str) -> dict[str, torch.Tensor]:
    stages: dict[str, torch.Tensor] = {}

    def tap(stage: str, value: torch.Tensor) -> None:
        if stage not in stages:
            stages[stage] = value.detach().float().cpu()

    model = build(checkpoint, blocks, device, dtype, tap)
    height, width = inputs["noise"].shape[2:]
    latents = inputs["noise"].flatten(2).transpose(1, 2)
    image_ids = torch.tensor([[[0, h, w, 0] for h in range(height) for w in range(width)]], dtype=torch.float32, device=device)
    text_ids = torch.tensor([[[0, 0, 0, i] for i in range(inputs["cond"].shape[1])]], dtype=torch.float32, device=device)
    scheduler, _ = timesteps_and_sigmas(height * width, settings["steps"])
    with torch.no_grad():
        for i, t in enumerate(scheduler.timesteps):
            def velocity(text: torch.Tensor) -> torch.Tensor:
                return model(hidden_states=latents.to(dtype), encoder_hidden_states=text.to(dtype),
                             timestep=(t.expand(1) / 1000).to(device, dtype), img_ids=image_ids, txt_ids=text_ids,
                             guidance=None, return_dict=False)[0].float()

            prediction = velocity(inputs["cond"])
            if settings["cfg"] > 1:
                negative = velocity(inputs["uncond"])
                prediction = negative + settings["cfg"] * (prediction - negative)
            latents = scheduler.step(prediction, t, latents, return_dict=False)[0]
            stages[f"latent.{i}"] = unpack(latents)
            print(f"{name} step {i + 1}/{settings['steps']}", flush=True)
    return stages


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dit", required=True, help="the checkpoint the engine ran: a single file or a diffusers shard folder")
    parser.add_argument("--run", required=True, help="the folder Klein9BRealWeightParityTests wrote")
    parser.add_argument("--vae", required=True, help="the VAE file the engine used, for its BatchNorm statistics (per-step latents)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    run = Path(args.run)
    settings = json.loads((run / "engine.json").read_text(encoding="utf-8"))
    inputs = {name: value.to(args.device) for name, value in load_file(str(run / "inputs.safetensors")).items()}
    engine = load_file(str(run / "engine.safetensors"))
    height, width = inputs["noise"].shape[2:]
    scheduler, mu = timesteps_and_sigmas(height * width, settings["steps"])
    print(f"mu {mu:.6f}, sigmas", [round(float(s), 6) for s in scheduler.sigmas], flush=True)

    vae = Checkpoint(Path(args.vae))
    mean = vae.raw("bn.running_mean").float().view(1, -1, 1, 1)
    std = torch.sqrt(vae.raw("bn.running_var").float() + 1e-4).view(1, -1, 1, 1)

    def unpack(packed: torch.Tensor) -> torch.Tensor:
        """BatchNorm undone and the 2x2 patches unfolded, as the engine keeps its per-step latent: [1, 32, 2h, 2w]."""
        patched = packed.float().cpu().transpose(1, 2).reshape(1, 128, height, width) * std + mean
        return patched.reshape(1, 32, 2, 2, height, width).permute(0, 1, 4, 2, 5, 3).reshape(1, 32, 2 * height, 2 * width)

    checkpoint = Checkpoint(Path(args.dit))
    blocks = SharedBlocks(checkpoint, args.device)
    results: dict[str, dict[str, torch.Tensor]] = {}

    def work(name: str, dtype: torch.dtype) -> None:
        try:
            results[name] = run_diffusers(checkpoint, blocks, settings, inputs, unpack, args.device, dtype, name)
        except BaseException:
            blocks.fail()
            raise

    threads = [threading.Thread(target=work, args=item) for item in (("bf16", torch.bfloat16), ("fp32", torch.float32))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if len(results) != 2:
        raise SystemExit("a diffusers run failed; see the traceback above")

    bf16, fp32 = results["bf16"], results["fp32"]
    assert set(fp32) == set(engine), sorted(set(fp32) ^ set(engine))
    for name, stages in results.items():
        save_file({stage: value.contiguous() for stage, value in stages.items()}, str(run / f"diffusers_{name}.safetensors"))
    scores = {stage: {"engine_vs_fp32": rel_rms(engine[stage], fp32[stage]), "bf16_vs_fp32": rel_rms(bf16[stage], fp32[stage]),
                      "engine_vs_bf16": rel_rms(engine[stage], bf16[stage])} for stage in fp32}
    print(f"{'stage':<16} {'engine vs fp32':>15} {'bf16 vs fp32':>15} {'engine vs bf16':>15}")
    for stage, score in scores.items():
        print(f"{stage:<16} {score['engine_vs_fp32']:>15.3e} {score['bf16_vs_fp32']:>15.3e} {score['engine_vs_bf16']:>15.3e}")
    (run / "scores.json").write_text(json.dumps(scores, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
