"""Build trusted, offline CPU smoke manifests from MemoryCampaign's headers.jsonl.

Run recipes.py HEADERS FAMILY MODELS_ROOT NEW_MANIFEST. Supply --weights to
override the primary file for image, video or vision. This lets a checkpoint
live outside the root that supplies its side models. Use --image for vision.
Speech enumerates installed English voices. Set ESPEAK_DATA_DIR for Kokoro and
keep it unchanged when running the CLI. An explicit --voice limits the sweep.

Use the same trusted cache/environment for generation and replay. No downloads,
model loads or writes to the model tree. Preflight validates the scanned weights
and companion layout, not inference. Guards are conservative test thresholds,
not the engine forecast. One-step generations check execution, not quality.
"""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re


def observations(path):
    """The scanner appends results on resume. A failure supersedes a previous success."""
    latest = {}
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            row = json.loads(line)
            latest[row["Identity"]] = row
    return latest


def require(condition, message):
    if not condition:
        raise ValueError(message)


def scanned(scan, path, status):
    """Match the inventory's physical ID, including hard-link aliases."""
    stat = path.stat()
    identity = f"{stat.st_dev}-{stat.st_ino}" if stat.st_ino else str(path.resolve())
    record = scan.get(identity)
    require(record and record["Status"] == status and stat.st_size == record["Bytes"]
            and record["ModifiedTicks"] == stat.st_mtime_ns // 100 + 621355968000000000,
            f"Missing, failed or stale header scan for {path}")
    require(not getattr(stat, "st_file_attributes", 0) & 0x200, f"Sparse checkpoint {path}")
    return record


def tensors(scan, path, expected):
    """Read only a bounded safetensors header after confirming the engine scanned this exact file."""
    record = scanned(scan, path, "header")
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        require(0 < length <= 8 << 20 and length + 8 < record["Bytes"], f"Invalid header size for {path}")
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    require(len(header) == record["Tensors"], f"Tensor count changed for {path}")
    for key, shape in expected.items():
        require(header.get(key, {}).get("shape") == shape, f"Expected {key} {shape} in {path}")
    return header


def case(family, root, modality, files, arguments, extension, launch, timeout):
    paths = list(dict.fromkeys(files))
    for path in paths:
        require(path.is_file() and path.stat().st_size > 0, f"Missing asset {path}")
    idle = modality in ("Image", "Video")
    return dict(Modality=modality, Model=family, Root=str(root), Files=list(map(str, paths)),
                Arguments=arguments, Extension=extension, Backend="cpu", TimeoutSeconds=timeout,
                HostGuard=dict(LaunchRamMiB=launch, LaunchCommitMiB=launch + (4096 if idle else 2048),
                               MinimumRamMiB=8192 if idle else 3072,
                               MinimumCommitMiB=10240 if idle else 5120, WaitSeconds=0))


def pocket_voice(scan, path):
    """PocketTtsVoice.Load slices six [K/V, batch, prefix, heads, head width] caches."""
    header = tensors(scan, path, {})
    prefix = None
    for layer in range(6):
        key = f"transformer.layers.{layer}.self_attn/cache"
        shape = header.get(key, {}).get("shape", [])
        require(header.get(key, {}).get("dtype") == "F32"
                and len(shape) == 5 and shape[:2] == [2, 1] and shape[3:] == [16, 64]
                and 0 < shape[2] <= 512 and (prefix is None or prefix == shape[2]),
                f"Invalid speaker state {key} in {path}")
        prefix = shape[2]


def speech(scan, family, root, voice=None):
    audio = root / "audio"
    kokoro = family == "kokoro"
    if kokoro:
        repo = audio / "tts/hexgrad--Kokoro-82M"
        weights = audio / "tts/Hartsy--kokoro-82m-safetensors/kokoro-82m.safetensors"
        tensors(scan, weights, {"bert.embeddings.word_embeddings.weight": [178, 128],
                                "bert_encoder.weight": [512, 768]})
        config = repo / "config.json"
        require(json.loads(config.read_bytes()).get("vocab"), f"Missing vocabulary in {config}")
        require(os.environ.get("ESPEAK_DATA_DIR"), "Set ESPEAK_DATA_DIR to installed espeak-ng-data")
        data = Path(os.environ["ESPEAK_DATA_DIR"]).resolve(strict=True)
        shared = [weights, config, audio / "cmudict.dict", audio / "misaki_us_gold.json",
                  audio / "misaki_us_silver.json",
                  *(data / f for f in ("phontab", "phondata", "phonindex", "intonations", "en_dict"))]
        directory, suffix, default = repo / "voices", ".bin", "af_heart"
        pattern = r"[ab][fm]_[a-z0-9_]+"
    else:
        repo = audio / "tts/kyutai--pocket-tts-without-voice-cloning"
        weights = repo / "languages/english/model.safetensors"
        tensors(scan, weights, {"flow_lm.bos_before_voice": [1, 1, 1024],
                                "flow_lm.conditioner.embed.weight": [4001, 1024]})
        shared = [weights, repo / "tokenizer.model"]
        directory, suffix, default = weights.parent / "embeddings", ".safetensors", "alba"
        pattern = r"[a-z][a-z0-9_]*"

    if voice is not None:
        require(re.fullmatch(pattern, voice), "Unsupported English voice ID")
        names = [voice]
    else:
        names = sorted(p.stem for p in directory.glob("*" + suffix) if re.fullmatch(pattern, p.stem))
    require(names, f"No installed English voices in {directory}")
    # Both loaders initialize the default speaker even for a different selected voice.
    packs = {name: directory / (name + suffix) for name in [default, *names]}
    for pack in packs.values():
        if kokoro:
            # The reader marks raw .bin as uninspected. Kokoro accepts variable row counts.
            size = scanned(scan, pack, "uninspected-format")["Bytes"]
            require(0 < size <= 1 << 20 and size % (256 * 4) == 0, f"Expected float32 voice rows in {pack}")
        else:
            pocket_voice(scan, pack)
    for name in names:
        files = [*shared, packs[default], packs[name]]
        if kokoro and name.startswith("b"):
            files.extend([audio / "misaki_gb_gold.json", audio / "misaki_gb_silver.json"])
        yield case(family, root, "Speech", files, ["speak", "Ready.", "--voice", name, "--seed", "42"],
                   ".wav", 4864 if kokoro else 4608, 180)


@dataclass(frozen=True)
class Profile:
    path: str
    shapes: dict
    launch: int
    companions: tuple = ()


QWEN = ("text_encoders/qwen_3_4b.safetensors", {"model.embed_tokens.weight": [151936, 2560]})
QWEN_VL = ("text_encoders/qwen3vl_4b.safetensors",
           {**QWEN[1], "model.visual.patch_embed.proj.weight": [1024, 3, 2, 16, 16]})
FLUX_VAE = ("VAE/Flux/ae.safetensors", {"decoder.conv_in.weight": [512, 16, 3, 3]})
FLUX2_VAE = ("VAE/Flux/flux2-vae.safetensors", {"bn.running_mean": [128]})
UMT5 = ("text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", {"shared.weight": [256384, 4096]})
PIXVID = "pixvid-t2v-1p3b-480p"
PROFILES = {
    "depthpro2-s": Profile("Vision/DepthPro2-S/model.safetensors",
                           {"decoder.convs.0.weight": [64, 48, 3, 3], "head.4.weight": [1, 32, 1, 1],
                            "encoder.blocks.0.attn.qkv.weight": [1152, 384]}, 3968),
    "da3-s": Profile("Vision/DA3-SMALL/model.safetensors",
                     {"model.head.scratch.refinenet4_aux.resConfUnit2.conv2.weight": [64, 64, 3, 3]}, 4608),
    "sdxl": Profile("Stable-Diffusion/SDXL/sd_xl_base_1.0.safetensors",
                    {"model.diffusion_model.input_blocks.0.0.weight": [320, 4, 3, 3],
                     "conditioner.embedders.0.transformer.text_model.embeddings.token_embedding.weight": [49408, 768],
                     "conditioner.embedders.1.model.token_embedding.weight": [49408, 1280],
                     "first_stage_model.decoder.conv_in.weight": [512, 4, 3, 3]}, 31744),
    "flux2-klein-4b": Profile("Stable-Diffusion/Flux2/flux-2-klein-4b.safetensors",
                              {"img_in.weight": [3072, 128]}, 33792, (QWEN, FLUX2_VAE)),
    "zimage": Profile("Stable-Diffusion/ZImage/z_image_turbo_int8_convrot.safetensors",
                      {"cap_embedder.1.weight": [3840, 2560],
                       "context_refiner.0.attention.out.weight": [3840, 3840]}, 38912, (QWEN, FLUX_VAE)),
    "flux3": Profile("Stable-Diffusion/Flux3/flux3-image-klein-int8-convrot.safetensors",
                     {"content_mode_blocks.image.0.attn_out.weight": [3072, 3072]}, 38912, (QWEN_VL, FLUX2_VAE)),
    PIXVID: Profile("PixVid/t2v-1p3b-480p/model-00001-of-00001.safetensors",
                    {"w_x.weight": [1536, 3, 1, 16, 16]}, 30720, (UMT5,)),
}


def visual(scan, family, root, weights=None, image=None):
    profile = PROFILES[family]
    primary = weights.resolve(strict=True) if weights else root / profile.path
    header = tensors(scan, primary, profile.shapes)
    if family in ("flux3", "zimage"):
        # The idle gates here were chosen for the INT8 builds specifically.
        key = ("content_mode_blocks.image.0.attn_out.weight" if family == "flux3"
               else "context_refiner.0.attention.out.weight")
        require(header[key]["dtype"] == "I8" and key + "_scale" in header, "Expected an INT8 ConvRot checkpoint")
    files = [primary]
    options = ["--model-path", str(primary)]
    if family in ("da3-s", "depthpro2-s"):
        require(image and image.is_file(), "Supply --image for a depth estimate")
        image = image.resolve(strict=True)
        with image.open("rb") as stream:
            prefix = stream.read(24)
        require(prefix[:8] == b"\x89PNG\r\n\x1a\n" and len(prefix) == 24
                and all(0 < int.from_bytes(prefix[n:n+4], "big") <= 512 for n in (16, 20)),
                "Use a PNG no larger than 512 x 512")
        if family == "da3-s":
            require(any(header.get(f"model.backbone.{layout}.camera_token", {}).get("shape") == [1, 2, 384]
                        for layout in ("pretrained", "embeddings")), "Expected DA3 small or its Comfy repack")
        else:
            options.extend(["--focal-px", "256"])
        return case(family, root, "Vision", [primary, image], ["vision", str(image), *options],
                    ".png", profile.launch, 240)

    require(image is None, "This generation profile is text-only")
    for path, shapes in profile.companions:
        tensors(scan, root / path, shapes)
        files.append(root / path)
    if family == PIXVID:
        config = primary.with_name("config.json")
        index = primary.with_name("model.safetensors.index.json")
        data = json.loads(config.read_bytes())
        release = dict(patch_size=16, pool=1, shift=15, sigma_min=0.05, width=832, height=480, num_frames=21)
        require(data["model_type"] == "pixvid-t2v" and data["model_name"] == "t2v-1p3b-480p"
                and all(data["config"].get(k) == v for k, v in release.items()), "Wrong PixVid release")
        mapping = json.loads(index.read_bytes())["weight_map"]
        require(set(mapping) == set(header) and set(mapping.values()) == {primary.name}, "PixVid shard mismatch")
        files.extend([config, index])
        options.extend(["--frames", "2"])
    modality = "Video" if family == PIXVID else "Image"
    args = [modality.lower(), "A blue ball on a white table.", *options,
            "--width", "128", "--height", "128", "--steps", "1", "--cfg", "1", "--seed", "42"]
    return case(family, root, modality, files, args, ".png", profile.launch, 1200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("headers", type=Path)
    parser.add_argument("family", choices=["pockettts", "kokoro", *PROFILES])
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--voice")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--image", type=Path)
    args = parser.parse_args()
    try:
        scan = observations(args.headers)
        root = args.root.resolve(strict=True)
        require(root.is_dir(), "Expected a model root")
        if args.family in PROFILES:
            require(args.voice is None, "--voice applies only to speech")
            jobs = [visual(scan, args.family, root, args.weights, args.image)]
        else:
            require(not args.weights and not args.image, "Speech uses the installed audio cache")
            jobs = list(speech(scan, args.family, root, args.voice))
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(jobs, stream, indent=2)
            stream.write("\n")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"{len(jobs)} CPU cases prepared. No inference performed.")


if __name__ == "__main__":
    main()
