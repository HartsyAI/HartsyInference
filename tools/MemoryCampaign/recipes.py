"""Build trusted, offline CPU smoke manifests from MemoryCampaign's headers.jsonl.

Run recipes.py HEADERS FAMILY MODELS_ROOT NEW_MANIFEST. Supply --weights to
override the primary file for image, video or vision. This lets a checkpoint
live outside the root that supplies its side models. Use --image for vision,
Hunyuan3D shape or Idol. Idol needs a cutout PNG and Pillow for its alpha check.
Mesh and FastFrames-S use catalog paths only.
Magenta RT3 takes its release folder directly and renders without a text style.
Speech enumerates installed English voices. Set ESPEAK_DATA_DIR for Kokoro and
keep it unchanged when running the CLI. An explicit --voice limits the sweep.
For Haru only, point MODELS_ROOT directly at the existing audio cache and
pass --recording with a short mono PCM16 WAV recorded at 24 kHz.

Use the same trusted cache/environment for generation and replay. No downloads,
model loads or writes to the model tree. Preflight validates the scanned weights
and companion layout, not inference. Guards are conservative test thresholds,
not the engine forecast. One-step generations check execution, not quality.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import struct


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


def case(family, root, modality, files, arguments, extension, launch, timeout, process_limit=None):
    paths = list(dict.fromkeys(files))
    for path in paths:
        require(path.is_file() and path.stat().st_size > 0, f"Missing asset {path}")
    idle = modality in ("Image", "Video", "Mesh", "LiveMusic")
    guard = dict(LaunchRamMiB=launch, LaunchCommitMiB=launch + (4096 if idle else 2048),
                 MinimumRamMiB=8192 if idle else 3072, MinimumCommitMiB=10240 if idle else 5120,
                 WaitSeconds=0)
    if process_limit is not None:
        guard["MaximumProcessMiB"] = process_limit
    return dict(Modality=modality, Model=family, Root=str(root), Files=list(map(str, paths)),
                Arguments=arguments, Extension=extension, Backend="cpu", TimeoutSeconds=timeout,
                HostGuard=guard)


def png_input(image):
    require(image and image.is_file(), "Supply --image with a local PNG")
    image = image.resolve(strict=True)
    with image.open("rb") as stream:
        prefix = stream.read(24)
    require(len(prefix) == 24 and prefix[:16] == b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
            and all(0 < int.from_bytes(prefix[n:n+4], "big") <= 512 for n in (16, 20)),
            "Use a PNG no larger than 512 x 512")
    return image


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
# Catalog shape builds share projection shapes. The host guard covers the scanned releases
# below only (descriptor count, file bytes, ModelCatalog's config.yaml SHA-256).
SHAPE = {
    "hunyuan3d": (1645, 4928151562, "70bbfcdd18b9686ee56fe011c3a059b222eae1f5450f904577c50f0e107a8a53"),
    "hunyuan3d-fast": (1649, 4930777530, "705d55128ebced9fa35a310e6819a3c1de99483cccd5eda21a697e6b4e5dcce7"),
    "hunyuan3d-mini": (1325, 3819958234, "cabcba7f6115752c8fe5b370e12bf714936f70377a8a80f151872f76c2d64609"),
    "hunyuan3d-mv": (1645, 4928151562, "315fd5bf601d1d103130b9fda202f1bd28eda495e68ed1621bc823d5519c5e5b"),
    "hunyuan3d-turbo": (1649, 4930777530, "4712421fe32d57c678be3be2b608acdb8871985f0b81646a883d136abc63feb7"),
}
FLASH_VAE = (262, 407410402, "91355c5acc412149996d19dbe46040d10fab888efd8bb910c76bad3a550f6ceb")
SHAPE_PROJECTIONS = {"model.cond_in.weight": [1024, 1536], "model.latent_in.weight": [1024, 64],
                     "model.final_layer.linear.weight": [64, 1024]}
FASTFRAMES = {
    "FastFrames/fastframes-s/framewise-2step.pt": (825, 5676220819),
    "FastFrames/fastframes-s/kv_refiner.safetensors": (66, 692418448),
    "FastFrames/fastframes-s/pixel_decoder.safetensors": (31, 255494944),
    UMT5[0]: (412, 6735906897),
}
IDOL_DENOISERS = {
    "idol": ("idol_fp16.safetensors", 559, 741106994),
    "idol-turbo": ("idol_fp16.safetensors", 559, 741106994),
    "budget3d-idol": ("budget3d_idol.safetensors", 641, 1512422068),
    "budget3d-idol-turbo": ("budget3d_idol_turbo.safetensors", 1089, 1629908908),
}
IDOL_SHARED = {
    "clip_vision/dino_v3_vit_h_bf16.safetensors": (615, 1681247696),
    "vae/flux2-vae.safetensors": (251, 336211292),
    "vae/idol_decoder_fp16.safetensors": (388, 576148442),
}


def release_weight(scan, path, count, size):
    # Use the engine's restricted reader report even for PyTorch. Never deserialize a pickle here.
    row = scanned(scan, path, "header")
    require((row["Tensors"], row["Bytes"]) == (count, size), f"Unexpected catalog release for {path}")
    return path


# The engine checks the checkpoint digest under the worker guard. Only hash
# the small companions from HaruModel.Files() while building the manifest.
HARU_RELEASE = (1022, 10540113510)
HARU_SIDECARS = {
    "config.json": "ff29b2dab25780d33fe1ea8efc3d1364d31e7bef95b0b08514b935305ba2f427",
    "tokenizer.json": "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
}


def haru(scan, root, recording):
    require(recording and recording.suffix.lower() == ".wav", "Haru requires --recording with a WAV input")
    recording = recording.resolve(strict=True)
    size = recording.stat().st_size
    require(44 < size <= 44 + 24 * 3200 * 2 and size % 2 == 0, "Expected at most 24 Haru frames")
    data = recording.read_bytes()
    header = struct.pack("<4sI4s4sIHHIIHH4sI", b"RIFF", size - 8, b"WAVE", b"fmt ", 16, 1, 1, 24000,
                         48000, 2, 16, b"data", size - 44)
    require(data[:44] == header and data[44:] != data[44:46] * ((size - 44) // 2),
            "Expected nonconstant canonical mono PCM16 at 24 kHz")
    require(not (root / ".hartsy-standins.json").exists(), "Expected the original Haru cache without stand-ins")
    repo = root / "tts/higurashi-ai--Haru-4B"
    files = [recording, release_weight(scan, repo / "model.safetensors", *HARU_RELEASE)]
    for name, digest in HARU_SIDECARS.items():
        path = repo / name
        require(path.stat().st_size <= 32 << 20 and hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                f"Expected pinned Haru {name}")
        files.append(path)
    args = ["duplex", str(recording), "--speak-first", "--temperature", "0", "--max-frames", "24", "--seed", "42"]
    job = case("haru", root, "Speech", files, args, ".wav", 24576, 1800, 16384)
    job["HostGuard"].update(LaunchCommitMiB=30720, MinimumRamMiB=8192, MinimumCommitMiB=10240)
    return job


MAGENTA_FILES = {
    "checkpoints/mrt3_base.safetensors": (510, 9473004112),
    "resources/spectrostream/decoder.safetensors": (49, 209853216),
}


def magenta(scan, root):
    # The first 40 ms belong to SpectroStream lookahead. Request one more frame for the PCM check.
    files = [release_weight(scan, root / name, *stamp) for name, stamp in MAGENTA_FILES.items()]
    args = ["live-music", "--model-path", str(root), "--seconds", "0.08", "--temperature", "0", "--seed", "0"]
    return case("magenta-rt3", root, "LiveMusic", files, args, ".wav", 28672, 1200, 22528)


def shape_files(scan, folder, release):
    count, size, digest = release
    weights = release_weight(scan, folder / "model.fp16.safetensors", count, size)
    config = folder / "config.yaml"
    require(config.stat().st_size <= 1 << 20 and hashlib.sha256(config.read_bytes()).hexdigest() == digest,
            f"Expected catalog configuration in {config}")
    return [weights, config]


def idol_cutout(image):
    # Opaque images would invoke an additional matting model outside the manifest.
    try:
        from PIL import Image
    except ImportError as error:
        raise ValueError("Use a Python environment with Pillow to verify the Idol cutout") from error
    with Image.open(image, formats=["PNG"]) as source:
        require(source.mode == "RGBA" and source.n_frames == 1, "Expected a single RGBA PNG")
        low, high = source.getchannel("A").getextrema()
        require(low < 255 and high > 0, "Supply a visible object on a transparent background")


def idol_case(scan, family, root, image):
    idol_cutout(image)
    folder = root / "3D/idol"
    name, count, size = IDOL_DENOISERS[family]
    primary = release_weight(scan, folder / "diffusion_models" / name, count, size)
    files = [image, primary, *(release_weight(scan, folder / path, *release) for path, release in IDOL_SHARED.items())]
    # Only standalone Turbo needs external adapters. Budget3D Turbo embeds both experts.
    if family == "idol-turbo":
        for phase in ("slow", "fast"):
            files.append(release_weight(scan, folder / f"loras/idol_turbo_{phase}_comfy.safetensors", 224, 58744176))
    args = ["3d", str(image), "--model-path", str(primary), "--steps", "1"]
    if not family.endswith("-turbo"):
        args.extend(["--guidance", "0"])
    if family.startswith("budget3d-"):
        args.extend(["--budget", "0.0625"])
    args.extend(["--splats", "32768", "--seed", "42"])
    return case(family, root, "Mesh", files, args, ".ply", 15360, 2700, process_limit=8192)


def catalog_case(scan, family, root, image=None):
    if family == "fastframes-s":
        require(image is None, "FastFrames-S is text-only")
        files = [release_weight(scan, root / path, *release) for path, release in FASTFRAMES.items()]
        tensors(scan, root / UMT5[0], UMT5[1])
        # The first two latent frames exercise the initial pass and the causal frame cache.
        args = ["video", "A blue ball on a white table.", "--model-path", str(files[0]), "--width", "832", "--height", "480",
                "--frames", "5", "--steps", "4", "--cfg", "1", "--seed", "42"]
        return case(family, root, "Video", files, args, ".png", 30720, 3600, process_limit=22528)

    image = png_input(image)
    if family in IDOL_DENOISERS:
        return idol_case(scan, family, root, image)
    files = shape_files(scan, root / "3D" / family, SHAPE[family])
    tensors(scan, files[0], SHAPE_PROJECTIONS)
    if family == "hunyuan3d-turbo":
        files.extend(shape_files(scan, root / "3D/hunyuan3d-vae-turbo", FLASH_VAE))
    # Pin the file in case a same-named directory shadows the selector in the worker's cwd.
    # CaseRunner still supplies the catalog ID for FlashVDM. MV can use the front view alone.
    args = ["3d", str(image), "--model-path", str(files[0]), "--steps", "1", "--grid", "16", "--seed", "42"]
    launch = 20480 if family == "hunyuan3d-mini" else 24576
    return case(family, root, "Mesh", [image, *files], args, ".glb", launch, 1200, process_limit=launch - 8192)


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
        image = png_input(image)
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
    parser.add_argument("family", choices=["pockettts", "kokoro", "haru", "magenta-rt3", *PROFILES, *SHAPE, *IDOL_DENOISERS, "fastframes-s"])
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--voice")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--recording", type=Path)
    args = parser.parse_args()
    try:
        scan = observations(args.headers)
        root = args.root.resolve(strict=True)
        require(root.is_dir(), "Expected a model root")
        require(args.family == "haru" or args.recording is None, "--recording applies only to Haru")
        if args.family == "haru":
            require(args.voice is None and args.weights is None and args.image is None,
                    "Haru accepts only --recording and the installed native cache")
            jobs = [haru(scan, root, args.recording)]
        elif args.family == "magenta-rt3":
            require(args.voice is None and args.weights is None and args.image is None,
                    "Magenta RT3 requires only its installed release directory")
            jobs = [magenta(scan, root)]
        elif args.family in SHAPE or args.family in IDOL_DENOISERS or args.family == "fastframes-s":
            require(args.weights is None and args.voice is None, "Catalog-only profile: omit --weights and --voice")
            jobs = [catalog_case(scan, args.family, root, args.image)]
        elif args.family in PROFILES:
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
