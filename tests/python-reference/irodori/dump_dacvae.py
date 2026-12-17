"""Reference dump for the Semantic-DACVAE codec: runs facebookresearch/dacvae (code pinned at 414c20785fc3a28373073ea8ef7a1316eeeaca6e,
Apache-2.0) with the Aratako/Semantic-DACVAE-Japanese-32dim weights (pinned at 2ad9673b0a5e8c81a387e50fe5a83b5d9af97444, MIT) and saves
what the engine's parity test reads: the 48 kHz input, the posterior mean the Irodori-TTS code encodes with, and the decode.

The upstream package imports `audiotools` (Descript) for its BaseModel and a few helpers; none of that is needed to run the model, so this
script stands a minimal stub in for it. The upstream files are read from --dacvae-src, a folder holding (copied from the pinned commit):
    model/base.py  model/dacvae.py  nn/bottleneck.py  nn/layers.py  nn/quantize.py
Read them before running; this script executes them.

The decode follows the Irodori-TTS loader (irodori_tts/codec.py @ 7b511d3b3dda66a0e66b50e7c20a8e6b4229c8a1): decoder.alpha = 0 and the
watermark branch replaced by `wm_model.encoder_block.forward_no_conv`, which is the model's decode path without the watermark.

    python -I -X utf8 dump_dacvae.py --dacvae-src DIR --weights weights.pth --wav clip.wav --out dump.safetensors [--seconds 4]
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch
from safetensors.numpy import save_file


def install_stub_and_package(src: Path) -> types.ModuleType:
    audiotools = types.ModuleType("audiotools")
    ml = types.ModuleType("audiotools.ml")

    class BaseModel(torch.nn.Module):
        pass

    ml.BaseModel = BaseModel
    audiotools.ml = ml
    audiotools.AudioSignal = type("AudioSignal", (), {})
    sys.modules["audiotools"] = audiotools
    sys.modules["audiotools.ml"] = ml

    def package(name: str, path: Path | None) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = [str(path)] if path else []
        sys.modules[name] = mod
        return mod

    package("dacvae", src)
    package("dacvae.nn", src / "nn")
    package("dacvae.model", src / "model")
    for name, rel in [("dacvae.nn.layers", "nn/layers.py"), ("dacvae.nn.quantize", "nn/quantize.py"),
                      ("dacvae.nn.bottleneck", "nn/bottleneck.py"), ("dacvae.model.base", "model/base.py"),
                      ("dacvae.model.dacvae", "model/dacvae.py")]:
        spec = importlib.util.spec_from_file_location(name, src / rel)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules["dacvae.model.dacvae"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dacvae-src", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=4.0)
    a = ap.parse_args()

    import soundfile as sf
    from scipy.signal import resample_poly

    mod = install_stub_and_package(Path(a.dacvae_src))
    blob = torch.load(a.weights, map_location="cpu", weights_only=True)
    model = mod.DACVAE(**blob["metadata"]["kwargs"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    decoder = model.decoder
    decoder.alpha = 0.0
    decoder.watermark = lambda x, message=None: decoder.wm_model.encoder_block.forward_no_conv(x)

    wav, sr = sf.read(a.wav, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    sr_model = int(model.sample_rate)
    if sr != sr_model:
        g = np.gcd(sr, sr_model)
        wav = resample_poly(wav, sr_model // g, sr // g).astype(np.float32)
    wav = wav[: int(a.seconds * sr_model)] if a.seconds > 0 else wav
    wav = np.ascontiguousarray(wav, dtype=np.float32)

    with torch.inference_mode():
        x = torch.from_numpy(wav).reshape(1, 1, -1)
        z = model.encoder(model._pad(x))
        mean, _ = model.quantizer.in_proj(z).chunk(2, dim=1)
        audio = model.decode(mean)

    out = {
        "input": wav,
        "encoder_out": np.ascontiguousarray(z[0].numpy()),
        "latent_mean": np.ascontiguousarray(mean[0].numpy()),
        "decoded": np.ascontiguousarray(audio[0, 0].numpy()),
        "sample_rate": np.array([sr_model], dtype=np.int32),
    }
    for k, v in out.items():
        print(k, v.shape, v.dtype, float(np.abs(v).max()))
    save_file(out, a.out)
    # Read back: safetensors.numpy writes a non-contiguous view in the wrong order, so check the file against the arrays.
    from safetensors.numpy import load_file
    back = load_file(a.out)
    for k, v in out.items():
        assert np.array_equal(back[k], v), k
    print("saved and read back", a.out)


if __name__ == "__main__":
    main()
