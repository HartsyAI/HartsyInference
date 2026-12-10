"""Compare the engine's stage dump with the diffusers reference's, stage by stage, for one image.

    python -I compare_stages.py --reference <ref>/<stem>.reference.safetensors --engine <engine dump dir> [--json]

The engine dump is the directory of `diagnostics.fibo2StageDump` (text_bundles, reference_latent_0, sigmas, stepN_velocity, stepN_latent, decoded as .npy); the
reference is `dump_reference.py`'s safetensors. Every tensor is float32 on both sides. For each stage it prints the relative RMS error (rms(a-b) / rms(b)),
the largest absolute difference, and the cosine similarity. The stages come in pipeline order: stop at the first one that disagrees and bisect it before
reading the later ones, which inherit its error.

Layouts: the engine's text bundles are [1, tokens, 6 * 7680] (bundle-major); the reference's prompt_embeds are [1, 6, tokens, 7680]. The reference's
velocity is the transformer output (float32), the engine's the same tensor; decoded is the VAE output before post-processing, [1, 3, H, W], on both sides.
No pass line is built in: set them from a bf16-vs-bf16 run (see docs/Research/RMBG3_EVALUATION.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def stats(engine: np.ndarray, reference: np.ndarray) -> dict:
    if engine.shape != reference.shape:
        return {"error": f"shape engine {engine.shape} vs reference {reference.shape}"}
    a, b = engine.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    diff = a - b
    rms_ref = float(np.sqrt((b ** 2).mean()))
    cosine = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) if np.linalg.norm(a) and np.linalg.norm(b) else None
    return {"rel_rms": float(np.sqrt((diff ** 2).mean()) / rms_ref) if rms_ref else None, "max_abs": float(np.abs(diff).max()), "cosine": cosine,
            "shape": list(reference.shape)}


def load_reference(path: Path) -> dict[str, np.ndarray]:
    from safetensors.numpy import load_file
    return load_file(str(path))


def compare(reference: dict[str, np.ndarray], engine_dir: Path) -> list[tuple[str, dict]]:
    def eng(name: str) -> np.ndarray:
        return np.load(engine_dir / f"{name}.npy")

    results: list[tuple[str, dict]] = []
    bundles = eng("text_bundles")  # [1, tokens, 6 * 7680]
    tokens = bundles.shape[1]
    results.append(("text_bundles", stats(bundles.reshape(1, tokens, 6, -1).transpose(0, 2, 1, 3), reference["prompt_embeds"])))
    results.append(("reference_latent", stats(eng("reference_latent_0"), reference["image_latents"])))
    results.append(("sigmas", stats(eng("sigmas"), reference["sigmas"][: len(eng("sigmas"))])))
    step = 0
    # A reference dumped before 2026-12-03 numbered its velocities from 1 (an indexing slip in dump_reference.py, fixed): read it with that offset.
    offset = 0 if "velocity_0" in reference else 1
    while (engine_dir / f"step{step}_velocity.npy").exists() and f"velocity_{step + offset}" in reference:
        results.append((f"velocity_{step}", stats(eng(f"step{step}_velocity"), reference[f"velocity_{step + offset}"])))
        results.append((f"latent_{step}", stats(eng(f"step{step}_latent"), reference[f"latents_{step}"])))
        step += 1
    results.append(("decoded", stats(eng("decoded"), reference["decoded"])))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--engine", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = compare(load_reference(args.reference), args.engine)
    if args.json:
        print(json.dumps(dict(results)))
        return
    for name, s in results:
        if "error" in s:
            print(f"{name:18s} {s['error']}")
        else:
            print(f"{name:18s} rel_rms={s['rel_rms']:.3e} max_abs={s['max_abs']:.3e} cosine={s['cosine']:.8f} shape={s['shape']}")


if __name__ == "__main__":
    sys.exit(main())
