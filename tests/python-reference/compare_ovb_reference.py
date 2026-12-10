"""Scores the engine's Open Vision Banana stages against the diffusers reference (the second half of the real-weight comparison).

Inputs are what dump_ovb_reference.py and OvbRealWeightParityTests wrote: <ref>/<task>/reference.safetensors beside
<ref>/<task>/engine.safetensors; optionally a floor dump (<floor>, the same tasks with `--inputs-from <ref> --dtype fp32`, plus
`--text-floor` output in the same folder) that measures what bf16 itself costs; and the release checkout for its own decode
functions. Prints markdown tables and writes <ref>/comparison.json.

    python compare_ovb_reference.py --ref ovb_ref_4b --floor ovb_ref_4b_fp32 --legend prompts/segment_legend.json \\
        --vae E:/Models/hf/FLUX.2-klein-base-4B/vae/diffusion_pytorch_model.safetensors --release E:/Models/hf/OpenVisionBanana-src

Every relative RMS is ||a - b|| / ||b|| with b the reference named second. Latents are compared in the space the DiT reads
(packed, BatchNorm-normalized [1, N, 128]); the engine's per-step latents arrive un-normalized and unpacked and are mapped back
with the engine VAE's own BatchNorm stats. Velocities: diffusers' are the transformer outputs it saved (guided here in f32); the
engine's are derived from its consecutive F32 latents, v_i = (x_i - x_(i-1)) / (sigma_(i+1) - sigma_i), using diffusers' saved
sigmas. That assumes the engine steps the same schedule: Flux2EditParityTests checks the engine's schedule against diffusers', and
a least-squares fit of the engine's step-0 update to the fp32 velocity gives a scale of 1.002. Step 0 of the dit lane has
identical inputs on both sides, so it is a single real-weight forward comparison; later steps also carry each side's trajectory.
The decode lane is diffusers' final latent through the engine's un-normalize (F32 BatchNorm stats; diffusers' are bf16, up to
0.36% apart) and VAE decoder.

Gate: --max-final-relrms / --min-decode-psnr with --gate-lanes make the exit status non-zero when a task's token ids differ, a
gated lane's final latent is further from diffusers' than the bound, or the decode lane is below the PSNR floor.

The release decoders are imported from its checkout (common/semseg/diversify.py and common/surface_normal_encoding.py, which
define functions and constants only) and the depth read is the evaluator's decode_depth_signal, taken from its source with ast
and executed alone, so the evaluator's own imports never run.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from safetensors.numpy import load_file

BN_EPS = 1e-4
# The first three template rows (the chat template's user header) carry Qwen3's massive activations; "content" rows leave them out.
SINK_ROWS = 3
# engine: all its own stages; pad: engine with diffusers' padding rows of the prompt features; dit: diffusers' embeddings and
# reference tokens.
LANES = ("engine", "pad", "dit")


def rel_rms(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)) / max(np.sqrt(np.mean(b ** 2)), 1e-30))


def to_packed(unpacked: np.ndarray, mean: np.ndarray, var: np.ndarray) -> np.ndarray:
    """[1, 32, 2h, 2w] un-normalized VAE latent -> the packed, normalized [1, h*w, 128] tokens (diffusers' patchify/normalize/pack)."""
    b, c, h2, w2 = unpacked.shape
    x = unpacked.reshape(b, c, h2 // 2, 2, w2 // 2, 2).transpose(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h2 // 2, w2 // 2)
    x = (x - mean.reshape(1, -1, 1, 1)) / np.sqrt(var.reshape(1, -1, 1, 1) + BN_EPS)
    return x.reshape(b, c * 4, -1).transpose(0, 2, 1)


def pack_noise(noise: np.ndarray) -> np.ndarray:
    b, c, h, w = noise.shape
    return noise.astype(np.float64).reshape(b, c, h * w).transpose(0, 2, 1)


def guided(ref: dict, i: int, g: float) -> np.ndarray:
    c, u = ref[f"velocity_cond_{i:02d}"].astype(np.float64), ref[f"velocity_uncond_{i:02d}"].astype(np.float64)
    return u + g * (c - u)


def image_stats(a: np.ndarray, b: np.ndarray) -> dict:
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    rms = float(np.sqrt(np.mean(d ** 2)))
    return {"relRms": rel_rms(a, b), "rms255": rms, "psnr": float(20 * np.log10(255.0 / max(rms, 1e-9))),
            "maxAbs": float(d.max()), "fracOver8": float(np.mean(d.max(axis=-1) > 8))}


def release_decoders(root: Path):
    sys.dont_write_bytecode = True  # no __pycache__ inside the release checkout
    sys.path.insert(0, str(root))
    from common.semseg.diversify import rgb_to_trainids_via_legend  # noqa: E402
    from common.surface_normal_encoding import decode_surface_normals_rgb  # noqa: E402

    source = (root / "evaluation/depth/inference_partial_flux2_klein_img2img.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "decode_depth_signal")
    scope = {"np": np, "Image": Image}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "decode_depth_signal", "exec"), scope)
    return rgb_to_trainids_via_legend, decode_surface_normals_rgb, scope["decode_depth_signal"]


def seg_iou(a: np.ndarray, b: np.ndarray, classes: int) -> dict:
    per = {}
    for c in range(classes):
        inter, union = np.sum((a == c) & (b == c)), np.sum((a == c) | (b == c))
        per[c] = None if union == 0 else float(inter / union)
    present = [v for v in per.values() if v is not None]
    return {"perClass": per, "mIoU": float(np.mean(present)) if present else None, "pixelAgreement": float(np.mean(a == b))}


def angle(na: np.ndarray, nb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.sum(na * nb, axis=-1), -1, 1)))[mask]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ref", required=True)
    p.add_argument("--floor", default=None, help="the fp32 floor dump (--inputs-from <ref> --dtype fp32, and --text-floor)")
    p.add_argument("--vae", required=True, help="the ENGINE's FLUX.2 VAE file: its BatchNorm stats (F32) undo its own per-step un-normalize "
                   "exactly; the diffusers repo stores them in bf16, 0.36%% apart")
    p.add_argument("--release", required=True, help="OpenVisionBanana checkout @ d457d3f")
    p.add_argument("--legend", required=True, help="segment_legend.json the engine wrote with the prompts")
    p.add_argument("--gate-lanes", default="", help="comma-separated lanes to gate, e.g. dit,pad (engine once the padding fix lands)")
    p.add_argument("--max-final-relrms", type=float, default=None, help="bound on a gated lane's final latent relRMS vs diffusers bf16")
    p.add_argument("--min-decode-psnr", type=float, default=None, help="floor on the decode lane's PSNR in dB")
    args = p.parse_args()

    ref_root = Path(args.ref)
    from safetensors import safe_open  # the VAE file is bf16, which numpy cannot read

    with safe_open(args.vae, framework="pt") as vae:
        mean = vae.get_tensor("bn.running_mean").double().numpy()
        var = vae.get_tensor("bn.running_var").double().numpy()
    trainids, normals_rgb, depth_signal = release_decoders(Path(args.release))
    legend = json.loads(Path(args.legend).read_text())
    tasks = json.loads((ref_root / "index.json").read_text())["tasks"]
    report: dict = {}
    for task in tasks:
        meta = json.loads((ref_root / task / "meta.json").read_text())
        g = float(meta["guidance"])
        py = load_file(str(ref_root / task / "reference.safetensors"))
        en = load_file(str(ref_root / task / "engine.safetensors"))
        floor_dir = Path(args.floor) / task if args.floor else None
        fl = load_file(str(floor_dir / "reference.safetensors")) if floor_dir and (floor_dir / "reference.safetensors").exists() else None
        tf = load_file(str(floor_dir / "text_fp32.safetensors")) if floor_dir and (floor_dir / "text_fp32.safetensors").exists() else None
        r: dict = {}

        # Text: ids first (a different tokenization makes every later number meaningless), then the features.
        pad = py["uncond_ids"][-1]
        r["ids"] = {k: int(np.sum(py[k] != en[k])) for k in ("cond_ids", "uncond_ids")}
        r["validTokens"] = {"cond": int(np.sum(py["cond_ids"] != pad)), "uncond": int(np.sum(py["uncond_ids"] != pad))}
        for k in ("cond", "uncond"):
            v = r["validTokens"][k]
            # "content" leaves out the first three template rows: Qwen3's massive activations sit there and dominate "valid".
            c = slice(SINK_ROWS, v)
            row = {"engine_vs_bf16_all": rel_rms(en[k], py[k]), "engine_vs_bf16_valid": rel_rms(en[k][:, :v], py[k][:, :v]),
                   "engine_vs_bf16_content": rel_rms(en[k][:, c], py[k][:, c])}
            if tf is not None:
                row.update({"bf16_vs_fp32_all": rel_rms(py[k], tf[k]), "engine_vs_fp32_all": rel_rms(en[k], tf[k]),
                            "bf16_vs_fp32_valid": rel_rms(py[k][:, :v], tf[k][:, :v]),
                            "engine_vs_fp32_valid": rel_rms(en[k][:, :v], tf[k][:, :v]),
                            "bf16_vs_fp32_content": rel_rms(py[k][:, c], tf[k][:, c]),
                            "engine_vs_fp32_content": rel_rms(en[k][:, c], tf[k][:, c])})
            r[k] = row

        # Reference: the photo as fed, then the VAE encode (mode vs sample is the posterior check).
        r["ref_image"] = {"relRms": rel_rms(en["ref_image"], py["ref_image"]),
                          "maxAbs": float(np.abs(en["ref_image"] - py["ref_image"]).max())}
        r["ref_tokens"] = {"engine_vs_mode": rel_rms(en["ref_tokens"], py["ref_tokens"]),
                           "engine_vs_sample": rel_rms(en["ref_tokens"], py["ref_tokens_sample"]),
                           "sample_vs_mode": rel_rms(py["ref_tokens_sample"], py["ref_tokens"])}
        if fl is not None and "ref_tokens_computed" in fl:
            r["ref_tokens"].update({"bf16_vs_fp32": rel_rms(py["ref_tokens"], fl["ref_tokens_computed"]),
                                    "engine_vs_fp32": rel_rms(en["ref_tokens"], fl["ref_tokens_computed"])})

        # Steps: latents after each step, and each step's guided velocity.
        sigmas = py["sigmas"].astype(np.float64)
        steps = len([k for k in py if k.startswith("latents_step_")])
        prev = {lane: pack_noise(py["noise"]) for lane in LANES}
        rows = []
        for i in range(steps):
            row = {"step": i, "sigma": float(sigmas[i])}
            v_py = guided(py, i, g)
            v_fl = guided(fl, i, g) if fl is not None else None
            for lane in LANES:
                x = to_packed(en[f"{lane}_latents_step_{i:02d}"].astype(np.float64), mean, var)
                v = (x - prev[lane]) / (sigmas[i + 1] - sigmas[i])
                prev[lane] = x
                row[f"x_{lane}_vs_bf16"] = rel_rms(x, py[f"latents_step_{i:02d}"])
                row[f"v_{lane}_vs_bf16"] = rel_rms(v, v_py)
                if fl is not None:
                    row[f"x_{lane}_vs_fp32"] = rel_rms(x, fl[f"latents_step_{i:02d}"])
                    row[f"v_{lane}_vs_fp32"] = rel_rms(v, v_fl)
            if fl is not None:
                row["x_bf16_vs_fp32"] = rel_rms(py[f"latents_step_{i:02d}"], fl[f"latents_step_{i:02d}"])
                row["v_bf16_vs_fp32"] = rel_rms(v_py, v_fl)
            rows.append(row)
        r["steps"] = rows

        # Pictures.
        r["image"] = {lane: image_stats(en[f"{lane}_image"], py["image"]) for lane in LANES}
        r["image"]["decode"] = image_stats(en["decode_image"], py["image"])
        if fl is not None:
            r["image"]["bf16_vs_fp32"] = image_stats(py["image"], fl["image"])
            r["image"]["dit_vs_fp32"] = image_stats(en["dit_image"], fl["image"])
            r["image"]["engine_vs_fp32"] = image_stats(en["engine_image"], fl["image"])

        # Decoders: the release's on both pictures, and OvbDecoder against the release on each.
        py_img, en_img = py["image"].astype(np.uint8), en["engine_image"].astype(np.uint8)
        fl_img = fl["image"].astype(np.uint8) if fl is not None else None
        if task == "segment":
            colors = [e["rgb"] for e in legend]
            a, b = trainids(py_img, colors), trainids(en_img, colors)
            person = np.asarray(colors[0], np.int64)
            flat = py_img.reshape(-1, 3).astype(np.int64)
            d_person, d_black = np.sum((flat - person) ** 2, 1), np.sum(flat ** 2, 1)
            r["decode"] = {"iou_engine_vs_py": seg_iou(b, a, len(colors)),
                           "ovbdec_vs_release_py_mismatch": int(np.sum(en["ovbdec_py_labels"].astype(np.uint8) != a)),
                           "ovbdec_vs_release_engine_mismatch": int(np.sum(en["ovbdec_engine_labels"].astype(np.uint8) != b)),
                           "classPixels_py": {c["name"]: int(np.sum(a == i)) for i, c in enumerate(legend)},
                           "classPixels_engine": {c["name"]: int(np.sum(b == i)) for i, c in enumerate(legend)},
                           # Person is [65,2,0] under this legend: pixels almost as near black as person are where a small
                           # colour shift flips the label.
                           "py_pixels_person_black_margin_lt_20pct": int(np.sum(np.abs(d_person - d_black) < 0.2 * np.maximum(d_person, d_black)))}
            for lane in ("pad", "dit"):
                r["decode"][f"iou_{lane}_vs_py"] = seg_iou(trainids(en[f"{lane}_image"].astype(np.uint8), colors), a, len(colors))
            # Per-class pixel counts per picture, at the generated size and after the README's NEAREST resize back to the photo.
            photo_h, photo_w = py["image_in"].shape[:2]
            pictures = {"python": py_img, **{lane: en[f"{lane}_image"].astype(np.uint8) for lane in LANES}}
            r["decode"]["classPixels"] = {}
            for name, img in pictures.items():
                back = np.asarray(Image.fromarray(img).resize((photo_w, photo_h), Image.NEAREST))
                ids, ids_back = trainids(img, colors), trainids(back, colors)
                r["decode"]["classPixels"][name] = {
                    "generated": {c["name"]: int(np.sum(ids == i)) for i, c in enumerate(legend)},
                    "photoSize": {c["name"]: int(np.sum(ids_back == i)) for i, c in enumerate(legend)}}
            if fl_img is not None:
                # The floor runs on diffusers' features, so the engine and pad lanes' fp32 numbers include their own text features.
                c = trainids(fl_img, colors)
                r["decode"]["iou_bf16_vs_fp32"] = seg_iou(a, c, len(colors))
                for lane in LANES:
                    r["decode"][f"iou_{lane}_vs_fp32"] = seg_iou(trainids(en[f"{lane}_image"].astype(np.uint8), colors), c, len(colors))
        elif task == "depth":
            a, b = depth_signal(Image.fromarray(py_img)), depth_signal(Image.fromarray(en_img))
            r["decode"] = {"mae": float(np.mean(np.abs(a - b))), "rmse": float(np.sqrt(np.mean((a - b) ** 2))),
                           "pearson": float(np.corrcoef(a.ravel(), b.ravel())[0, 1]),
                           "ovbdec_vs_release_py_maxAbs": float(np.abs(en["ovbdec_py_depth"] - a).max()),
                           "ovbdec_vs_release_engine_maxAbs": float(np.abs(en["ovbdec_engine_depth"] - b).max())}
            for lane in ("pad", "dit"):
                r["decode"][f"{lane}_vs_py_mae"] = float(np.mean(np.abs(depth_signal(Image.fromarray(en[f"{lane}_image"].astype(np.uint8))) - a)))
            if fl_img is not None:
                c = depth_signal(Image.fromarray(fl_img))
                r["decode"]["bf16_vs_fp32_mae"] = float(np.mean(np.abs(a - c)))
                for lane in LANES:
                    lane_depth = depth_signal(Image.fromarray(en[f"{lane}_image"].astype(np.uint8)))
                    r["decode"][f"{lane}_vs_fp32_mae"] = float(np.mean(np.abs(lane_depth - c)))
        elif task == "normal":
            (na, va), (nb, vb) = normals_rgb(py_img), normals_rgb(en_img)
            ang = angle(na, nb, va & vb)
            r["decode"] = {"meanAngleDeg": float(ang.mean()), "medianAngleDeg": float(np.median(ang)),
                           "within11_25": float(np.mean(ang < 11.25)), "validAgreement": float(np.mean(va == vb)),
                           "ovbdec_vs_release_py_maxAbs": float(np.abs(en["ovbdec_py_normals"] - na).max()),
                           "ovbdec_vs_release_py_validMismatch": int(np.sum((en["ovbdec_py_valid"] > 0.5) != va)),
                           "ovbdec_vs_release_engine_maxAbs": float(np.abs(en["ovbdec_engine_normals"] - nb).max())}
            for lane in ("pad", "dit"):
                nl, vl = normals_rgb(en[f"{lane}_image"].astype(np.uint8))
                r["decode"][f"{lane}_vs_py_meanAngleDeg"] = float(angle(nl, na, vl & va).mean())
            if fl_img is not None:
                nc, vc = normals_rgb(fl_img)
                r["decode"]["bf16_vs_fp32_meanAngleDeg"] = float(angle(na, nc, va & vc).mean())
                for lane in LANES:
                    nd, vd = normals_rgb(en[f"{lane}_image"].astype(np.uint8))
                    r["decode"][f"{lane}_vs_fp32_meanAngleDeg"] = float(angle(nd, nc, vd & vc).mean())
        report[task] = r

    failures = []
    for task, r in report.items():
        for k, n in r["ids"].items():
            if n:
                failures.append(f"{task}: {n} {k} differ")
        last = r["steps"][-1]
        for lane in [x for x in args.gate_lanes.split(",") if x]:
            value = last[f"x_{lane}_vs_bf16"]
            if args.max_final_relrms is not None and value > args.max_final_relrms:
                failures.append(f"{task}: {lane} lane final latent relRMS {value:.3e} > {args.max_final_relrms}")
        psnr = r["image"]["decode"]["psnr"]
        if args.min_decode_psnr is not None and psnr < args.min_decode_psnr:
            failures.append(f"{task}: decode lane PSNR {psnr:.1f} dB < {args.min_decode_psnr}")
    report["gate"] = {"lanes": args.gate_lanes, "maxFinalRelRms": args.max_final_relrms, "minDecodePsnr": args.min_decode_psnr,
                      "failures": failures}
    (ref_root / "comparison.json").write_text(json.dumps(report, indent=2))
    for task, r in report.items():
        if task == "gate":
            continue
        print(f"\n## {task}\n")
        print(f"ids mismatches {r['ids']}, valid tokens {r['validTokens']}")
        for k in ("cond", "uncond", "ref_image", "ref_tokens"):
            print(f"- {k}: " + ", ".join(f"{n} {v:.3e}" for n, v in r[k].items()))
        cols = [c for c in r["steps"][0] if c != "step"]
        print("\n| step | " + " | ".join(cols) + " |")
        print("|---" * (len(cols) + 1) + "|")
        for row in r["steps"]:
            print(f"| {row['step']} | " + " | ".join(f"{row[c]:.3e}" for c in cols) + " |")
        for lane, s in r["image"].items():
            print(f"- image {lane}: " + ", ".join(f"{n} {v:.4g}" for n, v in s.items()))
        print(f"- decode: {json.dumps(r['decode'])}")
    print("\nGATE " + ("FAILED:\n  " + "\n  ".join(failures) if failures else "passed"))
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
