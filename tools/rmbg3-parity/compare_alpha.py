"""Compare two 8-bit mattes of the same size and print the matte metrics.

    python -I compare_alpha.py REF.png TEST.png [--json]

REF is the reference (diffusers' matte, or the engine's bf16 matte when judging int8); TEST is the engine's.

  mae, rmse, max     mean / root-mean-square / largest absolute difference, in 8-bit levels
  pearson            correlation of the two mattes
  frac_gt_{2,8,32}   fraction of pixels that differ by more than that many levels
  sad_ratio          sum(TEST) / sum(REF): foreground area, 1.0 = same; above 1 means the test matte is more inclusive
  edge_mae           mean absolute difference over the soft band (REF between 8 and 247), the part a matte metric cares about;
                     edge_fraction is how much of the image that band is
  iou_128            intersection over union of the two mattes thresholded at 128

Pass lines are a proposal that is not validated: set them from a bf16-vs-bf16 run on the same noise (the engine's float noise floor),
never from a coherent-looking matte. No line is built into this script.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
from PIL import Image


def load(path: str) -> np.ndarray:
    image = Image.open(path)
    if image.mode in ("RGB", "RGBA"):
        # The CLI writes the matte as a grey RGB PNG: accept it when the three channels are identical, otherwise it is not a matte.
        rgb = np.asarray(image.convert("RGB"))
        if not (np.array_equal(rgb[..., 0], rgb[..., 1]) and np.array_equal(rgb[..., 0], rgb[..., 2])):
            sys.exit(f"{path}: an RGB picture whose channels differ, not a grey matte")
        return rgb[..., 0].astype(np.float64)
    if image.mode != "L":
        sys.exit(f"{path}: mode {image.mode}, need an 8-bit grey (L) matte")
    return np.asarray(image, dtype=np.float64)


def metrics(ref: np.ndarray, test: np.ndarray) -> dict:
    if ref.shape != test.shape:
        sys.exit(f"size mismatch: {ref.shape[::-1]} vs {test.shape[::-1]}")
    diff = np.abs(ref - test)
    edge = (ref > 8) & (ref < 247)
    both_flat = ref.std() == 0 or test.std() == 0
    inter = ((ref >= 128) & (test >= 128)).sum()
    union = ((ref >= 128) | (test >= 128)).sum()
    return {
        "size": [int(ref.shape[1]), int(ref.shape[0])],
        "mae": float(diff.mean()),
        "rmse": float(np.sqrt((diff ** 2).mean())),
        "max": float(diff.max()),
        "pearson": None if both_flat else float(np.corrcoef(ref.ravel(), test.ravel())[0, 1]),
        "frac_gt_2": float((diff > 2).mean()),
        "frac_gt_8": float((diff > 8).mean()),
        "frac_gt_32": float((diff > 32).mean()),
        "sad_ratio": float(test.sum() / ref.sum()) if ref.sum() > 0 else None,
        "edge_fraction": float(edge.mean()),
        "edge_mae": float(diff[edge].mean()) if edge.any() else None,
        "iou_128": float(inter / union) if union else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ref")
    parser.add_argument("test")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = metrics(load(args.ref), load(args.test))
    if args.json:
        print(json.dumps(result))
        return
    pearson = "n/a" if result["pearson"] is None else f"{result['pearson']:.6f}"
    print(f"mae={result['mae']:.3f} rmse={result['rmse']:.3f} max={result['max']:.0f} pearson={pearson} "
          f"gt2={result['frac_gt_2']:.4f} gt8={result['frac_gt_8']:.4f} gt32={result['frac_gt_32']:.4f} "
          f"sad_ratio={result['sad_ratio']} edge_mae={result['edge_mae']} iou128={result['iou_128']} size={result['size'][0]}x{result['size'][1]}")


if __name__ == "__main__":
    main()
