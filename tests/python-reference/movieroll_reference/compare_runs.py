"""Compare two MovieRoll runs' frames. Usage: python compare_runs.py <dirA> <dirB> <outdir> [labelA labelB]
Needs numpy and Pillow (both come with diffusers, so the existing venv has them). Frames are the *.png under each folder (the CLI puts them in a *-frames-NNN subfolder), sorted by name."""
import csv, glob, os, sys
import numpy as np
from PIL import Image

def frames(folder):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True))
    if not files:
        sys.exit(f"no PNG frames in {folder}")
    return files

def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)

def sheet(images, width=320):
    """The images in a row, each scaled to `width` pixels wide."""
    tiles = []
    for im in images:
        pil = Image.fromarray(np.clip(im, 0, 255).astype(np.uint8))
        tiles.append(np.asarray(pil.resize((width, round(pil.height * width / pil.width)))))
    return np.concatenate(tiles, axis=1)

def main():
    a_dir, b_dir, out = sys.argv[1:4]
    label_a = sys.argv[4] if len(sys.argv) > 4 else "A"
    label_b = sys.argv[5] if len(sys.argv) > 5 else "B"
    os.makedirs(out, exist_ok=True)
    fa, fb = frames(a_dir), frames(b_dir)
    n = min(len(fa), len(fb))
    print(f"{label_a}: {len(fa)} frames, {label_b}: {len(fb)} frames; comparing {n}")
    picks = sorted({0, n // 4, n // 2, (3 * n) // 4, n - 1})          # frames 1, 21, 41, 61, 81 of an 81-frame clip
    rows = []
    for i in range(n):
        a, b = load(fa[i]), load(fb[i])
        rows.append((i + 1, float(np.abs(a - b).mean()), float(np.abs(a - b).max())))
    with open(os.path.join(out, "frame_diffs.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["frame", "mean_abs_diff", "max_abs_diff"])
        writer.writerows(rows)
    print("frame  mean|A-B|  max|A-B|   (pixel values 0..255)")
    for number, mean, peak in rows:
        if (number - 1) in picks or number % 10 == 1:
            print(f"{number:5d}  {mean:9.3f}  {peak:8.1f}")
    print(f"overall mean {np.mean([r[1] for r in rows]):.3f}; first frame {rows[0][1]:.3f}, last frame {rows[-1][1]:.3f}")
    Image.fromarray(sheet([load(fa[i]) for i in picks])).save(os.path.join(out, f"sheet_{label_a}.png"))
    Image.fromarray(sheet([load(fb[i]) for i in picks])).save(os.path.join(out, f"sheet_{label_b}.png"))
    diffs = [np.abs(load(fa[i]) - load(fb[i])) * 4 for i in picks]    # amplified four times
    Image.fromarray(sheet(diffs)).save(os.path.join(out, f"diff_{label_a}_{label_b}_x4.png"))
    both = np.concatenate([sheet([load(fa[i]) for i in picks]), sheet([load(fb[i]) for i in picks]), sheet(diffs)], axis=0)
    Image.fromarray(both.astype(np.uint8)).save(os.path.join(out, f"contact_{label_a}_over_{label_b}_over_diff.png"))
    print("frames in the sheets:", [i + 1 for i in picks], "written to", out)

if __name__ == "__main__":
    main()
