"""Per-frame scan for the dark, cracked-looking patch on the red ball of the MovieRoll red-ball clips. Usage: python dark_scan.py <frames folder> [more folders...]
Needs numpy and Pillow (both come with diffusers). Frames are the *.png under each folder, sorted by name. For each frame it finds the red ball (R > 140, G < 100,
B < 100), grows its bounding box by 12 px, and counts the dark (luma < 70), not-reddish pixels inside: the box also holds the ball's shadow and any dark table grain, so a clean frame is not 0 (a 17-frame 480x272 clip on the 3060 read 400 to 1,500); the patch
of the 81-frame 864x480 clip should be a jump against the same run's other frames and against the other runs' same frame. The thresholds are a starting point: calibrate on a frame known to have the patch against one that does not, and read the table, not one number.
With several folders it prints one column per folder (dark pixels in the ball's box) so runs can be compared frame by frame."""
import glob, os, sys
import numpy as np
from PIL import Image

def scan(folder):
    rows = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True)):
        a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        ball = (r > 140) & (g < 100) & (b < 100)
        n = int(ball.sum())
        if n < 200:
            rows.append((n, None, None))
            continue
        ys, xs = np.nonzero(ball)
        y0, y1, x0, x1 = max(ys.min() - 12, 0), ys.max() + 12, max(xs.min() - 12, 0), xs.max() + 12
        box = a[y0:y1, x0:x1]
        luma = 0.299 * box[..., 0] + 0.587 * box[..., 1] + 0.114 * box[..., 2]
        dark = (luma < 70) & ~((box[..., 0] > 100) & (box[..., 0] > box[..., 1] + 40))
        rows.append((n, int(dark.sum()), float(dark.mean())))
    return rows

def main():
    folders = sys.argv[1:]
    if not folders:
        sys.exit(__doc__)
    tables = [scan(f) for f in folders]
    names = [os.path.basename(os.path.normpath(f)) for f in folders]
    print("frame  " + "  ".join(f"{n[:18]:>18}" for n in names) + "   (dark pixels in the ball's box; - = no ball found)")
    for i in range(max(len(t) for t in tables)):
        cells = []
        for t in tables:
            row = t[i] if i < len(t) else None
            cells.append(f"{'-' if row is None or row[1] is None else row[1]:>18}")
        print(f"{i + 1:5d}  " + "  ".join(cells))
    for name, t in zip(names, tables):
        counts = [r[1] for r in t if r[1] is not None]
        if counts:
            print(f"{name}: frames with a ball {len(counts)}, max dark {max(counts)} at frame {[i + 1 for i, r in enumerate(t) if r[1] == max(counts)][0]}, "
                  f"median {int(np.median(counts))}")

if __name__ == "__main__":
    main()
