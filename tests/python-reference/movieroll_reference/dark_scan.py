"""Per-frame scan for the dark, cracked-looking patch INSIDE the red ball of the MovieRoll red-ball clips. Usage: python dark_scan.py <frames folder> [more folders...]
Needs numpy and Pillow (both come with diffusers); scipy is used when present, to keep the largest red blob. Frames are the *.png under each folder, sorted by name.
Per frame: the red ball mask (R > 140, G < 100, B < 100, largest blob) is filled (every pixel between the first and last red pixel of its row AND of its column, so a dark patch
surrounded by red is inside), eroded by 3 px, and the dark (luma < 70), not-reddish pixels inside that region are counted. Nothing outside the ball counts (no shadow, no table).
Columns per folder: ball area (px), dark px inside, dark share of the area. One line per frame, then one summary line per folder."""
import glob, os, sys
import numpy as np
from PIL import Image
try:
    from scipy import ndimage
except ImportError:
    ndimage = None

ERODE = 3

def ball_region(a):
    red = (a[..., 0] > 140) & (a[..., 1] < 100) & (a[..., 2] < 100)
    if ndimage is not None and red.any():
        labels, count = ndimage.label(red)
        if count > 1:
            red = labels == (1 + int(np.argmax(ndimage.sum(red, labels, range(1, count + 1)))))
    rows = np.cumsum(red, axis=1) > 0
    rows &= np.cumsum(red[:, ::-1], axis=1)[:, ::-1] > 0
    cols = np.cumsum(red, axis=0) > 0
    cols &= np.cumsum(red[::-1], axis=0)[::-1] > 0
    region = rows & cols
    for _ in range(ERODE):
        p = np.pad(region, 1)
        region = p[1:-1, 1:-1] & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return region

def scan(folder):
    out = []
    for path in sorted(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True)):
        a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
        region = ball_region(a)
        area = int(region.sum())
        if area < 100:
            out.append((area, None, None)); continue
        luma = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        dark = region & (luma < 70) & ~((a[..., 0] > 100) & (a[..., 0] > a[..., 1] + 40))
        out.append((area, int(dark.sum()), float(dark.sum()) / area))
    return out

def main():
    folders = sys.argv[1:]
    if not folders:
        sys.exit(__doc__)
    tables = [scan(f) for f in folders]
    names = ["/".join(os.path.normpath(f).split(os.sep)[-2:])[-26:] for f in folders]
    print("frame  " + "  ".join(f"{n:>26}" for n in names) + "   (ball area | dark px inside | share; - = no ball)")
    for i in range(max(len(t) for t in tables)):
        cells = []
        for t in tables:
            r = t[i] if i < len(t) else None
            cells.append(f"{'-':>26}" if r is None or r[1] is None else f"{r[0]:>9d} {r[1]:>7d} {r[2]:>7.4f}")
        print(f"{i + 1:5d}  " + "  ".join(cells))
    for name, t in zip(names, tables):
        d = [r[1] for r in t if r[1] is not None]
        if d:
            print(f"{name}: frames with a ball {len(d)}, max dark {max(d)} at frame {1 + [r[1] for r in t].index(max(d))}, median {int(np.median(d))}")

if __name__ == "__main__":
    main()
