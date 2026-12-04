"""Per-frame scan for the dark, cracked-looking patch INSIDE the red ball of the MovieRoll red-ball clips. Usage: python dark_scan.py <frames folder> [more folders...]
Needs numpy and Pillow (both come with diffusers); scipy (optional) gives the largest blob and keeps the largest red blob. Frames are the *.png under each folder, sorted by name.
Per frame: the ball's mask is hue-based, R > G + 40 and R > B + 40 and |G - B| < 30 at any luma (red or pink at any shade, so the shaded side counts; the orange-brown table has G well above B and is out), largest blob; it is filled (every pixel between the first and last mask pixel of its row
AND of its column), then eroded by ERODE = 10 px (away from the limb, where the ball's own shade is dark red). Inside that region the patch mask is R < 100 and luma < 70 (the ball's own shade is
R 128 to 190 with G, B near 0 to 32; the patch is darker, R 0 to 100). Columns per folder: ball area (px), patch px inside, largest connected blob of the patch mask (px; the cracked patch is a
blob of about 40 x 70 px at 864x480, scattered shaded-limb pixels are not). The blob's centre is in the ball's own units (+x right, +y down), because the ball's shaded underside is also dark red: the cracked patch sat on the right at mid height (about +0.4, 0), the underside at y > +0.5; and read the blob's size jump from frame to frame (an abrupt jump, not a smooth change as the ball moves). One line per frame, then one summary line per folder."""
import glob, os, re, sys
import numpy as np
from PIL import Image
try:
    from scipy import ndimage
except ImportError:
    ndimage = None

ERODE = 10

def ball_region(a):
    red = (a[..., 0] > a[..., 1] + 40) & (a[..., 0] > a[..., 2] + 40) & (np.abs(a[..., 1] - a[..., 2]) < 30)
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
    """Rows keyed by the frame number at the end of each file name (frame-0053.png is 53; the decode fact names a sub-clip by the full decode's numbers), else by position."""
    out = {}
    for position, path in enumerate(sorted(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True)), 1):
        tail = re.search(r"(\d+)\.png$", os.path.basename(path))
        number = int(tail.group(1)) if tail else position
        a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
        region = ball_region(a)
        area = int(region.sum())
        if area < 100:
            out[number] = (area, None, None, (0.0, 0.0)); continue
        luma = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
        patch = region & (a[..., 0] < 100) & (luma < 70)
        blob, where = int(patch.sum()), (0.0, 0.0)
        if ndimage is not None and blob:
            labels, count = ndimage.label(patch)
            sizes = ndimage.sum(patch, labels, range(1, count + 1))
            biggest = labels == (1 + int(np.argmax(sizes)))
            blob = int(sizes.max())
            ys, xs = np.nonzero(region)
            by, bx, ry, rx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2, max((ys.max() - ys.min()) / 2, 1), max((xs.max() - xs.min()) / 2, 1)
            cy, cx = ndimage.center_of_mass(biggest)
            where = ((cx - bx) / rx, (cy - by) / ry)   # the blob's centre in the ball's own units: +x right, +y down; the cracked patch sat at about (+0.4, 0), the shaded underside is at y > +0.5
        out[number] = (area, int(patch.sum()), blob, where)
    return out

def main():
    folders = sys.argv[1:]
    if not folders:
        sys.exit(__doc__)
    tables = [scan(f) for f in folders]
    names = ["/".join(os.path.normpath(f).split(os.sep)[-2:])[-26:] for f in folders]
    print("frame  " + "  ".join(f"{n:>34}" for n in names) + "   (ball area | patch px | largest blob | blob centre x,y in ball units; - = no ball)")
    for number in sorted({n for t in tables for n in t}):
        cells = []
        for t in tables:
            r = t.get(number)
            cells.append(f"{'-':>34}" if r is None or r[1] is None else f"{r[0]:>8d} {r[1]:>6d} {r[2]:>6d} {r[3][0]:+.2f},{r[3][1]:+.2f}")
        print(f"{number:5d}  " + "  ".join(cells))
    for name, t in zip(names, tables):
        d = {n: r[1] for n, r in t.items() if r[1] is not None}
        if d:
            top = max(d, key=d.get)
            print(f"{name}: frames with a ball {len(d)}, max patch px {d[top]} at frame {top}, median {int(np.median(list(d.values())))}, largest blob {max(r[2] for r in t.values() if r[1] is not None)}")

if __name__ == "__main__":
    main()
