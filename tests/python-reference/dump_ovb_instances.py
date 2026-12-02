"""OpenCV/scipy reference for Open Vision Banana's instance segmentation post-processing, for OvbInstanceParityTests.

The release functions below are TRANSCRIPTIONS read from OpenVisionBanana/OpenVisionBanana
@ d457d3f7fe3a871d757956167ed552a1b4762ad8 (Apache-2.0); nothing from that repository is imported or executed. They call the
real scipy and OpenCV, so the C# port is compared against cv2.grabCut, cv2.kmeans, ndimage.label and distance_transform_edt
themselves, not against another transcription:

  snap_rgb, fill_gaps, refine_grabcut, decode_and_refine   evaluation/instanceseg/postprocess.py L114-L196
  decode_instances                                           evaluation/instanceseg/decode.py L75-L186
  build_draw_prompt (fixeddraw_32_lr), BASE_TEMPLATES,
  ORDER_NUMBERING_LR, _ordinal                                common/instanceseg/prompts.py L93-L379
  named_separation_order, srgb_to_lab                        common/instanceseg/colors.py L91-L116, common/semseg/build_palette.py L36-L57
  the named palette                                          common/instanceseg/instance_palette_named.json (transcribed below)
  evaluator defaults (tau 58, gamma 1, theta_size 8e-4)       evaluation/instanceseg/inference_flux2_klein_instanceseg.py L478-L482

Run on CPU in a venv with the versions the release reports identical masks for (OpenCV 4.10, NumPy 2.2.6, SciPy 1.15.3):

    python -m venv E:/venvs/ovb-grabcut-ref
    E:/venvs/ovb-grabcut-ref/Scripts/python -m pip install opencv-python-headless==4.10.0.84 numpy==2.2.6 scipy==1.15.3 pillow safetensors
    E:/venvs/ovb-grabcut-ref/Scripts/python -I tests/python-reference/dump_ovb_instances.py \
        --out tests/HartsyInference.Engine.Tests/Fixtures/ovb_instances --large tests/python-reference/ovb_instances_large \
        --sweep tests/python-reference/ovb_instances_sweep --sweep-count 60

--out writes the small synthetic fixture (committed), with every stage and the GrabCut models after each iteration. --large
writes the 1024x768 integer-formula case (gitignored, ~5 MB) and prints the OpenCV-side timings (cv2.setNumThreads(1), as
the release runs). --sweep writes random synthetic scenes (gitignored, ~8 MB) for an end-to-end count of differing pixels.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import PIL
import scipy
from PIL import Image
from safetensors.numpy import save_file
from scipy import ndimage
from scipy.spatial import cKDTree

COMMIT = "d457d3f7fe3a871d757956167ed552a1b4762ad8"

# common/instanceseg/instance_palette_named.json, in file order.
NAMED = [
    ("blue", (30, 60, 220)), ("green", (40, 160, 50)), ("red", (220, 30, 30)), ("sky blue", (120, 200, 235)),
    ("yellow", (250, 225, 30)), ("pink", (250, 130, 190)), ("beige", (235, 220, 170)), ("brown", (130, 75, 40)),
    ("magenta", (230, 40, 200)), ("navy", (20, 25, 110)), ("orange", (245, 130, 30)), ("dark green", (20, 90, 35)),
    ("salmon", (250, 150, 130)), ("mint", (150, 240, 180)), ("lime", (170, 235, 40)), ("wine", (110, 30, 60)),
    ("olive", (120, 120, 25)), ("lavender", (200, 170, 235)), ("teal", (20, 130, 130)), ("hot pink", (255, 40, 150)),
    ("plum", (150, 70, 140)), ("gray", (140, 140, 140)), ("purple", (140, 30, 170)), ("white", (250, 250, 250)),
    ("steel blue", (70, 130, 180)), ("cyan", (40, 210, 210)), ("royal blue", (55, 90, 210)), ("sea green", (45, 170, 120)),
    ("rust", (180, 70, 25)), ("mustard", (205, 170, 30)), ("mauve", (200, 150, 170)), ("maroon", (125, 25, 30)),
    ("crimson", (200, 20, 60)), ("coral", (255, 120, 85)), ("apricot", (255, 180, 120)), ("light green", (150, 230, 130)),
]

BASE_TEMPLATES = [
    "[TASK: INSTANCE_SEGMENTATION] This image shows segmentation masks for {np} from the input image. The "
    "background is set to black color [0, 0, 0]. Each {np} instance is represented "
    "by a solid mask, and a different color is used for each mask.",
    "[TASK: INSTANCE_SEGMENTATION] This image shows segmentation masks for {np} from the input image. The "
    "background is set to black color [0, 0, 0]. Each {np} is represented by a "
    "different color.",
    '[TASK: INSTANCE_SEGMENTATION] Generate an instance segmentation visualization of this image. Each "{np}" is '
    "colored differently. Leave everything else black [0, 0, 0].",
    '[TASK: INSTANCE_SEGMENTATION] This image is a segmentation task derived from the input. The "{np}" instances '
    "are each represented by a unique, solid color on a black [0, 0, 0] background.",
]
ORDER_NUMBERING_LR = (
    " Instances are numbered by where their mask first appears in a left-to-right "
    "scan of the image (ties broken top to bottom)."
)

TAU, THETA_SIZE, THETA_EROSION, GAMMA = 58.0, 8e-4, 0.1, 1.0
GAPFILL_RADIUS, GAPFILL_THRESHOLD = 3.0, 58.0
GRABCUT = {"iterations": 2, "band": {"mode": "fixed", "radius": 3}, "ring_scale": 1.0, "crop_margin": 5, "min_area_ratio": 0.9}
K3 = np.ones((3, 3), np.uint8)


def srgb_to_lab(rgb):
    srgb = rgb.astype(np.float64) / 255.0
    lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]])
    xyz = (lin @ m.T) / np.array([0.95047, 1.0, 1.08883])
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def named_separation_order():
    lab = srgb_to_lab(np.array([rgb for _, rgb in NAMED], dtype=np.int64))
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    chosen = [int(np.argmax(chroma))]
    d = ((lab - lab[chosen[0]]) ** 2).sum(axis=1)
    d[chosen[0]] = -1.0
    while len(chosen) < len(lab):
        nxt = int(np.argmax(d))
        chosen.append(nxt)
        d = np.minimum(d, ((lab - lab[nxt]) ** 2).sum(axis=1))
        d[nxt] = -1.0
    return chosen


POOL = [NAMED[i] for i in named_separation_order()[:32]]
POOL_RGB = [rgb for _, rgb in POOL]


def ordinal(i):
    if 10 <= i % 100 <= 13:
        return f"{i}th"
    return f"{i}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(i % 10, 'th') }"


def instance_prompt(np_text, template_index):
    tokens = [name for name, _ in POOL]
    clauses = [f"The {ordinal(1)} {np_text} is {tokens[0]}"]
    clauses += [f"the {ordinal(i + 1)} is {tok}" for i, tok in enumerate(tokens) if i > 0]
    return BASE_TEMPLATES[template_index].format(np=np_text) + ORDER_NUMBERING_LR + " " + ", ".join(clauses) + "."


def snap_rgb(raw, colors, bg_color=(0, 0, 0)):
    palette = np.asarray([bg_color, *colors], dtype=np.float64)
    _, nearest = cKDTree(palette).query(np.asarray(raw, np.float64).reshape(-1, 3))
    return Image.fromarray(palette[nearest].reshape(np.asarray(raw).shape).astype(np.uint8)), nearest


def decode_instances(image, bg_color=(0, 0, 0), tau=TAU, theta_size=THETA_SIZE, theta_erosion=THETA_EROSION, gamma=GAMMA):
    arr = np.asarray(image).astype(np.float64)
    h, w = arr.shape[:2]
    tau2 = float(tau) * float(tau)
    structure = ndimage.generate_binary_structure(2, 2)
    min_area = theta_size * h * w
    foreground = ((arr - np.asarray(bg_color, dtype=np.float64)) ** 2).sum(axis=-1) >= tau2
    bin_w = max(1.0, float(tau))
    q = np.floor(arr / bin_w).astype(np.int64)
    qid = (q[..., 0] * 512 + q[..., 1]) * 512 + q[..., 2]
    labels = np.zeros((h, w), dtype=np.int64)
    offset = 0
    if foreground.any():
        uniq, counts = np.unique(qid[foreground], return_counts=True)
        for v in uniq[counts >= max(1.0, min_area)]:
            comp, ncomp = ndimage.label(foreground & (qid == v), structure=structure)
            if ncomp:
                m = comp > 0
                labels[m] = comp[m] + offset
                offset += ncomp
    if offset == 0:
        return [], labels
    areas = np.bincount(labels.ravel(), minlength=offset + 1)
    keep = [l for l in range(1, offset + 1) if areas[l] >= min_area]
    if not keep:
        return [], labels
    boxes = ndimage.find_objects(labels)
    chan_sums = [np.bincount(labels.ravel(), weights=arr[..., c].ravel(), minlength=offset + 1) for c in range(3)]
    erosion_k = np.ones((3, 3), dtype=bool)
    survivors = []
    for l in keep:
        sub = labels[boxes[l - 1]] == l
        area = int(sub.sum())
        if area and int(ndimage.binary_erosion(sub, structure=erosion_k).sum()) / area >= theta_erosion:
            survivors.append(l)
    if not survivors:
        return [], labels

    def box_tuple(l):
        r, c = boxes[l - 1]
        return r.start, r.stop, c.start, c.stop

    def box_area(b):
        return (b[1] - b[0]) * (b[3] - b[2])

    bx = {l: box_tuple(l) for l in survivors}
    barea = {l: box_area(bx[l]) for l in survivors}
    mean = {l: np.array([chan_sums[c][l] / areas[l] for c in range(3)]) for l in survivors}
    parent = {l: l for l in survivors}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(survivors)):
        a = survivors[i]
        for j in range(i + 1, len(survivors)):
            b = survivors[j]
            if float(((mean[a] - mean[b]) ** 2).sum()) > tau2:
                continue
            ba, bb = bx[a], bx[b]
            union = (min(ba[0], bb[0]), max(ba[1], bb[1]), min(ba[2], bb[2]), max(ba[3], bb[3]))
            if box_area(union) <= gamma * (barea[a] + barea[b]):
                parent[find(a)] = find(b)
    groups = {}
    for l in survivors:
        groups.setdefault(find(l), []).append(l)
    return [np.isin(labels, ids) for ids in groups.values()], labels


def fill_gaps(raw_up, masks, radius=GAPFILL_RADIUS, threshold=GAPFILL_THRESHOLD, bg_color=(0, 0, 0)):
    if not masks:
        return masks, None
    labels = np.zeros(raw_up.shape[:2], np.int32)
    for index, mask in enumerate(masks, 1):
        labels[mask] = index
    painted = ((raw_up.astype(np.float64) - np.asarray(bg_color)) ** 2).sum(-1) >= threshold ** 2
    distance, (iy, ix) = ndimage.distance_transform_edt(labels == 0, return_indices=True)
    nearest = labels[iy, ix]
    add = painted & (labels == 0) & (distance <= radius)
    labels[add] = nearest[add]
    return [labels == index for index in range(1, len(masks) + 1)], (iy, ix)


def trimap(mask, config, height, width):
    """refine_grabcut's crop and initial GrabCut mask for one instance (None when the release keeps the mask as is)."""
    area = int(mask.sum())
    if not area:
        return None
    band = config["band"]
    radius = band["radius"] if band["mode"] == "fixed" else max(band["min_radius"], int(band["scale"] * np.sqrt(area)))
    ring = max(1, int(round(radius * config["ring_scale"])))
    margin = config["crop_margin"] * max(radius, ring)
    ys, xs = np.where(mask)
    y0, y1 = max(0, ys.min() - margin), min(height, ys.max() + margin + 1)
    x0, x1 = max(0, xs.min() - margin), min(width, xs.max() + margin + 1)
    sub = mask[y0:y1, x0:x1].astype(np.uint8)
    gc = np.full(sub.shape, cv2.GC_BGD, np.uint8)
    gc[cv2.dilate(sub, K3, iterations=ring) > 0] = cv2.GC_PR_BGD
    gc[sub > 0] = cv2.GC_PR_FGD
    gc[cv2.erode(sub, K3, iterations=radius) > 0] = cv2.GC_FGD
    if not (gc == cv2.GC_FGD).any() or sub.size < 64:
        return None
    return (int(y0), int(y1), int(x0), int(x1)), gc, area


def refine_grabcut(photo_bgr, masks, config, record=None):
    """The release's refine_grabcut. With record, each grabCut runs as one INIT_WITH_MASK iteration then one GC_EVAL
    iteration, which is the same computation (GC_EVAL rebuilds the GMMs from the models the first call returned and draws no
    random numbers), so the stage outputs can be saved; main() checks the masks equal a one-call run."""
    height, width = photo_bgr.shape[:2]
    output = []
    for index, mask in enumerate(masks):
        t = trimap(mask, config, height, width)
        if t is None:
            output.append(mask)
            continue
        (y0, y1, x0, x1), gc, area = t
        crop = np.ascontiguousarray(photo_bgr[y0:y1, x0:x1])
        bgd, fgd = np.zeros((1, 65)), np.zeros((1, 65))
        try:
            if record is None:
                cv2.grabCut(crop, gc, None, bgd, fgd, config["iterations"], cv2.GC_INIT_WITH_MASK)
            else:
                record[f"inst{index}_trimap"] = gc.copy()
                record[f"inst{index}_box"] = np.array([y0, y1, x0, x1], np.int32)
                cv2.grabCut(crop, gc, None, bgd, fgd, 1, cv2.GC_INIT_WITH_MASK)
                record[f"inst{index}_gc1"] = gc.copy()
                record[f"inst{index}_bgd1"] = bgd.copy()
                record[f"inst{index}_fgd1"] = fgd.copy()
                for _ in range(config["iterations"] - 1):
                    cv2.grabCut(crop, gc, None, bgd, fgd, 1, cv2.GC_EVAL)
                record[f"inst{index}_gc2"] = gc.copy()
                record[f"inst{index}_bgd2"] = bgd.copy()
                record[f"inst{index}_fgd2"] = fgd.copy()
        except cv2.error:
            output.append(mask)
            continue
        refined = np.zeros_like(mask)
        refined[y0:y1, x0:x1] = (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)
        output.append(refined if refined.sum() >= config["min_area_ratio"] * area else mask)
    return output


def postprocess(raw_gen, photo, size, seed, record=None, timings=None):
    """decode_and_refine with the evaluator's defaults (snapping, gapfill, GrabCut, order gapfill_grabcut). size = (w, h)."""
    t0 = time.perf_counter()
    snapped, nearest = snap_rgb(raw_gen, POOL_RGB)
    t1 = time.perf_counter()
    decoded_up = np.asarray(snapped.resize(size, Image.Resampling.NEAREST))
    masks, comp_labels = decode_instances(decoded_up)
    t2 = time.perf_counter()
    raw_up = np.asarray(Image.fromarray(raw_gen).resize(size, Image.Resampling.NEAREST))
    decoded_masks = list(masks)
    masks, feature = fill_gaps(raw_up, masks)
    t3 = time.perf_counter()
    filled_masks = list(masks) if masks else []
    if masks:
        cv2.setNumThreads(1)
        cv2.setRNGSeed(seed)
        rgb = np.asarray(Image.fromarray(photo).resize(size, Image.Resampling.BILINEAR))
        masks = refine_grabcut(rgb[:, :, ::-1], masks, GRABCUT, record)
    t4 = time.perf_counter()
    if timings is not None:
        timings.append({"snap": t1 - t0, "decode": t2 - t1, "gapfill": t3 - t2, "grabcut": t4 - t3, "total": t4 - t0})
    if record is not None:
        record["snapped"] = np.asarray(snapped)
        record["snap_index"] = nearest.reshape(raw_gen.shape[:2]).astype(np.int32)
        record["decoded_up"] = decoded_up
        record["components"] = comp_labels.astype(np.int32)
        if feature is not None:
            record["feature_y"] = feature[0].astype(np.int32)
            record["feature_x"] = feature[1].astype(np.int32)
    return decoded_masks, filled_masks, masks


def stack(masks, h, w):
    return np.stack([m.astype(np.uint8) for m in masks]) if masks else np.zeros((0, h, w), np.uint8)


# ----------------------------------------------------------------------------------------------------------------- inputs
def ellipse(h, w, cy, cx, ry, rx):
    y, x = np.mgrid[0:h, 0:w]
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0


def small_case():
    """64x48 photo, 48x36 painted answer: four instances (one split in two same-colour fragments), boundary blends, dim
    painted gaps for the gap fill, speckles and a thin line the decoder prunes, and pixels exactly equidistant from two
    prompted colours (snap ties)."""
    rng = np.random.default_rng(20261201)
    H, W, h, w = 48, 64, 36, 48
    photo = np.zeros((H, W, 3), np.float64)
    yy = np.arange(H)[:, None]
    photo[..., 0], photo[..., 1], photo[..., 2] = 70 + yy * 0.8, 90 + yy * 0.5, 120 - yy * 0.4
    objects = [  # (cy, cx, ry, rx) in photo pixels, photo colour, pool index
        ((15, 16, 8, 10), (200, 60, 50), 0),
        ((14, 43, 8, 9), (60, 170, 80), 2),
        ((36, 22, 7, 12), (230, 210, 60), 1),
        ((37, 50, 8, 9), (190, 190, 205), 3),
    ]
    for (cy, cx, ry, rx), colour, _ in objects:
        photo[ellipse(H, W, cy, cx, ry, rx)] = colour
    photo = np.clip(photo + rng.normal(0, 7, photo.shape), 0, 255).astype(np.uint8)

    s = h / H
    raw = rng.integers(0, 22, size=(h, w, 3))  # dark background noise, all below tau from black
    for (cy, cx, ry, rx), _, k in objects:
        shape = ellipse(h, w, cy * s + 0.6, cx * s - 0.4, ry * s, rx * s)
        raw[shape] = np.asarray(POOL_RGB[k]) + rng.integers(-16, 17, size=(int(shape.sum()), 3))
    # The fourth instance in two same-coloured fragments: a black cut through it.
    raw[27:29, 33:40] = rng.integers(0, 15, size=(2, 7, 3))
    # Blended rings at half intensity around the first instance.
    ring = ellipse(h, w, 15 * s + 0.6, 16 * s - 0.4, 8 * s + 1.2, 10 * s + 1.2) & ~ellipse(h, w, 15 * s + 0.6, 16 * s - 0.4, 8 * s, 10 * s)
    raw[ring] = (np.asarray(POOL_RGB[0]) * 0.5).astype(np.int64) + rng.integers(-6, 7, size=(int(ring.sum()), 3))
    # Dim paint the snap sends to black but the gap fill counts as painted (distance from black >= 58).
    raw[18:21, 19:23] = [35, 30, 40]
    raw[8:12, 24:27] = [35, 30, 40]
    # Speckles and a thin line of a prompted colour: pruned by size and by the erosion test.
    for _ in range(6):
        raw[rng.integers(0, h), rng.integers(0, w)] = POOL_RGB[int(rng.integers(4, 32))]
    raw[33, 2:14] = POOL_RGB[5]
    raw = np.clip(raw, 0, 255).astype(np.uint8)
    # No pixel may sit exactly between two snap targets: cKDTree does not break such ties by target order (see tie_colours), so the
    # end-to-end fixture keeps clear of them and the ties are pinned on their own.
    while (tied := snap_ties(raw)).any():
        raw[tied, 0] = np.where(raw[tied, 0] < 255, raw[tied, 0] + 1, raw[tied, 0] - 1)
    return photo, raw, tie_colours()


def snap_ties(raw):
    targets = np.asarray([(0, 0, 0), *POOL_RGB], dtype=np.int64)
    flat = raw.reshape(-1, 3).astype(np.int64)
    tied = np.zeros(len(flat), bool)
    for start in range(0, len(flat), 65536):
        d = ((flat[start:start + 65536, None, :] - targets[None]) ** 2).sum(-1)
        tied[start:start + 65536] = (d == d.min(1, keepdims=True)).sum(1) > 1
    return tied.reshape(raw.shape[:2])


def tie_colours():
    """Integer colours exactly between two snap targets (black first, then the pool) and nearer to no other, with the index
    cKDTree returns for each. cKDTree does not break these ties by target order (measured with SciPy 1.15.3 on Windows: the
    earlier target in 10 of 23); the C# port takes the earlier target."""
    targets = np.asarray([(0, 0, 0), *POOL_RGB], dtype=np.int64)
    out = []
    for a in range(len(targets)):
        for b in range(a + 1, len(targets)):
            s = targets[a] + targets[b]
            if (s % 2).any():
                continue
            mid = s // 2
            d = ((targets - mid) ** 2).sum(1)
            if (d < d[a]).sum() == 0 and (d == d[a]).sum() == 2:
                out.append([int(v) for v in mid])
    _, chosen = cKDTree(targets.astype(np.float64)).query(np.asarray(out, np.float64))
    return [{"rgb": c, "tied": [int(i) for i in np.flatnonzero(((targets - c) ** 2).sum(1) == ((targets - c) ** 2).sum(1).min())],
             "cKDTree": int(k)} for c, k in zip(out, chosen)]


def large_case(W=1024, H=768):
    """Integer-formula 1024x768 photo and painted answer at the same size, reproduced exactly by OvbInstanceParityTests."""
    y, x = np.mgrid[0:H, 0:W].astype(np.int64)
    base = (((x * 3 + y * 5) >> 3) & 63) + 60
    photo = np.stack([base + (x * y) % 23, base + 30 + x % 17, base + 50 + y % 19], axis=-1)
    raw = np.stack([(x * 13 + y * 7) % 9, (x * 5 + y * 11) % 9, (x * 7 + y * 3) % 9], axis=-1)
    for k, (cx, cy, rx, ry) in enumerate(LARGE_OBJECTS):
        inside = (x - cx) ** 2 * ry * ry + (y - cy) ** 2 * rx * rx <= rx * rx * ry * ry
        colour = np.asarray(LARGE_PHOTO_COLOURS[k], np.int64)
        photo[inside] = colour + ((x * 7 + y * 11) % 21 - 10)[inside][:, None]
        px, py, prx, pry = cx + 3, cy - 2, rx - 1, ry - 1
        painted = (x - px) ** 2 * pry * pry + (y - py) ** 2 * prx * prx <= prx * prx * pry * pry
        raw[painted] = np.asarray(POOL_RGB[k], np.int64) + ((x + y) % 7 - 3)[painted][:, None]
    return np.clip(photo, 0, 255).astype(np.uint8), np.clip(raw, 0, 255).astype(np.uint8)


LARGE_OBJECTS = [(180, 200, 120, 90), (520, 180, 150, 110), (840, 260, 110, 160), (300, 560, 160, 120),
                 (700, 600, 200, 100), (930, 680, 60, 50)]
LARGE_PHOTO_COLOURS = [(200, 60, 50), (60, 170, 80), (230, 210, 60), (90, 80, 200), (190, 190, 205), (40, 40, 40)]


def kmeans_reference(photo_bgr, gc, seed):
    """cv2.kmeans exactly as grabCut's initGMMs calls it (5 clusters, 10 iterations, k-means++, one attempt) on the
    background then the foreground samples of one trimap, with the RNG freshly seeded."""
    crop = photo_bgr.reshape(-1, 3).astype(np.float32)
    flat = gc.reshape(-1)
    bgd = crop[(flat == cv2.GC_BGD) | (flat == cv2.GC_PR_BGD)]
    fgd = crop[(flat == cv2.GC_FGD) | (flat == cv2.GC_PR_FGD)]
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_MAX_ITER, 10, 0.0)
    cb, lb, centers_b = cv2.kmeans(bgd, min(5, len(bgd)), None, criteria, 0, cv2.KMEANS_PP_CENTERS)
    cf, lf, centers_f = cv2.kmeans(fgd, min(5, len(fgd)), None, criteria, 0, cv2.KMEANS_PP_CENTERS)
    return {"km_bgd_labels": lb.reshape(-1).astype(np.int32), "km_fgd_labels": lf.reshape(-1).astype(np.int32),
            "km_bgd_centers": centers_b.astype(np.float32), "km_fgd_centers": centers_f.astype(np.float32),
            "km_compactness": np.array([cb, cf], np.float64)}


def write_small(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    photo, raw, ties = small_case()
    H, W = photo.shape[:2]
    tensors = {"photo": photo, "raw": raw}
    meta_seeds = []
    for seed in (0, 12345):
        record = {} if seed == 0 else None
        decoded, filled, final = postprocess(raw, photo, (W, H), seed, record)
        # The staged run must equal the release's one-call run.
        _, _, oneshot = postprocess(raw, photo, (W, H), seed)
        assert all(np.array_equal(a, b) for a, b in zip(final, oneshot)), "staged grabCut differs from the one-call run"
        tensors[f"final_seed{seed}"] = stack(final, H, W)
        meta_seeds.append(seed)
        if record is not None:
            tensors["decoded"] = stack(decoded, H, W)
            tensors["filled"] = stack(filled, H, W)
            for key, value in record.items():
                tensors[key] = np.ascontiguousarray(value)
    # Standalone kmeans on the first refined instance's trimap and crop, seeded as the pipeline seeds it (seed 0, and no
    # earlier instance drew a number: skipped instances never reach grabCut).
    first = min(int(k[4:-4]) for k in tensors if k.startswith("inst") and k.endswith("_box"))
    y0, y1, x0, x1 = (int(v) for v in tensors[f"inst{first}_box"])
    tensors.update(kmeans_reference(np.ascontiguousarray(photo[y0:y1, x0:x1, ::-1]), tensors[f"inst{first}_trimap"], 0))
    tensors["km_instance"] = np.array([first], np.int32)
    # ndimage.label 8-connectivity order and the EDT feature transform on a small pattern with ties.
    pattern = np.zeros((9, 11), bool)
    pattern[1, 1] = pattern[1, 7] = pattern[7, 1] = pattern[7, 7] = pattern[4, 9] = True
    pattern[2, 2] = pattern[6, 6] = True
    lab, _ = ndimage.label(pattern, structure=ndimage.generate_binary_structure(2, 2))
    _, (fy, fx) = ndimage.distance_transform_edt(~pattern, return_indices=True)
    tensors["edt_pattern"] = pattern.astype(np.uint8)
    tensors["edt_fy"], tensors["edt_fx"] = fy.astype(np.int32), fx.astype(np.int32)
    tensors["label_pattern"] = lab.astype(np.int32)
    # PIL's NEAREST accumulates its step in double, so ratios that are not dyadic pick other source pixels than (x + 0.5) * step.
    # The engine generates at the photo's size floored to 16 (1024x472 -> 1024x464), exactly such a ratio.
    nearest_src = np.random.default_rng(5).integers(0, 256, size=(464, 6, 3), dtype=np.uint8)
    tensors["nearest_src"] = nearest_src
    for name, size in (("nearest_up", (7, 472)), ("nearest_down", (5, 290)), ("nearest_same_rows", (9, 464))):
        tensors[name] = np.asarray(Image.fromarray(nearest_src).resize(size, Image.Resampling.NEAREST))
    save_file({k: np.ascontiguousarray(v) for k, v in tensors.items()}, str(out / "reference.safetensors"))
    (out / "meta.json").write_text(json.dumps({
        "ovbCommit": COMMIT, "height": H, "width": W, "generationHeight": raw.shape[0], "generationWidth": raw.shape[1],
        "seeds": meta_seeds, "tau": TAU, "thetaSize": THETA_SIZE, "thetaErosion": THETA_EROSION, "gamma": GAMMA,
        "gapfillRadius": GAPFILL_RADIUS, "gapfillThreshold": GAPFILL_THRESHOLD, "grabcut": GRABCUT,
        "pool": [{"name": n, "rgb": list(c)} for n, c in POOL], "ties": ties,
        "prompts": {f"car/{i}": instance_prompt("car", i) for i in range(4)} | {"driver's seat/2": instance_prompt("driver's seat", 2)},
        "versions": versions(),
        "note": "synthetic inputs; masks are uint8 stacks [instances, H, W]; inst<k>_* are the GrabCut stages of instance k at seed 0",
    }, indent=1))
    print("wrote", out, "instances:", len(tensors["final_seed0"]))


def versions():
    return {"opencv": cv2.__version__, "numpy": np.__version__, "scipy": scipy.__version__, "pillow": PIL.__version__,
            "python": platform.python_version(), "platform": platform.platform(), "cv2Threads": 1}


def time_large(out: Path | None, runs: int):
    photo, raw = large_case()
    H, W = photo.shape[:2]
    assert not snap_ties(raw).any(), "the large case has a pixel exactly between two snap targets"
    postprocess(raw, photo, (W, H), 0)  # warm-up
    timings = []
    final = None
    for _ in range(runs):
        _, _, final = postprocess(raw, photo, (W, H), 0, timings=timings)
    summary = {k: statistics.median(t[k] for t in timings) * 1000 for k in timings[0]}
    print("OpenCV/scipy 1024x768 medians over", runs, "runs (ms):", json.dumps({k: round(v, 1) for k, v in summary.items()}))
    print("instances:", len(final), "areas:", [int(m.sum()) for m in final])
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        save_file({"final_seed0": stack(final, H, W)}, str(out / "reference.safetensors"))
        (out / "meta.json").write_text(json.dumps({"ovbCommit": COMMIT, "width": W, "height": H, "timingsMs": summary,
                                                   "runs": runs, "versions": versions()}, indent=1))
        print("wrote", out)


def sweep_case(rng, keep_ties=False):
    """A random scene: 2-9 ellipses on a gradient photo, painted with random pool colours, offset, jittered and sprinkled with
    wrong colours, at the photo's size or a random smaller generation size."""
    H, W = int(rng.integers(60, 161)), int(rng.integers(60, 201))
    scale = float(rng.choice([1.0, 0.75, 0.5]))
    h, w = max(16, int(H * scale)), max(16, int(W * scale))
    yy, xx = np.mgrid[0:H, 0:W]
    photo = np.stack([40 + xx * rng.uniform(0, 1), 60 + yy * rng.uniform(0, 1), 90 + (xx + yy) * rng.uniform(0, 0.5)], -1)
    raw = rng.integers(0, 25, size=(h, w, 3))
    for k in rng.choice(32, size=int(rng.integers(2, 10)), replace=False):
        cy, cx = rng.uniform(0, H), rng.uniform(0, W)
        ry, rx = rng.uniform(4, H / 3), rng.uniform(4, W / 3)
        photo[ellipse(H, W, cy, cx, ry, rx)] = rng.integers(0, 256, 3)
        shape = ellipse(h, w, (cy + rng.uniform(-3, 3)) * h / H, (cx + rng.uniform(-3, 3)) * w / W, ry * h / H, rx * w / W)
        raw[shape] = np.asarray(POOL_RGB[k]) + rng.integers(-20, 21, size=(int(shape.sum()), 3))
    wrong = rng.random((h, w)) < 0.02
    raw[wrong] = rng.integers(0, 256, size=(int(wrong.sum()), 3))
    photo = np.clip(photo + rng.normal(0, rng.uniform(2, 20), photo.shape), 0, 255).astype(np.uint8)
    raw = np.clip(raw, 0, 255).astype(np.uint8)
    ties = int(snap_ties(raw).sum())
    while not keep_ties and (tied := snap_ties(raw)).any():
        raw[tied, 0] = np.where(raw[tied, 0] < 255, raw[tied, 0] + 1, raw[tied, 0] - 1)
    return photo, raw, int(rng.integers(0, 2**31)), ties


def write_sweep(out: Path, count: int, keep_ties=False):
    rng = np.random.default_rng(7)
    tensors, cases = {}, []
    for i in range(count):
        photo, raw, seed, ties = sweep_case(rng, keep_ties)
        H, W = photo.shape[:2]
        _, _, final = postprocess(raw, photo, (W, H), seed)
        tensors[f"case{i}_photo"], tensors[f"case{i}_raw"] = photo, raw
        tensors[f"case{i}_final"] = stack(final, H, W)
        cases.append({"width": W, "height": H, "generationWidth": raw.shape[1], "generationHeight": raw.shape[0], "seed": seed,
                      "instances": len(final), "snapTiePixels": ties, "tiesKept": keep_ties})
    out.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(out / "reference.safetensors"))
    (out / "meta.json").write_text(json.dumps({"ovbCommit": COMMIT, "cases": cases, "versions": versions()}, indent=1))
    print("wrote", out, count, "cases,", sum(c["instances"] for c in cases), "instances,",
          sum(c["snapTiePixels"] for c in cases), "generated pixels exactly between two snap targets", "(kept)" if keep_ties else "(nudged)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--large")
    parser.add_argument("--sweep")
    parser.add_argument("--sweep-count", type=int, default=40)
    parser.add_argument("--sweep-keep-ties", action="store_true",
                        help="Leave pixels exactly between two snap targets in place (cKDTree then picks one of the two).")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.out:
        write_small(Path(args.out))
    if args.large:
        time_large(Path(args.large), args.runs)
    if args.sweep:
        write_sweep(Path(args.sweep), args.sweep_count, args.sweep_keep_ties)


if __name__ == "__main__":
    main()
