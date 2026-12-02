"""Per-class mask pixels of OVB segmentation runs side by side, next to the ground truth where there is one.

usage:
  python -I mask_pixels.py DATA PRED_DIR [PRED_DIR ...]

DATA holds sample40.json (for the class order) and gt/. Each PRED_DIR holds <stem>/**/frame_NNNN.png, frame_0001 = classes[0], as
the CLI writes them. Every stem that has a folder in any PRED_DIR gets one line per class: the ground-truth pixels (a dash when
gt/<stem>.png does not exist, so an image outside the sample still prints) and the mask pixels of each PRED_DIR, in the order given.
Mask pixels are read the way eval_coco_sample.py and blank_rule.py read them (above 127, resized to the ground truth with NEAREST).
Compares runs that differ in one setting, such as the text encoder build."""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image


def mask_pixels(pred_dir, stem, index, size):
    """Pixels above 127 in the class's mask; None when it is missing, -1 when more than one run folder holds one."""
    hits = sorted(glob.glob(os.path.join(pred_dir, stem, '**', f'frame_{index + 1:04d}.png'), recursive=True))
    if not hits:
        return None
    if len(hits) != 1:
        return -1
    m = Image.open(hits[0]).convert('L')
    if size is not None and m.size != size:
        m = m.resize(size, Image.NEAREST)
    return int((np.asarray(m) > 127).sum())


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    data, preds = argv[1], argv[2:]
    with open(os.path.join(data, 'sample40.json')) as f:
        classes = json.load(f)['classes']
    stems = sorted({name for p in preds if os.path.isdir(p) for name in os.listdir(p) if os.path.isdir(os.path.join(p, name))})
    print('stem\tclass\tgt_px\t' + '\t'.join(os.path.basename(os.path.normpath(p)) for p in preds))
    for stem in stems:
        gt_path = os.path.join(data, 'gt', f'{stem}.png')
        gt = np.asarray(Image.open(gt_path), np.uint8) if os.path.isfile(gt_path) else None
        size = None if gt is None else (gt.shape[1], gt.shape[0])
        for c, name in enumerate(classes):
            gt_px = '-' if gt is None else str(int((gt == c).sum()))
            cells = []
            for p in preds:
                px = mask_pixels(p, stem, c, size)
                cells.append('missing' if px is None else 'ambiguous' if px < 0 else str(px))
            print(f'{stem}\t{name}\t{gt_px}\t' + '\t'.join(cells))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
