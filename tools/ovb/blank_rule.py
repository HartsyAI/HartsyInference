"""The blank-mask rule for OVB segmentation (docs/Checklists/OVB9B_COMPLETION_SPEC.md, task a).

usage:
  python -I blank_rule.py present DATA              stem<TAB>classes that have GT pixels in that image, in class order (to pick images)
  python -I blank_rule.py check DATA PRED_DIR [--only-present]
                                                    one line per image and class; exit 1 if any class fails.
                                                    --only-present checks only the stems that have a folder in PRED_DIR

DATA holds sample40.json and gt/ (as eval_coco_sample.py). PRED_DIR holds <stem>/**/frame_NNNN.png, frame_0001 = classes[0].
Rule: a class with GT pixels must have a non-empty mask (at least one pixel above 127). A class with no GT pixels must have an
empty mask (no pixel above 127). Anything else fails. Mask pixels are read the way eval_coco_sample.py reads them."""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image


def load_sample(data):
    with open(os.path.join(data, 'sample40.json')) as f:
        return json.load(f)


def gt_map(data, iid):
    return np.asarray(Image.open(os.path.join(data, 'gt', f'{iid:012d}.png')), np.uint8)


def mask_pixels(pred_dir, stem, index, shape):
    """Count of pixels above 127 in the class's mask, or None when the mask is missing."""
    hits = sorted(glob.glob(os.path.join(pred_dir, stem, '**', f'frame_{index + 1:04d}.png'), recursive=True))
    if not hits:
        return None
    if len(hits) != 1:
        return -1   # a rerun left a second run folder; the check must not pick one of them
    m = Image.open(hits[0]).convert('L')
    if m.size != (shape[1], shape[0]):
        m = m.resize((shape[1], shape[0]), Image.NEAREST)
    return int((np.asarray(m) > 127).sum())


def present(data):
    s = load_sample(data)
    classes = s['classes']
    for iid, fn in zip(s['image_ids'], s['file_names']):
        gt = gt_map(data, iid)
        found = [classes[c] for c in range(len(classes)) if (gt == c).any()]
        print(f'{fn[:-4]}\t{",".join(found)}')


def check(data, pred_dir, only_present=False):
    s = load_sample(data)
    classes = s['classes']
    failed = False
    for iid, fn in zip(s['image_ids'], s['file_names']):
        stem = fn[:-4]
        if only_present and not os.path.isdir(os.path.join(pred_dir, stem)):
            continue   # a rerun folder with only some images: the others are not part of this check
        gt = gt_map(data, iid)
        for c, name in enumerate(classes):
            gt_px = int((gt == c).sum())
            pred_px = mask_pixels(pred_dir, stem, c, gt.shape)
            if pred_px is None:
                verdict = 'FAIL (mask missing)'
            elif pred_px < 0:
                verdict = 'FAIL (more than one run folder)'
            elif gt_px > 0:
                verdict = 'PASS' if pred_px > 0 else 'FAIL (blank on a visible target)'
            else:
                verdict = 'PASS' if pred_px == 0 else 'FAIL (paints an absent class)'
            failed = failed or verdict.startswith('FAIL')
            print(f'{stem}\t{name}\tgt_px={gt_px}\tpred_px={pred_px}\t{verdict}')
    return 1 if failed else 0


def main(argv):
    if len(argv) >= 3 and argv[1] == 'present':
        present(argv[2])
        return 0
    if len(argv) >= 4 and argv[1] == 'check':
        only = '--only-present' in argv
        args = [a for a in argv if a != '--only-present']
        return check(args[2], args[3], only_present=only)
    print(__doc__)
    return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
