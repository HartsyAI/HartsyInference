"""Builds the OVB segmentation data layout from public COCO val2017 files.

usage:
  python -I build_coco_sample.py --annotations instances_val2017.json --out DATA [--sample coco_val2017_sample40.json]
                                 [--images-dir DIR | --download] [--ignore-crowd-regions]

Writes under DATA, the layout eval_coco_sample.py, blank_rule.py and run_segment_sample.sh read:
  sample40.json        a copy of the sample list (classes, image_ids, file_names)
  gt/<id:012d>.png     mode L label map: 0..4 = the classes in sample order, 5 = background, 255 = ignore
  images_png/<stem>.png  the photo as RGB PNG (decoded from images-dir/<stem>.jpg; --download fetches missing jpgs first)
  SHA256SUMS.txt       sha256sum of sample40.json and every file in gt/ and images_png/ (sorted, `hash *path`)
  PIXEL_SHA256.txt     the same list for the PNGs only, hashing the decoded pixels (see pixel_sha256), since PNG bytes differ across Pillow builds

GT protocol (docs/Checklists/MODEL_STATUS_IMAGE.md, Open Vision Banana): classes person, car, bus, bicycle, dog.
  - Instance polygons are filled; the object classes are the COCO categories of the same names.
  - Annotations with iscrowd=1 are skipped: nothing is painted for them (their pixels stay background).
    --ignore-crowd-regions is NOT the recorded protocol; it paints crowd regions of listed classes as 255 (a diagnostic).
  - COCO things that are not in the class list are painted 255 (ignore), first.
  - Listed classes are painted over them, in annotation file order, so a later annotation wins an overlap.
  - Every other pixel is background (5).
Polygons are rasterised with pycocotools (frPyObjects + merge + decode), the COCO reference rasteriser. Pinned: pycocotools==2.0.11
(pip install pycocotools==2.0.11). The recorded all-background baseline (0.128) is matched by it (0.1276) and not by PIL's
ImageDraw.polygon (0.1270), so PIL is not used on the GT path."""
import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.request

import numpy as np
from PIL import Image

try:
    from pycocotools import mask as mask_utils
except ImportError:
    raise SystemExit('pycocotools is required: pip install pycocotools==2.0.11')
PYCOCOTOOLS_PINNED = '2.0.11'

IGNORE = 255
IMAGE_URL = 'http://images.cocodataset.org/val2017/{}'


def rasterise(segmentation, height, width):
    """Boolean HxW mask of a COCO polygon list (several rings are merged, as COCO does). RLE is rejected."""
    if not isinstance(segmentation, list):
        raise ValueError('RLE segmentation: only polygons are supported')
    rles = mask_utils.frPyObjects(segmentation, height, width)
    return mask_utils.decode(mask_utils.merge(rles)).astype(bool)


def build_gt(annotations, height, width, class_ids, ignore_crowd_regions=False):
    """Label map for one image. annotations: the COCO annotation dicts of that image, in file order.
    class_ids: COCO category ids in class order (label = index). Categories outside it are ignore (255)."""
    background = len(class_ids)
    label = np.full((height, width), background, np.uint8)
    index = {cid: i for i, cid in enumerate(class_ids)}
    for ann in annotations:                      # unlisted things first, so listed classes win
        if ann['category_id'] in index or ann.get('iscrowd', 0):
            continue
        label[rasterise(ann['segmentation'], height, width)] = IGNORE
    for ann in annotations:
        if ann['category_id'] not in index:
            continue
        if ann.get('iscrowd', 0):
            if ignore_crowd_regions and isinstance(ann['segmentation'], list):
                label[rasterise(ann['segmentation'], height, width)] = IGNORE
            continue
        label[rasterise(ann['segmentation'], height, width)] = index[ann['category_id']]
    return label


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def pixel_sha256(path):
    """sha256 of the decoded image: `<mode> <W>x<H>\n` then the raw pixel bytes. Stable across Pillow/zlib builds, unlike the PNG bytes."""
    with Image.open(path) as im:
        h = hashlib.sha256((f'{im.mode} {im.size[0]}x{im.size[1]}' + chr(10)).encode())
        h.update(im.tobytes())
    return h.hexdigest()


def write_sums(out):
    paths = ['sample40.json']
    for sub in ('gt', 'images_png'):
        paths += [f'{sub}/{n}' for n in sorted(os.listdir(os.path.join(out, sub)))]
    with open(os.path.join(out, 'SHA256SUMS.txt'), 'w', newline='\n') as f:
        for p in paths:
            f.write(f'{sha256_of(os.path.join(out, p))} *{p}\n')
    with open(os.path.join(out, 'PIXEL_SHA256.txt'), 'w', newline='\n') as f:
        for p in paths[1:]:
            f.write(f'{pixel_sha256(os.path.join(out, p))} *{p}\n')
    return len(paths)


def build(annotations_path, sample_path, out, images_dir, download=False, ignore_crowd_regions=False):
    import pycocotools
    if getattr(pycocotools, '__version__', PYCOCOTOOLS_PINNED) != PYCOCOTOOLS_PINNED:
        print(f'warning: pycocotools {pycocotools.__version__}, the script pins {PYCOCOTOOLS_PINNED}', file=sys.stderr)
    with open(sample_path) as f:
        sample = json.load(f)
    with open(annotations_path) as f:
        coco = json.load(f)
    classes = sample['classes']
    by_name = {c['name']: c['id'] for c in coco['categories']}
    missing = [c for c in classes if c not in by_name]
    if missing:
        raise SystemExit(f'classes not in the COCO categories: {missing}')
    class_ids = [by_name[c] for c in classes]
    images = {im['id']: im for im in coco['images']}
    per_image = {}
    for ann in coco['annotations']:
        per_image.setdefault(ann['image_id'], []).append(ann)
    os.makedirs(os.path.join(out, 'gt'), exist_ok=True)
    os.makedirs(os.path.join(out, 'images_png'), exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)
    for iid, fn in zip(sample['image_ids'], sample['file_names']):
        info = images[iid]
        if info['file_name'] != fn:
            raise SystemExit(f'{iid}: sample says {fn}, annotations say {info["file_name"]}')
        jpg = os.path.join(images_dir, fn)
        if not os.path.exists(jpg):
            if not download:
                raise SystemExit(f'missing {jpg} (pass --download to fetch it from images.cocodataset.org)')
            with urllib.request.urlopen(IMAGE_URL.format(fn)) as r, open(jpg + '.part', 'wb') as w:
                shutil.copyfileobj(r, w)
            os.replace(jpg + '.part', jpg)
        photo = Image.open(jpg).convert('RGB')
        if photo.size != (info['width'], info['height']):
            raise SystemExit(f'{fn}: image is {photo.size}, annotations say {(info["width"], info["height"])}')
        photo.save(os.path.join(out, 'images_png', fn[:-4] + '.png'))
        label = build_gt(per_image.get(iid, []), info['height'], info['width'], class_ids,
                         ignore_crowd_regions=ignore_crowd_regions)
        Image.fromarray(label, mode='L').save(os.path.join(out, 'gt', f'{iid:012d}.png'))
    shutil.copyfile(sample_path, os.path.join(out, 'sample40.json'))
    return write_sums(out)


def main(argv):
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--annotations', required=True, help='instances_val2017.json')
    ap.add_argument('--sample', default=os.path.join(here, 'coco_val2017_sample40.json'))
    ap.add_argument('--out', required=True, help='the DATA folder to write')
    ap.add_argument('--images-dir', help='folder with the val2017 jpgs (default OUT/jpg)')
    ap.add_argument('--download', action='store_true', help='fetch missing jpgs from images.cocodataset.org')
    ap.add_argument('--ignore-crowd-regions', action='store_true', help='diagnostic: paint crowd regions as ignore')
    a = ap.parse_args(argv[1:])
    n = build(a.annotations, a.sample, a.out, a.images_dir or os.path.join(a.out, 'jpg'),
              a.download, a.ignore_crowd_regions)
    print(f'wrote {a.out}: {n} files hashed in SHA256SUMS.txt')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
