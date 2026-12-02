"""CPU tests for the OVB segmentation harness: the eval script's path arguments and metric, and the API request builder.

Run from the repo root: python tools/ovb/test_ovb_harness.py   (needs numpy and Pillow; no GPU, no weights)."""
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import api_segment  # noqa: E402
import build_coco_sample  # noqa: E402
import step_times  # noqa: E402

EVAL = os.path.join(HERE, 'eval_coco_sample.py')
CLASSES = ['person', 'car', 'bus', 'bicycle', 'dog']
# GT on a 2x2 image: 0 = person, 1 = car, 5 = background, 255 = ignore.
GT = np.array([[0, 1], [5, 255]], np.uint8)


def write_mask(path, plane):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(plane.astype(np.uint8), mode='L').save(path)


def class_masks(labels):
    """One 0/255 mask per class, in class order, from a label map (255 = none): frame_0001 is classes[0]."""
    return [np.where(labels == c, 255, 0) for c in range(len(CLASSES))]


class EvalHarnessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='ovb-eval-test-')
        self.data = os.path.join(self.tmp, 'data')
        self.gt_dir = os.path.join(self.data, 'gt')
        os.makedirs(self.gt_dir)
        self.ids = [1, 2]
        self.names = ['000000000001.jpg', '000000000002.jpg']
        with open(os.path.join(self.data, 'sample40.json'), 'w') as f:
            json.dump({'classes': CLASSES, 'image_ids': self.ids, 'file_names': self.names}, f)
        for iid in self.ids:
            Image.fromarray(GT, mode='L').save(os.path.join(self.gt_dir, f'{iid:012d}.png'))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_eval(self, predictions):
        """predictions: {stem: label map}. Writes frame_NNNN masks under a PRED dir, runs the script, returns its summary."""
        pred_dir = os.path.join(self.tmp, 'pred-run')
        for stem, labels in predictions.items():
            for i, plane in enumerate(class_masks(labels)):
                write_mask(os.path.join(pred_dir, stem, 'person-car-bus-bicycle-dog', f'frame_{i + 1:04d}.png'), plane)
        out = os.path.join(self.tmp, 'metrics.json')
        proc = subprocess.run([sys.executable, '-I', EVAL, self.data, pred_dir, out],
                              capture_output=True, text=True, check=True)
        with open(out) as f:
            report = json.load(f)
        self.assertIn('mIoU_5_objects', proc.stdout)
        return report['summary'], report

    def test_perfect_prediction_scores_one_and_absent_classes_are_none(self):
        perfect = np.where(GT == 0, 0, np.where(GT == 1, 1, 5))
        summary, _ = self.run_eval({'000000000001': perfect, '000000000002': perfect})
        self.assertAlmostEqual(summary['mIoU_5_objects'], 1.0)
        self.assertAlmostEqual(summary['pixel_accuracy'], 1.0)
        # bus, bicycle and dog are absent from both GT and prediction: no union, so no IoU.
        for c in ['bus', 'bicycle', 'dog']:
            self.assertIsNone(summary['iou'][c])

    def test_one_false_person_pixel_gives_the_hand_computed_mean(self):
        perfect = np.where(GT == 0, 0, np.where(GT == 1, 1, 5))
        wrong = perfect.copy()
        wrong[1, 0] = 0   # background painted as person, in image 1 only
        summary, _ = self.run_eval({'000000000001': wrong, '000000000002': perfect})
        # person: tp 2, fp 1, fn 0 -> 2/3; car: 1.0. mIoU over the two objects = 5/6.
        self.assertAlmostEqual(summary['iou']['person'], 2 / 3)
        self.assertAlmostEqual(summary['mIoU_5_objects'], 5 / 6)
        # 5 of 6 scored pixels correct (the ignore pixel is not scored).
        self.assertAlmostEqual(summary['pixel_accuracy'], 5 / 6)

    def test_a_prediction_folder_with_the_wrong_mask_count_fails(self):
        pred_dir = os.path.join(self.tmp, 'short')
        for i in range(3):
            write_mask(os.path.join(pred_dir, '000000000001', f'frame_{i + 1:04d}.png'), np.zeros((2, 2)))
        proc = subprocess.run([sys.executable, '-I', EVAL, self.data, pred_dir, os.path.join(self.tmp, 'x.json')],
                              capture_output=True, text=True)
        self.assertNotEqual(proc.returncode, 0)


class BlankRuleTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='ovb-blank-test-')
        self.data = os.path.join(self.tmp, 'data')
        os.makedirs(os.path.join(self.data, 'gt'))
        with open(os.path.join(self.data, 'sample40.json'), 'w') as f:
            json.dump({'classes': CLASSES, 'image_ids': [1], 'file_names': ['000000000001.jpg']}, f)
        Image.fromarray(GT, mode='L').save(os.path.join(self.data, 'gt', '000000000001.png'))
        self.pred = os.path.join(self.tmp, 'pred')

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, labels):
        for i, plane in enumerate(class_masks(labels)):
            write_mask(os.path.join(self.pred, '000000000001', 'run', f'frame_{i + 1:04d}.png'), plane)

    def run_check(self):
        proc = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'blank_rule.py'), 'check', self.data, self.pred],
                              capture_output=True, text=True)
        return proc.returncode, proc.stdout

    def test_present_lists_only_the_classes_with_gt_pixels(self):
        proc = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'blank_rule.py'), 'present', self.data],
                              capture_output=True, text=True, check=True)
        self.assertEqual(proc.stdout.strip(), '000000000001\tperson,car')

    def test_visible_targets_painted_and_absent_classes_blank_pass(self):
        labels = np.where(GT == 0, 0, np.where(GT == 1, 1, 5))
        self.write(labels)
        code, out = self.run_check()
        self.assertEqual(code, 0, out)

    def test_a_blank_mask_on_a_visible_target_fails(self):
        labels = np.where(GT == 0, 0, 5)   # car not painted although car has GT pixels
        self.write(labels)
        code, out = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn('FAIL (blank on a visible target)', out)

    def test_only_present_skips_stems_without_a_folder(self):
        # two images in the sample, but only image 1 has a prediction folder
        with open(os.path.join(self.data, 'sample40.json'), 'w') as f:
            json.dump({'classes': CLASSES, 'image_ids': [1, 2], 'file_names': ['000000000001.jpg', '000000000002.jpg']}, f)
        Image.fromarray(GT, mode='L').save(os.path.join(self.data, 'gt', '000000000002.png'))
        labels = np.where(GT == 0, 0, np.where(GT == 1, 1, 5))
        self.write(labels)
        proc = subprocess.run([sys.executable, '-I', os.path.join(HERE, 'blank_rule.py'), 'check', self.data, self.pred,
                               '--only-present'], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertNotIn('000000000002', proc.stdout)
        # without the flag the folderless image must fail as missing
        code, out = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn('000000000002', out)
        self.assertIn('FAIL (mask missing)', out)
        # the same folder with a second run folder for one class: that class must fail, not pick one of the two
        write_mask(os.path.join(self.pred, '000000000001', 'run2', 'frame_0001.png'), np.zeros((2, 2)))
        code, out = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn('FAIL (more than one run folder)', out)

    def test_without_the_flag_a_missing_image_fails(self):
        os.makedirs(self.pred)
        code, out = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn('FAIL (mask missing)', out)


class ApiPostTest(unittest.TestCase):
    def test_an_http_error_is_returned_with_its_status_and_body(self):
        import http.server
        import threading

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers['Content-Length']))
                payload = b'{"error":"No checkpoint found for model"}'
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        server = http.server.HTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_address[1]}{api_segment.ROUTE}'
            status, result, text = api_segment.post(url, {'model': 'x', 'request': {}})
        finally:
            server.shutdown()
            server.server_close()
        self.assertEqual(status, 400)
        self.assertIsNone(result)
        self.assertIn('No checkpoint found', text)


class ApiRequestTest(unittest.TestCase):
    def test_body_carries_the_photo_as_raw_rgb_and_the_class_list(self):
        tmp = tempfile.mkdtemp(prefix='ovb-api-test-')
        try:
            photo = os.path.join(tmp, 'photo.png')
            pixels = np.arange(4 * 3 * 3, dtype=np.uint8).reshape(3, 4, 3)   # height 3, width 4
            Image.fromarray(pixels, mode='RGB').save(photo)
            body = api_segment.build_body(photo, 'open-vision-banana-9b', ['person', 'car'])
            request = body['request']
            self.assertEqual(body['model'], 'open-vision-banana-9b')
            self.assertEqual(request['mode'], 'Segment')
            self.assertEqual(request['prompt'], 'person,car')
            self.assertEqual((request['image']['width'], request['image']['height']), (4, 3))
            self.assertEqual(base64.b64decode(request['image']['rgb']), pixels.tobytes())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class BuildCocoSampleTest(unittest.TestCase):
    """A 8x6 synthetic annotation file. pycocotools fills the pixels whose centres lie inside the polygon, so the
    polygon [x0,y0, x1+1,y0, x1+1,y1+1, x0,y1+1] covers pixels x0..x1 and y0..y1 inclusive; rect() takes those pixels."""
    CATS = [{'id': 1, 'name': 'person'}, {'id': 3, 'name': 'car'}, {'id': 6, 'name': 'bus'},
            {'id': 2, 'name': 'bicycle'}, {'id': 18, 'name': 'dog'}, {'id': 17, 'name': 'cat'}]
    IDS = [1, 3, 6, 2, 18]

    @staticmethod
    def rect(x0, y0, x1, y1):
        return [[x0, y0, x1 + 1, y0, x1 + 1, y1 + 1, x0, y1 + 1]]

    def ann(self, cat, seg, crowd=0):
        return {'category_id': cat, 'segmentation': seg, 'iscrowd': crowd}

    def label(self, anns, **kw):
        return build_coco_sample.build_gt(anns, 6, 8, self.IDS, **kw)

    def test_class_order_and_background(self):
        lab = self.label([self.ann(1, self.rect(0, 0, 1, 1)), self.ann(18, self.rect(6, 4, 7, 5))])
        self.assertEqual(lab.dtype, np.uint8)
        self.assertEqual(lab.shape, (6, 8))
        self.assertTrue((lab[0:2, 0:2] == 0).all())          # person = class 0
        self.assertTrue((lab[4:6, 6:8] == 4).all())          # dog = class 4
        self.assertEqual(int((lab == 5).sum()), 48 - 8)      # everything else is background
        self.assertEqual(lab[2, 3], 5)

    def test_listed_class_beats_ignore_and_later_annotation_wins(self):
        anns = [self.ann(1, self.rect(0, 0, 3, 2)),          # person, 4x3
                self.ann(3, self.rect(2, 1, 5, 3)),          # car overlaps the person on x2..3, y1..2: later wins
                self.ann(17, self.rect(4, 3, 7, 5)),         # cat (unlisted) -> 255
                self.ann(18, self.rect(6, 4, 7, 5))]         # dog on top of the cat's corner
        lab = self.label(anns)
        self.assertTrue((lab[1:3, 2:4] == 1).all())          # overlap is the car
        self.assertEqual(lab[0, 0], 0)
        self.assertEqual(lab[0, 3], 0)
        self.assertTrue((lab[4:6, 6:8] == 4).all())          # dog over cat
        self.assertEqual(lab[4, 4], 255)                     # cat alone is ignore
        self.assertEqual(lab[5, 5], 255)
        self.assertEqual(lab[3, 4], 1)                       # the car box x2..5, y1..3 takes two cat pixels
        self.assertEqual(lab[3, 5], 1)
        self.assertEqual(int((lab == 255).sum()), 12 - 4 - 2)  # cat 4x3 minus the dog's 2x2 and the car's 2

    def test_crowd_is_skipped_and_flag_marks_ignore(self):
        crowd = self.ann(1, self.rect(0, 0, 3, 3), crowd=1)
        lab = self.label([crowd])
        self.assertTrue((lab == 5).all())                    # recorded protocol: a crowd paints nothing
        flagged = self.label([crowd], ignore_crowd_regions=True)
        self.assertEqual(int((flagged == 255).sum()), 16)
        self.assertEqual(int((flagged == 5).sum()), 48 - 16)
        # an unlisted crowd is skipped under both settings
        cat_crowd = self.ann(17, self.rect(0, 0, 3, 3), crowd=1)
        self.assertTrue((self.label([cat_crowd], ignore_crowd_regions=True) == 5).all())

    def test_no_annotations_is_all_background(self):
        self.assertTrue((self.label([]) == 5).all())

    def test_multi_ring_polygon_and_rle_rejected(self):
        two = self.rect(0, 0, 1, 1) + self.rect(5, 3, 6, 4)
        lab = self.label([self.ann(2, two)])
        self.assertEqual(int((lab == 3).sum()), 8)           # bicycle = class 3, two 2x2 rings
        with self.assertRaises(ValueError):
            self.label([self.ann(2, {'counts': [1, 2], 'size': [6, 8]})])

    def test_build_writes_the_layout_and_sums(self):
        tmp = tempfile.mkdtemp(prefix='ovb-build-test-')
        try:
            ann_path = os.path.join(tmp, 'instances.json')
            coco = {'categories': self.CATS,
                    'images': [{'id': 7, 'file_name': '000000000007.jpg', 'width': 8, 'height': 6}],
                    'annotations': [dict(self.ann(1, self.rect(0, 0, 1, 1)), image_id=7, id=1),
                                    dict(self.ann(17, self.rect(6, 4, 7, 5)), image_id=7, id=2)]}
            with open(ann_path, 'w') as f:
                json.dump(coco, f)
            sample_path = os.path.join(tmp, 'sample.json')
            with open(sample_path, 'w') as f:
                json.dump({'classes': CLASSES, 'image_ids': [7], 'file_names': ['000000000007.jpg']}, f)
            jpgs = os.path.join(tmp, 'jpg')
            os.makedirs(jpgs)
            Image.new('L', (8, 6), 90).save(os.path.join(jpgs, '000000000007.jpg'))   # grey jpg -> RGB png
            out = os.path.join(tmp, 'data')
            self.assertEqual(build_coco_sample.build(ann_path, sample_path, out, jpgs), 3)
            gt = np.asarray(Image.open(os.path.join(out, 'gt', '000000000007.png')))
            self.assertEqual(gt.shape, (6, 8))
            self.assertEqual(int((gt == 0).sum()), 4)
            self.assertEqual(int((gt == 255).sum()), 4)
            with Image.open(os.path.join(out, 'images_png', '000000000007.png')) as png:
                self.assertEqual((png.mode, png.size), ('RGB', (8, 6)))
            with open(os.path.join(out, 'sample40.json')) as f:
                self.assertEqual(json.load(f)['image_ids'], [7])
            with open(os.path.join(out, 'SHA256SUMS.txt')) as f:
                lines = f.read().splitlines()
            self.assertEqual([l.split(' *')[1] for l in lines],
                             ['sample40.json', 'gt/000000000007.png', 'images_png/000000000007.png'])
            for line in lines:
                digest, path = line.split(' *')
                self.assertEqual(digest, build_coco_sample.sha256_of(os.path.join(out, path)))
            # the pixel list covers the PNGs only and survives a re-encode of the same pixels
            with open(os.path.join(out, 'PIXEL_SHA256.txt')) as f:
                plines = f.read().splitlines()
            self.assertEqual([l.split(' *')[1] for l in plines], ['gt/000000000007.png', 'images_png/000000000007.png'])
            gt_path = os.path.join(out, 'gt', '000000000007.png')
            before = build_coco_sample.pixel_sha256(gt_path)
            self.assertEqual(plines[0].split(' *')[0], before)
            Image.fromarray(gt, mode='L').save(gt_path, compress_level=0)
            self.assertNotEqual(build_coco_sample.sha256_of(gt_path), lines[1].split(' *')[0])
            self.assertEqual(build_coco_sample.pixel_sha256(gt_path), before)
            changed = gt.copy()
            changed[0, 0] = 5 if changed[0, 0] != 5 else 0
            Image.fromarray(changed, mode='L').save(gt_path)
            self.assertNotEqual(build_coco_sample.pixel_sha256(gt_path), before)
            Image.fromarray(gt, mode='L').save(gt_path)
            # the eval script accepts the layout: a perfect prediction scores 1.0 on the classes present
            pred = os.path.join(tmp, 'pred')
            for i, plane in enumerate(class_masks(gt)):
                write_mask(os.path.join(pred, '000000000007', 'run', f'frame_{i + 1:04d}.png'), plane)
            proc = subprocess.run([sys.executable, '-I', EVAL, out, pred, os.path.join(tmp, 'm.json')],
                                  capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(proc.stdout)['iou']['person'], 1.0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class StepTimesTest(unittest.TestCase):
    LOG = ('\x1b[90m[dbg]\x1b[0m Flux2 step 1/3 done in 2000ms\n'
           'Flux2 step 2/3 done in 1000ms\n'
           'noise unrelated 5ms\n'
           'Flux2 step 3/3 done in 3000ms\n'
           'Flux2 complete in 7500ms (seed=0)\n')

    def test_per_step_mean_and_complete_time(self):
        r = step_times.parse(self.LOG)
        self.assertEqual(r['steps'], 3)
        self.assertAlmostEqual(r['denoise_s'], 6.0)
        self.assertAlmostEqual(r['s_per_step'], 2.0)
        self.assertEqual(r['complete_ms'], 7500)

    def test_a_log_without_timing_lines_reports_zero_steps(self):
        r = step_times.parse('masks 5\n')
        self.assertEqual((r['steps'], r['s_per_step'], r['complete_ms']), (0, 0.0, None))

    def test_a_repeated_step_keeps_its_last_time(self):
        r = step_times.parse('X step 1/2 done in 9000ms\nX step 1/2 done in 1000ms\nX step 2/2 done in 3000ms\n')
        self.assertEqual(r['steps'], 2)
        self.assertAlmostEqual(r['denoise_s'], 4.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
