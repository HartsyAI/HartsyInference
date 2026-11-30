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


if __name__ == '__main__':
    unittest.main(verbosity=2)
