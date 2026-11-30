"""Segment one photo through the HTTP API (POST /v1/native/vision) and write the masks, for the OVB server path.

usage: python -I api_segment.py --url http://HOST:PORT --image PHOTO --classes "person,car" --out DIR [--model ID] [--dry-run]

Writes DIR/request.json (the body with the pixel bytes left out). Unless --dry-run, posts the body and writes DIR/response.json and
DIR/mask_NN.png, one per class in class order (mask_01 = the first class), the same order the CLI writes frame_0001 for. Stdlib and
Pillow only."""
import argparse
import base64
import io
import json
import os
import urllib.request

from PIL import Image

ROUTE = '/v1/native/vision'


def build_body(image_path, model, classes):
    """The request body for one Segment call: the photo as raw RGB bytes, base64, with the classes as the comma-separated prompt."""
    rgb = Image.open(image_path).convert('RGB')
    width, height = rgb.size
    image = {'rgb': base64.b64encode(rgb.tobytes()).decode('ascii'), 'width': width, 'height': height}
    return {'model': model, 'request': {'image': image, 'mode': 'Segment', 'prompt': ','.join(classes)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True, help='server origin, e.g. http://127.0.0.1:PORT (no path)')
    ap.add_argument('--image', required=True)
    ap.add_argument('--classes', required=True, help='comma-separated class names')
    ap.add_argument('--out', required=True)
    ap.add_argument('--model', default='open-vision-banana-9b')
    ap.add_argument('--dry-run', action='store_true', help='write request.json only; do not post')
    args = ap.parse_args()
    classes = [c.strip() for c in args.classes.split(',') if c.strip()]
    body = build_body(args.image, args.model, classes)
    os.makedirs(args.out, exist_ok=True)
    shown = json.loads(json.dumps(body))
    shown['request']['image']['rgb'] = f"<{len(body['request']['image']['rgb'])} base64 chars>"
    with open(os.path.join(args.out, 'request.json'), 'w', encoding='utf-8') as f:
        json.dump(shown, f, indent=1)
    if args.dry_run:
        print('dry run: wrote request.json only')
        return
    req = urllib.request.Request(args.url.rstrip('/') + ROUTE, data=json.dumps(body).encode('utf-8'),
                                 headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req, timeout=3600) as resp:
        status = resp.status
        result = json.loads(resp.read().decode('utf-8'))
    with open(os.path.join(args.out, 'response.json'), 'w', encoding='utf-8') as f:
        json.dump({'status': status, 'mask_count': len(result.get('masks') or [])}, f, indent=1)
    masks = result.get('masks') or []
    for i, png_b64 in enumerate(masks):
        with open(os.path.join(args.out, f'mask_{i + 1:02d}.png'), 'wb') as f:
            f.write(base64.b64decode(png_b64))
    print(f'status {status}: {len(masks)} mask(s) for {len(classes)} class(es) -> {args.out}')


if __name__ == '__main__':
    main()
