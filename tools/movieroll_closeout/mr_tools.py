"""MovieRoll close-out helpers. Python standard library only (no numpy, no Pillow). Subcommands:
  header FILE.safetensors...             dtype counts, tensor count and data bytes of each file
  diff DIR_A DIR_B                       per-frame mean and max absolute difference in 0..255 levels of the frame_NNNN.png pairs, and the clip totals
  jumps DIR [AFFECTED_FROM]              consecutive-frame mean absolute difference; MovieRoll chunk seams (frame 16k+1 to 16k+2); seams into
                                         frames >= AFFECTED_FROM are reported apart from the earlier ones, with their ratio
  latents A.safetensors B.safetensors [T]  relative RMS of B against A and max abs difference of the F32 tensor "latents" [1,C,T,H,W];
                                         with T, only the first T latent frames of each (clips of different lengths)
  darkscan [--from N] [--to M] DIR...    a port of tests/python-reference/movieroll_reference/dark_scan.py (its scipy branch), same columns
  cropsheet OUT.png SIZE FRAMES DIR...   one row per DIR: a SIZE x SIZE crop around the red ball of each listed frame (FRAMES like 61,65,69)
Frames are the frame_*.png files under a folder (searched recursively), keyed by the number at the end of the name."""
import array
import glob
import json
import math
import operator
import os
import re
import struct
import sys
import zlib

ERODE = 10


def frame_files(folder):
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, "**", "frame_*.png"), recursive=True)):
        match = re.search(r"(\d+)\.png$", os.path.basename(path))
        if match:
            out[int(match.group(1))] = path
    return out


def png_rgb(path):
    data = open(path, "rb").read()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG: " + path)
    pos, idat, width, height, channels = 8, [], 0, 0, 3
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or color not in (2, 6) or interlace != 0:
                raise ValueError("unsupported PNG (depth %d, colour %d, interlace %d): %s" % (depth, color, interlace, path))
            channels = 3 if color == 2 else 4
        elif kind == b"IDAT":
            idat.append(body)
        elif kind == b"IEND":
            break
        pos += 12 + length
    raw = zlib.decompress(b"".join(idat))
    stride = width * channels
    out = bytearray()
    prev = bytearray(stride)
    for row in range(height):
        start = row * (stride + 1)
        kind = raw[start]
        line = bytearray(raw[start + 1:start + 1 + stride])
        if kind == 1:
            for i in range(channels, stride):
                line[i] = (line[i] + line[i - channels]) & 255
        elif kind == 2:
            line = bytearray(map(lambda a, b: (a + b) & 255, line, prev))
        elif kind == 3:
            for i in range(stride):
                left = line[i - channels] if i >= channels else 0
                line[i] = (line[i] + ((left + prev[i]) >> 1)) & 255
        elif kind == 4:
            for i in range(stride):
                a = line[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        elif kind != 0:
            raise ValueError("bad PNG filter %d in %s" % (kind, path))
        prev = line
        if channels == 4:
            line = bytearray(line)
            del line[3::4]
        out += line
    return width, height, out


def write_png(path, width, height, rgb):
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    raw = bytearray()
    for row in range(height):
        raw.append(0)
        raw += rgb[row * width * 3:(row + 1) * width * 3]
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b""))


def mean_max_diff(a, b):
    if len(a) != len(b):
        raise ValueError("frame sizes differ")
    d = list(map(abs, map(operator.sub, a, b)))
    return sum(d) / len(d), max(d)


def cmd_header(paths):
    for path in paths:
        with open(path, "rb") as f:
            length = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(length))
        header.pop("__metadata__", None)
        counts, nbytes = {}, 0
        for entry in header.values():
            counts[entry["dtype"]] = counts.get(entry["dtype"], 0) + 1
            nbytes += entry["data_offsets"][1] - entry["data_offsets"][0]
        print("%s: %d tensors, %s, %.2f GB of data, file %.2f GB" % (path, len(header), ", ".join("%s %d" % kv for kv in sorted(counts.items())),
                                                                     nbytes / 1e9, os.path.getsize(path) / 1e9))


def cmd_diff(a_dir, b_dir):
    fa, fb = frame_files(a_dir), frame_files(b_dir)
    common = sorted(set(fa) & set(fb))
    print("frames %d and %d, %d in common" % (len(fa), len(fb), len(common)))
    if not common:
        sys.exit("no frames in common")
    total, peak, identical = 0.0, 0, 0
    for n in common:
        wa, ha, x = png_rgb(fa[n])
        wb, hb, y = png_rgb(fb[n])
        if (wa, ha) != (wb, hb):
            sys.exit("frame %d sizes differ: %dx%d and %dx%d" % (n, wa, ha, wb, hb))
        m, p = mean_max_diff(x, y)
        identical += x == y
        total += m
        peak = max(peak, p)
        print("frame %4d: mean abs %.4f levels, max abs %d%s" % (n, m, p, "  (identical)" if x == y else ""))
    print("CLIP: %d frames compared, %d byte-identical, mean of per-frame mean abs %.4f levels, max abs %d" % (len(common), identical, total / len(common), peak))


def cmd_jumps(folder, affected_from):
    files = frame_files(folder)
    numbers = sorted(files)
    previous, steps = None, {}
    for n in numbers:
        _, _, rgb = png_rgb(files[n])
        if previous is not None and n == previous[0] + 1:
            steps[previous[0]] = mean_max_diff(previous[1], rgb)[0]
        previous = (n, rgb)
    print("frames %d (%d to %d); consecutive pairs %d" % (len(numbers), numbers[0], numbers[-1], len(steps)))
    seams = {}
    k = 1
    while 16 * k + 2 <= numbers[-1]:
        start = 16 * k + 1
        if start in steps:
            inside = sorted(steps[i] for i in range(16 * k + 2, 16 * k + 17) if i in steps)
            median = inside[len(inside) // 2] if inside else float("nan")
            seams[k] = (steps[start], median)
            print("seam into chunk %2d (frames %d to %d): %.3f levels; median inside that chunk %.3f; ratio %.2f"
                  % (k, start, start + 1, steps[start], median, steps[start] / median if median else float("nan")))
        k += 1
    if affected_from:
        before = [v[0] for key, v in seams.items() if 16 * key + 2 < affected_from]
        after = [v[0] for key, v in seams.items() if 16 * key + 2 >= affected_from]
        if before and after:
            print("SEAMS: before frame %d max %.3f (median %.3f, %d seams); from frame %d on max %.3f (%d seams); ratio of maxima %.2f"
                  % (affected_from, max(before), sorted(before)[len(before) // 2], len(before), affected_from, max(after), len(after), max(after) / max(before)))
        pair = steps.get(affected_from - 1)
        if pair is not None:
            print("PAIR %d to %d: %.3f levels" % (affected_from - 1, affected_from, pair))


def read_f32(path, key):
    with open(path, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(length))
        entry = header[key]
        if entry["dtype"] != "F32":
            sys.exit("%s: %s is %s, not F32" % (path, key, entry["dtype"]))
        start, end = entry["data_offsets"]
        f.seek(8 + length + start)
        values = array.array("f")
        values.frombytes(f.read(end - start))
    if sys.byteorder != "little":
        values.byteswap()
    return entry["shape"], values


def cmd_latents(a_path, b_path, frames):
    sa, a = read_f32(a_path, "latents")
    sb, b = read_f32(b_path, "latents")
    if frames:
        # [1, C, T, H, W]: keep the first `frames` latent frames of each channel of both, so clips of different lengths compare on their common start.
        if len(sa) != 5 or len(sb) != 5 or sa[:2] != sb[:2] or sa[3:] != sb[3:] or frames > min(sa[2], sb[2]):
            sys.exit("cannot take %d leading frames of %s and %s" % (frames, sa, sb))
        plane = sa[3] * sa[4]
        a = array.array("f", b"".join(a[(c * sa[2]) * plane:(c * sa[2] + frames) * plane].tobytes() for c in range(sa[1])))
        b = array.array("f", b"".join(b[(c * sb[2]) * plane:(c * sb[2] + frames) * plane].tobytes() for c in range(sb[1])))
        sa = sb = [1, sa[1], frames, sa[3], sa[4]]
    if sa != sb:
        sys.exit("shapes differ: %s and %s" % (sa, sb))
    num = sum(map(lambda x, y: (y - x) * (y - x), a, b))
    den = sum(map(lambda x: x * x, a))
    peak = max(map(lambda x, y: abs(y - x), a, b))
    print("LATENTS shape %s: relative RMS of B against A %.4e, max abs %.4e, identical %s" % (sa, math.sqrt(num / den), peak, a == b))


def label_largest(mask, width, height, x0, x1, y0, y1):
    """4-connected components of mask (bytearray of 0/1) inside the box; returns (size of the largest, its pixel indices, count of components)."""
    seen = bytearray(len(mask))
    best, best_pixels, count = 0, [], 0
    for y in range(y0, y1 + 1):
        base = y * width
        for x in range(x0, x1 + 1):
            i = base + x
            if mask[i] and not seen[i]:
                count += 1
                seen[i] = 1
                stack, pixels = [i], []
                while stack:
                    j = stack.pop()
                    pixels.append(j)
                    jx = j % width
                    for k in (j - width, j + width):
                        if 0 <= k < len(mask) and mask[k] and not seen[k]:
                            seen[k] = 1
                            stack.append(k)
                    if jx > 0 and mask[j - 1] and not seen[j - 1]:
                        seen[j - 1] = 1
                        stack.append(j - 1)
                    if jx < width - 1 and mask[j + 1] and not seen[j + 1]:
                        seen[j + 1] = 1
                        stack.append(j + 1)
                if len(pixels) > best:
                    best, best_pixels = len(pixels), pixels
    return best, best_pixels, count


def red_mask(width, height, rgb):
    r, g, b = rgb[0::3], rgb[1::3], rgb[2::3]
    mask = bytearray(width * height)
    for i in range(width * height):
        ri, gi, bi = r[i], g[i], b[i]
        if ri > gi + 40 and ri > bi + 40 and -30 < gi - bi < 30:
            mask[i] = 1
    return mask


def ball_region(width, height, rgb):
    red = red_mask(width, height, rgb)
    if any(red):
        _, pixels, count = label_largest(red, width, height, 0, width - 1, 0, height - 1)
        if count > 1:
            red = bytearray(width * height)
            for i in pixels:
                red[i] = 1
    row_span = []
    for y in range(height):
        line = red[y * width:(y + 1) * width]
        first = line.find(1)
        row_span.append((first, line.rfind(1)) if first >= 0 else None)
    col_span = []
    for x in range(width):
        column = red[x::width]
        first = column.find(1)
        col_span.append((first, column.rfind(1)) if first >= 0 else None)
    region = bytearray(width * height)
    for y, span in enumerate(row_span):
        if span is None:
            continue
        for x in range(span[0], span[1] + 1):
            c = col_span[x]
            if c is not None and c[0] <= y <= c[1]:
                region[y * width + x] = 1
    # ERODE passes of a 4-neighbour erosion (outside the image counts as empty) keep exactly the pixels whose city-block distance to an empty pixel exceeds ERODE.
    dist = [0] * (width * height)
    for y in range(height):
        for x in range(width):
            i = y * width + x
            if region[i]:
                up = dist[i - width] if y > 0 else 0
                left = dist[i - 1] if x > 0 else 0
                dist[i] = min(up, left) + 1
    for y in range(height - 1, -1, -1):
        for x in range(width - 1, -1, -1):
            i = y * width + x
            if region[i]:
                down = dist[i + width] if y < height - 1 else 0
                right = dist[i + 1] if x < width - 1 else 0
                dist[i] = min(dist[i], min(down, right) + 1)
    return bytearray(1 if d > ERODE else 0 for d in dist)


def scan(folder, first, last):
    out = {}
    for number, path in sorted(frame_files(folder).items()):
        if (first is not None and number < first) or (last is not None and number > last):
            continue
        width, height, rgb = png_rgb(path)
        region = ball_region(width, height, rgb)
        area = sum(region)
        if area < 100:
            out[number] = (area, None, None, (0.0, 0.0))
            continue
        r, g, b = rgb[0::3], rgb[1::3], rgb[2::3]
        patch = bytearray(width * height)
        for i in range(width * height):
            if region[i] and r[i] < 100 and 0.299 * r[i] + 0.587 * g[i] + 0.114 * b[i] < 70:
                patch[i] = 1
        total = sum(patch)
        blob, where = total, (0.0, 0.0)
        if total:
            blob, pixels, _ = label_largest(patch, width, height, 0, width - 1, 0, height - 1)
            ys = [i // width for i in range(width * height) if region[i]]
            xs = [i % width for i in range(width * height) if region[i]]
            by, bx = (min(ys) + max(ys)) / 2, (min(xs) + max(xs)) / 2
            ry, rx = max((max(ys) - min(ys)) / 2, 1), max((max(xs) - min(xs)) / 2, 1)
            cy = sum(i // width for i in pixels) / len(pixels)
            cx = sum(i % width for i in pixels) / len(pixels)
            where = ((cx - bx) / rx, (cy - by) / ry)
        out[number] = (area, total, blob, where)
    return out


def cmd_darkscan(args):
    first = last = None
    folders = []
    i = 0
    while i < len(args):
        if args[i] == "--from":
            first = int(args[i + 1]); i += 2
        elif args[i] == "--to":
            last = int(args[i + 1]); i += 2
        else:
            folders.append(args[i]); i += 1
    tables = [scan(f, first, last) for f in folders]
    names = ["/".join(os.path.normpath(f).split(os.sep)[-2:])[-26:] for f in folders]
    print("frame  " + "  ".join("%34s" % n for n in names) + "   (ball area | patch px | largest blob | blob centre x,y in ball units; - = no ball)")
    for number in sorted({n for t in tables for n in t}):
        cells = []
        for t in tables:
            row = t.get(number)
            cells.append("%34s" % "-" if row is None or row[1] is None else "%8d %6d %6d %+.2f,%+.2f" % (row[0], row[1], row[2], row[3][0], row[3][1]))
        print("%5d  " % number + "  ".join(cells))
    for name, t in zip(names, tables):
        d = {n: row[1] for n, row in t.items() if row[1] is not None}
        if d:
            top = max(d, key=d.get)
            values = sorted(d.values())
            print("%s: frames with a ball %d, max patch px %d at frame %d, median %d, largest blob %d"
                  % (name, len(d), d[top], top, values[len(values) // 2] if len(values) % 2 else (values[len(values) // 2 - 1] + values[len(values) // 2]) // 2,
                     max(row[2] for row in t.values() if row[1] is not None)))


def cmd_cropsheet(out_path, size, frame_list, folders):
    numbers = [int(v) for v in frame_list.split(",")]
    sheet_w, sheet_h = size * len(numbers), size * len(folders)
    sheet = bytearray(sheet_w * sheet_h * 3)
    for row, folder in enumerate(folders):
        files = frame_files(folder)
        for col, n in enumerate(numbers):
            if n not in files:
                print("%s: no frame %d" % (folder, n))
                continue
            width, height, rgb = png_rgb(files[n])
            red = red_mask(width, height, rgb)
            cx, cy = width // 2, height // 2
            if any(red):
                _, pixels, _ = label_largest(red, width, height, 0, width - 1, 0, height - 1)
                xs = [i % width for i in pixels]
                ys = [i // width for i in pixels]
                cx, cy = (min(xs) + max(xs)) // 2, (min(ys) + max(ys)) // 2
            x0 = min(max(cx - size // 2, 0), max(width - size, 0))
            y0 = min(max(cy - size // 2, 0), max(height - size, 0))
            for y in range(min(size, height)):
                src = ((y0 + y) * width + x0) * 3
                dst = ((row * size + y) * sheet_w + col * size) * 3
                span = min(size, width) * 3
                sheet[dst:dst + span] = rgb[src:src + span]
            print("%s frame %d: crop at x %d, y %d" % (folder, n, x0, y0))
    write_png(out_path, sheet_w, sheet_h, sheet)
    print("wrote %s (%dx%d): rows %s, columns frames %s" % (out_path, sheet_w, sheet_h, " | ".join(folders), frame_list))


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    command, args = sys.argv[1], sys.argv[2:]
    if command == "header":
        cmd_header(args)
    elif command == "diff":
        cmd_diff(args[0], args[1])
    elif command == "jumps":
        cmd_jumps(args[0], int(args[1]) if len(args) > 1 else 0)
    elif command == "latents":
        cmd_latents(args[0], args[1], int(args[2]) if len(args) > 2 else 0)
    elif command == "darkscan":
        cmd_darkscan(args)
    elif command == "cropsheet":
        cmd_cropsheet(args[0], int(args[1]), args[2], args[3:])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
