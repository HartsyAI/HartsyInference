"""DA3 pose check on H3 orbit frames: does the recovered camera path form one clean, closed ring?

Standard library only (run with python3 -I). Reads the per-view result.json files that
`hartsy vision <folder> -m da3-s|da3-b` writes (view-NN.result.json, camera.worldToCamera = 3x4 row-major
world-to-camera [R|t], OpenCV axes) and maps view NN to the NN-th .png of the input folder sorted by name,
named fNNNN.png after the orbit frame number.

  ring  <input-folder> <run-folder> <cameras.json> <out.json>
  seam  <input-folder> <run-folder> <out.json>

ring: camera centres fitted to one plane and one circle; planarity, radius spread, look-at error, camera tilt,
      recovered azimuth step per view against the nominal cameras.json azimuths (sign and offset free).
seam: rotation angle and centre distance between frame 1 and frame 124 (the orbit's first and last frame),
      against the 1 -> 5 step as the scale.
"""
import glob
import json
import math
import os
import re
import sys


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def norm(a):
    return math.sqrt(dot(a, a))


def unit(a):
    n = norm(a)
    return [a[0] / n, a[1] / n, a[2] / n]


def load_views(input_folder, run_folder):
    names = sorted(p for p in os.listdir(input_folder) if p.lower().endswith(".png"))
    frames = []
    for name in names:
        m = re.fullmatch(r"f(\d{4})\.png", name)
        if not m:
            sys.exit(f"input file {name} is not named fNNNN.png")
        frames.append(int(m.group(1)))
    files = sorted(glob.glob(os.path.join(run_folder, "**", "view-*.result.json"), recursive=True))
    if len(files) != len(frames):
        sys.exit(f"{len(files)} view result files for {len(frames)} input frames in {run_folder}")
    views = []
    for frame, path in zip(frames, files):
        with open(path, encoding="utf-8") as fh:
            cam = json.load(fh)["camera"]
        m = cam["worldToCamera"]
        r = [m[0:3], m[4:7], m[8:11]]
        t = [m[3], m[7], m[11]]
        # Camera centre C = -R^T t; optical axis in world = R^T (0,0,1) = third row of R.
        centre = [-(r[0][i] * t[0] + r[1][i] * t[1] + r[2][i] * t[2]) for i in range(3)]
        views.append({"frame": frame, "file": os.path.relpath(path, run_folder), "R": r, "centre": centre,
                      "axis": unit(r[2]), "fx": cam["fx"], "fy": cam["fy"]})
    return views


def smallest_eigvec(c):
    """Eigenvector of the smallest eigenvalue of a symmetric 3x3 matrix (Jacobi rotations)."""
    a = [row[:] for row in c]
    v = [[1.0 if i == j else 0.0 for j in range(3)] for i in range(3)]
    for _ in range(100):
        p, q = max(((0, 1), (0, 2), (1, 2)), key=lambda pq: abs(a[pq[0]][pq[1]]))
        if abs(a[p][q]) < 1e-15:
            break
        theta = 0.5 * math.atan2(2 * a[p][q], a[q][q] - a[p][p])
        cs, sn = math.cos(theta), math.sin(theta)
        for k in range(3):
            akp, akq = a[k][p], a[k][q]
            a[k][p], a[k][q] = cs * akp - sn * akq, sn * akp + cs * akq
        for k in range(3):
            apk, aqk = a[p][k], a[q][k]
            a[p][k], a[q][k] = cs * apk - sn * aqk, sn * apk + cs * aqk
        for k in range(3):
            vkp, vkq = v[k][p], v[k][q]
            v[k][p], v[k][q] = cs * vkp - sn * vkq, sn * vkp + cs * vkq
    i = min(range(3), key=lambda j: a[j][j])
    return unit([v[0][i], v[1][i], v[2][i]])


def solve3(m, v):
    """Solves the 3x3 system m x = v (Cramer's rule)."""
    def det(a):
        return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
                + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))
    d = det(m)
    if abs(d) < 1e-300:
        sys.exit("camera centres are collinear: no circle fits")
    out = []
    for col in range(3):
        mc = [row[:] for row in m]
        for r in range(3):
            mc[r][col] = v[r]
        out.append(det(mc) / d)
    return out


def wrap(deg):
    return (deg + 180.0) % 360.0 - 180.0


def ring(input_folder, run_folder, cameras_path, out_path):
    views = sorted(load_views(input_folder, run_folder), key=lambda v: v["frame"])
    with open(cameras_path, encoding="utf-8") as fh:
        # cameras.json: "frames": [{"index": 0-based, "file": "rgba/frame_0001.png", "azimuth_deg", "elevation_deg"}]
        nominal = {e["index"] + 1: e["azimuth_deg"] for e in json.load(fh)["frames"]}
    pts = [v["centre"] for v in views]
    n = len(pts)
    c = [sum(p[i] for p in pts) / n for i in range(3)]
    cov = [[sum((p[i] - c[i]) * (p[j] - c[j]) for p in pts) / n for j in range(3)] for i in range(3)]
    normal = smallest_eigvec(cov)
    heights = [dot(sub(p, c), normal) for p in pts]
    u = unit(sub(sub(pts[0], c), [heights[0] * x for x in normal]))
    w = cross(normal, u)
    xy = [(dot(sub(p, c), u), dot(sub(p, c), w)) for p in pts]
    # Least-squares circle in the plane (Kasa): x^2 + y^2 = a x + b y + k.
    ata = [[0.0] * 3 for _ in range(3)]
    atb = [0.0] * 3
    for x, y in xy:
        row = (x, y, 1.0)
        for i in range(3):
            atb[i] += row[i] * (x * x + y * y)
            for j in range(3):
                ata[i][j] += row[i] * row[j]
    a, b, k = solve3(ata, atb)
    cx, cy = a / 2.0, b / 2.0
    c = [c[i] + cx * u[i] + cy * w[i] for i in range(3)]
    inplane = [(x - cx, y - cy) for x, y in xy]
    radii = [math.hypot(x, y) for x, y in inplane]
    mean_r = sum(radii) / n
    radius_cv = math.sqrt(sum((r - mean_r) ** 2 for r in radii) / n) / mean_r
    planarity = math.sqrt(sum(h * h for h in heights) / n) / mean_r
    az = [math.degrees(math.atan2(y, x)) for x, y in inplane]
    steps = [wrap(az[(i + 1) % n] - az[i]) for i in range(n)]
    sign = 1.0 if sum(steps) >= 0 else -1.0
    monotonic = all(s * sign > 0 for s in steps)
    turn = sum(steps) * sign
    rel_rec, acc = [0.0], 0.0
    for s in steps[:-1]:
        acc += s * sign
        rel_rec.append(acc)
    rel_nom = [nominal[v["frame"]] - nominal[views[0]["frame"]] for v in views]
    offset = sum(r - m for r, m in zip(rel_rec, rel_nom)) / n
    az_err = [r - m - offset for r, m in zip(rel_rec, rel_nom)]
    lookat = [math.degrees(math.acos(max(-1.0, min(1.0, dot(v["axis"], unit(sub(c, v["centre"])))))))
              for v in views]
    tilt = [math.degrees(math.asin(max(-1.0, min(1.0, dot(v["axis"], normal))))) for v in views]
    clean = planarity <= 0.05 and radius_cv <= 0.10 and max(lookat) <= 10.0 and monotonic and abs(turn - 360.0) < 1e-6
    result = {
        "views": n, "frames": [v["frame"] for v in views], "files": [v["file"] for v in views],
        "planarity_rms_over_radius": planarity, "radius_cv": radius_cv,
        "azimuth_steps_deg": [s * sign for s in steps], "monotonic_one_direction": monotonic,
        "total_turn_deg": turn, "direction": "as nominal" if sign > 0 else "mirrored (sign only, not a failure)",
        "azimuth_error_vs_nominal_deg": az_err, "max_abs_azimuth_error_deg": max(abs(e) for e in az_err),
        "lookat_error_deg": lookat, "max_lookat_error_deg": max(lookat), "tilt_vs_ring_plane_deg": tilt,
        "fx_px": [v["fx"] for v in views],
        "clean_ring": clean,
        "clean_ring_rule": "planarity <= 0.05, radius_cv <= 0.10, max look-at <= 10 deg, steps one direction, one full turn",
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps({k: result[k] for k in ("views", "planarity_rms_over_radius", "radius_cv", "monotonic_one_direction",
                                             "total_turn_deg", "max_abs_azimuth_error_deg", "max_lookat_error_deg",
                                             "clean_ring")}, indent=2))


def rot_angle(a, b):
    tr = sum(a[i][k] * b[i][k] for i in range(3) for k in range(3))  # trace(A B^T)
    return math.degrees(math.acos(max(-1.0, min(1.0, (tr - 1.0) / 2.0))))


def seam(input_folder, run_folder, out_path):
    views = {v["frame"]: v for v in load_views(input_folder, run_folder)}
    for f in (1, 5, 124):
        if f not in views:
            sys.exit(f"seam run needs frames 1, 5 and 124; frame {f} is missing")
    first, last, nxt = views[1], views[124], views[5]
    step = norm(sub(nxt["centre"], first["centre"]))
    gap = norm(sub(last["centre"], first["centre"]))
    result = {
        "frames": sorted(views),
        "rotation_1_vs_124_deg": rot_angle(first["R"], last["R"]),
        "rotation_1_vs_5_deg": rot_angle(first["R"], nxt["R"]),
        "centre_gap_1_124_over_step_1_5": gap / step,
        "closes": rot_angle(first["R"], last["R"]) <= 5.0 and gap / step <= 0.5,
        "closes_rule": "rotation 1 vs 124 <= 5 deg and centre gap 1-124 <= 0.5 x the 1-5 step (nominal 1-5 step is 11.7 deg)",
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 6 and sys.argv[1] == "ring":
        ring(*sys.argv[2:])
    elif len(sys.argv) == 5 and sys.argv[1] == "seam":
        seam(*sys.argv[2:])
    else:
        sys.exit(__doc__)
