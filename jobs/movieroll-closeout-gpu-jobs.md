# MovieRoll close-out: GPU-box jobs M0, M1, M3, M4, M2 (written 2026-12-04; nothing here has run)

These jobs close the MovieRoll items that the status row in `docs/Checklists/MODEL_STATUS_VIDEO.md` lists as **Not verified**:

- (a) the KV recompute at 18 chunks
- (b) Vulkan on released weights
- (c) a before-and-after pair for seeds 23 and 11
- (d) a judgement of the default 864x480 clip beyond the dark patch

The Qwen and Glyph-ByT5 encoder item is handled by another session and is not here. So are the engine-side recompute log line and the missing parity row for #1573 (the tiny upstream-code recompute replay). Do not duplicate them.

**Run order:** M0, M1 (M1a and M1b), M3, M4, M2, and last of all the optional M1c.

- Vulkan (M2) runs after M3 and M4 because it is the job most likely to be refused.
- M1c (864x480, 449 frames, about an hour) is deferred: run it only after everything else, and only if the 4090 is free.

Runs use the GPU box's RTX 4090; the 3060 is used only where a step says so. The `mr_tools.py` embedded in M0a is byte-identical to `tools/movieroll_closeout/mr_tools.py` on this branch.

**Coordinator decisions (2026-12-04):**

- M2c and M2d are approved. They write one 16.6 GB F16 copy of the DiT under `/mnt/model-storage/scratch/movieroll-closeout`.
- M1c is optional and runs last.
- The GPU session sends the quality clips (M3, M4) to the user.

## What each item can and cannot show (read before running)

**(a) KV recompute.** MovieRoll's sampler appends every emitted chunk to the KV cache. When the cache of the first layer (block 0, which keeps the whole history) already holds 18 chunks, the next emit does not append. Instead it soft-clears every layer and rebuilds the cache in one forward at timestep 0, without text, from the context-noised clean outputs of these chunks: the first, the middle `(n-1)/2`, and the last three. This is `MovieRollSampler.Emit` to `HunyuanVideo15Dit.StreamRecompute`, with threshold 18 and recent 3 from `MovieRollRecipe`. The trigger is the same rule as upstream's `KVCacheManager.should_recompute` and `MovieRollDMDPipeline` at `0b5f73e` (read in the upstream source).

- The check runs only on emits that are not the clip's last chunk, so the first recompute fires at the 19th emit. A clip needs at least 20 chunks, which is **321 frames**. A clip of 18 or 19 chunks never fires it.
- These jobs use 449 frames (28 chunks), the length of the tiny upstream-code replay of #1573 (CPU, random weights, matched upstream at 5e-6). Chunks 19 to 22 get their late steps over the rebuilt cache, and chunks 23 to 27 all of their steps.
- In pixel frames, everything from **frame 306** on (chunk 19 is frames 306 to 321) comes after the recompute, and frames 1 to 305 come before it.

Limits of (a) on the box:

- The recompute cannot be switched off: `KvRecomputeEnabled` is fixed in the recipe and no knob reaches it.
- The CLI logs nothing when the recompute fires; another agent is adding that log line.
- The upstream reference venv and `/home/hartsy/refs` were removed from the box on 2026-12-03, and no installs are approved. The old `ref81` recording, wherever it survives, has 5 chunks and never reaches the threshold either way.

So M1 is an engine-only check: does a 449-frame clip run on released weights; are its first 305 frames identical to a 305-frame clip that never recomputes; and does it stay continuous across frame 306. It is **not** a parity check against upstream, and it does not prove that the recompute fired: the firing is from the code rule above.

**(b) Vulkan.** The recipe refuses the released 33 GB F32 DiT on any backend without weight streaming, Vulkan included (`VideoWeightFit.Refusal`). Off CUDA the F16 cast is not done, so the F32 file must fit beside the device reserve, and on a 24 GB card it does not.

- The product answer is therefore a refusal. M2 records it, together with the tiny-config Vulkan facts, which have not run on this box.
- An F16 copy of the DiT (16.6 GB, made on the box by the repo's CheckpointRepacker; approved) fits the 4090 under Vulkan. M2c makes it and M2d runs the clip. It is not the released file, and whether the Qwen encoder and the VAE also fit on Vulkan is unknown.
- M2d's bound is set before the run against a CUDA lane pair of the same clip. It is not taken from per-forward parity, because the sampler multiplies a velocity difference about six times per step.

**(c) Before and after.** The fix is PR #1563, squash `a2f07378b` on main. Its parent is `3c578bfced712d2c36d4041dcf4f60cf399d83f5`, the "before" head. The "after" head is the final main.

- At the before head, F16 block attention is off by default; at the final head it is on (#1568). Both heads therefore run the **same pinned lane**: `numerics.movieRollAttentionF16=true` and `vram.movieRollKv=f16`. The old dark patch showed in the F32 and F16 attention lanes and the F32 and F16 KV lanes alike.
- Seed 7 runs on both heads as the control: the before head must show the patch, or the pair says nothing.
- `dark_scan.py` needs numpy and Pillow. The `darkscan` subcommand of `mr_tools.py` is a standard-library port that gives the same output as the original's scipy branch; it was checked line for line on this PC against the original.
- The verdict is by eye on crop sheets, which the GPU session sends to the user. darkscan counts are reported but do not decide it, because they also count the shaded limb and the edges of the pale scuffs.

**(d) Quality.** The default clip at the final head (864x480, 81 frames, the default lane) for seeds 7, 23 and 11. The GPU session sends the three MP4s and three contact sheets to the user. The judgement is the user's.

## Rules (every job)

- **Gate in the same command as the launch.** `bash $S/gate.sh && <launch>`. gate.sh prints `df -h / /mnt/model-storage` and refuses below 10 GB free on `/`. It then requires:
  - each GPU under 1,500 MiB used;
  - every compute process to be either the live Swarm (command line contains SwarmUI or ComfyUI, at most 1,500 MiB) or rustdesk (at most 1,024 MiB);
  - no other HartsyInference CLI, testhost, DuoRepack or CheckpointRepacker among the running `dotnet` and `testhost` processes.

  It prints `GPU free` or the reason it refused. A refused gate launches nothing and kills nothing. Wait for the slot, as for every other job.
- **Card.** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` (in run.sh): the 4090 is the only CUDA device the process sees, so `--gpu 0` is the 4090. In PCI order, index 0 is the 3060 and index 1 is the 4090. run.sh prints the CLI's device line and `NOT THE 4090` if the line does not name it. Vulkan ignores `CUDA_VISIBLE_DEVICES`: `-b vulkan` ranks the devices itself, and `vulkan:N` is the loader's raw index. Each Vulkan step says how to read which card it opened.
- **Disk.** Everything goes under `S=/mnt/model-storage/scratch/movieroll-closeout`: the two worktrees and their builds, every output, every log. Nothing is written to `/` outside the repository's own `.git/worktrees` entries.
- **No installs and no downloads.**
  - Every CLI run passes `paths.modelsRoot=$S/mr-root`, `paths.sideModelAutofetch=false` and `paths.allowDownloads=false`, with stdin closed.
  - NuGet restores only from the local package cache.
  - A missing file is reported, not fetched.
  - Nothing is deleted, the model files included: M0 only adds symlinks. M2c writes one new 16.6 GB file under `$S`. Removing anything afterwards is the user's call.
- **Host memory.** `systemd-run --user --scope -p MemoryMax=54G -p MemorySwapMax=0` around every CLI and test run (the cap of the earlier MovieRoll 864x480 runs, which peaked at 53,168 MiB of cgroup memory). CheckpointRepacker gets 40G.
- **Time.** `timeout` gives a hard budget per run, `/usr/bin/time -v` wraps every `dotnet`, and nvidia-smi samples both GPUs every 2 s. `$S/progress.log` gets one timestamped line per start and end. Stop a run of your own that reaches about 3 times its expected time.
- **Over SSH.** `dotnet` may need `export PATH=$HOME/.dotnet:$PATH`, as in the earlier jobs; `$REPO` is the box's HartsyInference checkout, as in the earlier job files.

## Shell setup (every new shell)

Paste this block ahead of every job command when the session's shell does not keep variables between commands. gate.sh only looks at running `dotnet` and `testhost` processes, so these variable names in the calling shell do not trip it.

```
S=/mnt/model-storage/scratch/movieroll-closeout
M=/mnt/model-storage/Models
PRE=3c578bfced712d2c36d4041dcf4f60cf399d83f5
FINAL=$(awk '/^FINAL /{print $2}' $S/m0-heads.txt 2>/dev/null)
DLL_FINAL=$S/wt-final/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll
DLL_PRE=$S/wt-pre/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll
REPACK=$S/wt-final/tools/CheckpointRepacker/bin/Release/net10.0/CheckpointRepacker.dll
PROMPT="a red ball bouncing on a wooden table"
COMMON="--set paths.modelsRoot=$S/mr-root --set paths.sideModelAutofetch=false --set paths.allowDownloads=false --set diagnostics.logLevel=Info"
```

## M0: inputs, scripts and builds (no GPU; expected 30 to 45 min; budget 75 min)

### M0a: folders, scripts, symlinks and model checks (expected 8 min; budget 30 min)

```
mkdir -p $S/runs $S/mr-root/Stable-Diffusion/MovieRoll/distilled-t2v $S/mr-root/text_encoders $S/mr-root/HunyuanVideo-1.5/vae && cd $S && df -h / /mnt/model-storage
```

gate.sh:

```
cat > $S/gate.sh <<'EOF'
#!/bin/bash
# Prints GPU free and exits 0 when the box may start a job; otherwise prints why and exits 1. Launches nothing.
df -h / /mnt/model-storage
AV=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
if [ -z "$AV" ] || [ "$AV" -lt 10 ]; then echo "root has ${AV}G free, need 10G: not launched"; exit 1; fi
OK=1
while IFS=, read -r IDX NAME USED; do
  USED=$(echo "$USED" | tr -dc 0-9)
  echo "GPU $IDX:$NAME used ${USED} MiB"
  if [ -z "$USED" ] || [ "$USED" -ge 1500 ]; then echo "GPU $IDX is at or over 1500 MiB"; OK=0; fi
done < <(nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader,nounits)
while IFS=, read -r PID PNAME MEM; do
  PID=$(echo "$PID" | tr -dc 0-9); MEM=$(echo "$MEM" | tr -dc 0-9)
  [ -z "$PID" ] && continue
  CMD=$(tr "\0" " " < /proc/$PID/cmdline 2>/dev/null | cut -c1-200)
  case "$CMD" in
    *rustdesk*) LIMIT=1024; KIND=rustdesk;;
    *SwarmUI*|*ComfyUI*|*swarmui*|*comfyui*) LIMIT=1500; KIND=swarm;;
    *) LIMIT=0; KIND=other;;
  esac
  echo "compute process $PID ($KIND, ${MEM} MiB): $CMD"
  if [ "$KIND" = other ] || [ -z "$MEM" ] || [ "$MEM" -gt "$LIMIT" ]; then echo "process $PID is not allowed ($KIND, ${MEM} MiB, limit $LIMIT)"; OK=0; fi
done < <(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits)
for P in $(pgrep -x dotnet) $(pgrep -x testhost); do
  C=$(tr "\0" " " < /proc/$P/cmdline 2>/dev/null)
  case "$C" in
    *HartsyInference.Cli.dll*|*testhost*|*DuoRepack.dll*|*CheckpointRepacker.dll*) echo "another HartsyInference job is running: pid $P $(echo "$C" | cut -c1-200)"; OK=0;;
  esac
done
if [ "$OK" = 1 ]; then echo "GPU free"; exit 0; fi
echo "GPU busy: not launched"; exit 1
EOF
chmod +x $S/gate.sh
```

run.sh. It runs one CLI generation and writes `$S/runs/<tag>/` with `log`, `gpu.csv` and `out/`. It never overwrites an existing run folder.

```
cat > $S/run.sh <<'EOF'
#!/bin/bash
# usage: run.sh TAG BUDGET_SECONDS CLI_DLL cli-arguments...
S=/mnt/model-storage/scratch/movieroll-closeout
TAG=$1; BUDGET=$2; DLL=$3; shift 3
R=$S/runs/$TAG
if [ -e "$R" ]; then echo "$R exists: not run, nothing overwritten"; exit 1; fi
mkdir -p $R
echo "$(date +%F_%T) $TAG start (budget ${BUDGET}s): $*" >> $S/progress.log
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 > $R/gpu.csv 2>&1 &
SMI=$!
START=$(date +%s)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 timeout $BUDGET systemd-run --user --scope -p MemoryMax=54G -p MemorySwapMax=0 \
  /usr/bin/time -v dotnet $DLL "$@" -o $R/out < /dev/null > $R/log 2>&1
RC=$?
END=$(date +%s)
kill $SMI 2>/dev/null
echo "exit $RC after $((END - START)) s" >> $R/log
echo "$(date +%F_%T) $TAG end: exit $RC after $((END - START)) s" >> $S/progress.log
echo "== $TAG: exit $RC after $((END - START)) s"
echo "GPU1 (4090) peak $(awk -F, '$1+0==1{print $2+0}' $R/gpu.csv | sort -n | tail -1) MiB; GPU0 (3060) peak $(awk -F, '$1+0==0{print $2+0}' $R/gpu.csv | sort -n | tail -1) MiB"
DEV=$(grep -m1 -iE "\[Cuda\] device|Vulkan.*(device|GeForce|RTX)" $R/log)
echo "device line: $DEV"
case "$DEV" in *4090*) ;; *) echo "NOT THE 4090 (or no device line): check the log";; esac
grep -E "Memory estimate|denoise plan|prefix [0-9]+ of|Sampling took|VAE decode took|MovieRoll ready|Text encod|cannot run|refus|OOM|OutOfVram|out of memory|past the video memory|Exception|Maximum resident|Elapsed \(wall" $R/log | cut -c1-400
echo "PNG frames: $(find $R/out -name "frame_*.png" | wc -l); mp4: $(find $R/out -name "*.mp4" | tr "\n" " ")"
exit $RC
EOF
chmod +x $S/run.sh
```

mr_tools.py, the standard-library comparator: frame diff, seams, latents, the dark_scan port and crop sheets. It is byte-identical to `tools/movieroll_closeout/mr_tools.py` on this branch, and was tested on this PC against numpy and the original dark_scan.py.

```
cat > $S/mr_tools.py <<'PYEOF'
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
PYEOF
python3 $S/mr_tools.py 2>&1 | head -3
```

Then, with the four box files, the symlinks the CLI resolves by catalog name, the pins and the tools:

```
cd $S && { DIT=$M/Stable-Diffusion/movieroll-distilled-t2v-fp32.safetensors; QW=$M/text_encoders/qwen2_5_vl_7b.safetensors; \
 BY=$M/text_encoders/byt5_small_glyphxl_fp16.safetensors; VAE=$M/HunyuanVideo-1.5/vae/diffusion_pytorch_model.safetensors; \
 for f in $DIT $QW $BY $VAE; do ls -laL $f || echo "MISSING $f"; done; \
 ln -s $DIT $S/mr-root/Stable-Diffusion/MovieRoll/distilled-t2v/model.safetensors; \
 ln -s $QW $S/mr-root/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors; \
 ln -s $BY $S/mr-root/text_encoders/byt5_small_glyphxl_fp16.safetensors; \
 ln -s $VAE $S/mr-root/HunyuanVideo-1.5/vae/diffusion_pytorch_model.safetensors; \
 find $S/mr-root -type l -exec ls -la {} \; ; \
 python3 $S/mr_tools.py header $DIT $QW $BY $VAE; \
 timeout 1500 sha256sum $DIT $QW $BY $VAE; \
 python3 --version; python3 -c "import numpy, PIL" 2>/dev/null && echo "numpy and Pillow present" || echo "numpy or Pillow absent: darkscan uses the port"; \
 command -v ffmpeg && ffmpeg -version | head -1; dotnet --version; command -v vulkaninfo && vulkaninfo --summary 2>/dev/null | grep -E "GPU[0-9]|deviceName"; \
 df -h / /mnt/model-storage; } 2>&1 | tee $S/m0a.log
```

Pins (stop on any mismatch or MISSING; fetch nothing):

| File | sha256 |
|---|---|
| DiT | `410694c3e24f6c5d3a53485fbebdfe8e9cc18165f103623eee21f6ff3b91b169` |
| Qwen | `cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4` |
| VAE | `2609ed7033c052fdf164afcac71e8a7c82afccdbb001d673444a72f194fbb918` |
| ByT5 | `516910bb4c9b225370290e40585d1b0e6c8cd3583690f7eec2f7fb593990fb48` |

The sha256 pass reads about 53 GB (about 3 to 5 min) and warms the page cache. Report: the four header lines (dtype counts; the Qwen file's dtype is needed for M2), whether numpy is present, the ffmpeg line, and the vulkaninfo device list (or "absent").

### M0b: the two heads and their builds (expected 25 to 35 min; budget 45 min)

FINAL is origin/main at run time, pinned once here and used everywhere after. It must contain 1f6324d23 (the head this was written against), #1563 (`a2f07378b`) and #1568 (`0bfd3ed9a`). PRE must be the parent of `a2f07378b`.

```
cd $REPO && git fetch origin main && F=$(git rev-parse origin/main) && echo "FINAL $F" > $S/m0-heads.txt \
 && git merge-base --is-ancestor 1f6324d23 $F && git merge-base --is-ancestor a2f07378b $F && git merge-base --is-ancestor 0bfd3ed9a $F \
 && [ "$(git rev-parse a2f07378b^)" = "$PRE" ] && echo "PRE $PRE" >> $S/m0-heads.txt && echo "heads checked" >> $S/m0-heads.txt \
 && git worktree add --detach $S/wt-final $F && git worktree add --detach $S/wt-pre $PRE; cat $S/m0-heads.txt
```

If a check fails, nothing is added: stop and report `m0-heads.txt`. Re-run the shell setup so `$FINAL` is set. Builds (restore from the local package cache only; a restore that fails for want of a package is reported, not retried online):

```
for W in wt-final wt-pre; do cd $S/$W && echo "$W $(git rev-parse HEAD)" >> $S/m0-heads.txt \
 && timeout 900 dotnet restore src/HartsyInference.Cli/HartsyInference.Cli.csproj --source $HOME/.nuget/packages -p:NuGetAudit=false > $S/m0-build-$W.log 2>&1 \
 && timeout 1200 /usr/bin/time -v dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -c Release --no-restore >> $S/m0-build-$W.log 2>&1; \
 echo "exit $?" >> $S/m0-build-$W.log; tail -4 $S/m0-build-$W.log; done; \
cd $S/wt-final && for P in tools/CheckpointRepacker/CheckpointRepacker.csproj tests/HartsyInference.Diffusion.Tests/HartsyInference.Diffusion.Tests.csproj; do \
 timeout 900 dotnet restore $P --source $HOME/.nuget/packages -p:NuGetAudit=false && timeout 1200 dotnet build $P -c Release --no-restore; echo "$P exit $?"; done > $S/m0-build-tools.log 2>&1; \
grep -E "exit|error" $S/m0-build-tools.log | tail -6; ls -la $DLL_FINAL $DLL_PRE $REPACK; cat $S/m0-heads.txt
```

**M0 pass:** the four pins match; both CLI builds and both tool builds exit 0; `m0-heads.txt` has FINAL, PRE and the two worktree HEADs. Report all of it.

## M1 (a): the KV recompute on released weights, engine only (4090; M1a and M1b expected 20 to 25 min; budget 30 min per run)

Each run is gated. 480x272, seed 7, the default lane (F16 weights, F16 block attention, exact GEMMs), with the cache type pinned to F32 so both runs plan alike, and the sampled latents written.

**M1a, 449 frames (28 chunks; the recompute's rule fires at the 19th emit). Expected 8 to 12 min; budget 30 min.**

```
bash $S/gate.sh && bash $S/run.sh m1-449 1800 $DLL_FINAL video "$PROMPT" -m movieroll -b cuda --gpu 0 --width 480 --height 272 --frames 449 --seed 7 \
  $COMMON --set vram.movieRollKv=f32 --set diagnostics.movieRollDumpLatents=$S/runs/m1-449/latents.safetensors
```

**M1b, the control: 305 frames (19 chunks, never recomputes; its 19 chunks are the 449-frame clip's first 19). Expected 6 to 9 min; budget 30 min.**

```
bash $S/gate.sh && bash $S/run.sh m1-305 1800 $DLL_FINAL video "$PROMPT" -m movieroll -b cuda --gpu 0 --width 480 --height 272 --frames 305 --seed 7 \
  $COMMON --set vram.movieRollKv=f32 --set diagnostics.movieRollDumpLatents=$S/runs/m1-305/latents.safetensors
```

Comparisons and sheets (CPU, about 5 min):

```
cd $S/runs && python3 $S/mr_tools.py latents m1-305/latents.safetensors m1-449/latents.safetensors 77 | tee m1-compare.log; \
python3 $S/mr_tools.py diff m1-305/out m1-449/out | tail -2 | tee -a m1-compare.log; \
python3 $S/mr_tools.py jumps m1-449/out 306 | tee m1-449/jumps.log | tail -14 | tee -a m1-compare.log; \
D=$(dirname $(find m1-449/out -name frame_0001.png)); \
ffmpeg -loglevel error -y -i $D/frame_%04d.png -vf "select=not(mod(n\,32)),scale=240:-2,tile=5x3" -frames:v 1 m1-449/sheet-every32.png; \
ffmpeg -loglevel error -y -start_number 290 -i $D/frame_%04d.png -vf "select=not(mod(n\,4)),scale=240:-2,tile=4x3" -frames:v 1 m1-449/sheet-290-334.png; \
ls -la m1-449/*.png $(find m1-449/out -name "*.mp4")
```

Pass criteria for M1, fixed before the run:

- **P1.** Both runs exit 0 with 449 and 305 PNGs at 480x272, with no out-of-memory exception and no "past the video memory" line. "OOM on async first attempt" retries are normal on this engine: count them and report them, but they do not fail P1.
- **P2 (the prefix is untouched).** Expected: the first 77 latent frames are identical (`identical True`), and frames 1 to 305 are byte-identical (`305 byte-identical`).
  - If they are not, the fallback is fixed now, before any run. Rerun the control under a new tag with M1b's line and tag `m1-305b`. Compare `m1-305` with `m1-305b` the same way: `latents` with 77, and `diff`.
  - P2 then passes when the 305-against-449 differences (latent relative RMS, and the clip's mean of per-frame mean abs) are no larger than the 305-against-305b run-to-run differences.
  - Report all four numbers.
- **P3 (continuity through the recompute).** In `jumps`, the `SEAMS` ratio of maxima is at most 2.0. Every chunk seam from frame 306 on is no larger than twice the largest seam before it, and `PAIR 305 to 306` is at most 2.0 times the largest earlier seam.
- **P4 (the user).** The GPU session **sends the M1a MP4 and both sheets** with the caption *"MovieRoll, engine FINAL `<sha>`, 480x272, 449 frames (18.7 s at 24 fps), seed 7, prompt 'a red ball bouncing on a wooden table'. Frames from 306 (12.7 s) on come after the KV recompute."* The user judges whether the scene carries on past 12.7 s without a flash, jump or reset.

Report: both runs' summary lines from run.sh, `m1-compare.log`, the `Memory estimate` line of M1a (expected: whole-history blocks planned at 73 frames, which is 18 chunks), and P1 to P3 by name. M1c, the 864x480 run, is deferred to the very end (after M2); see the last job section.

## M3 (c): before and after #1563 at seeds 23 and 11, with seed 7 as the control (4090; expected 30 to 40 min; budget 20 min per run)

The lane is the same on both heads: 864x480, 81 frames, F16 block attention, F16 KV cache. Run PRE seed 7 first.

```
LANE="--set numerics.movieRollAttentionF16=true --set vram.movieRollKv=f16"
bash $S/gate.sh && bash $S/run.sh m3-pre-s7 1200 $DLL_PRE video "$PROMPT" -m movieroll -b cuda --gpu 0 --width 864 --height 480 --frames 81 --seed 7 $COMMON $LANE
cd $S/runs && python3 $S/mr_tools.py darkscan --from 61 --to 81 m3-pre-s7/out | tee m3-pre-s7/darkscan.log
python3 $S/mr_tools.py cropsheet m3-pre-s7/crops.png 256 61,65,69,73,77,81 m3-pre-s7/out
```

**Control gate (decide here, by eye).** On `crops.png`, PRE seed 7 must show the dark, cracked-looking patch on the right of the ball in frames 73 to 81. This is a dark hole in the red surface, not the ball's shaded limb or underside, and not a pale scuff.

- Send `crops.png` to the user with the darkscan table before running the other five.
- If the patch is not there, stop M3 and report: this lane does not reproduce the bug, so a pair on it says nothing.

darkscan's counts do not decide this gate. A clean 480x272 ball already gives largest blobs of 470 to 1,240 px at x of about +0.8, which is limb shading. Report the counts next to the old F32-attention, F16-KV clip's 4,288 px at frame 73 and 4,791 px at frame 81, without a threshold.

Then the other five runs, each gated:

```
for T in "pre 23 $DLL_PRE" "pre 11 $DLL_PRE" "final 7 $DLL_FINAL" "final 23 $DLL_FINAL" "final 11 $DLL_FINAL"; do set -- $T; \
  bash $S/gate.sh && bash $S/run.sh m3-$1-s$2 1200 $3 video "$PROMPT" -m movieroll -b cuda --gpu 0 --width 864 --height 480 --frames 81 --seed $2 $COMMON $LANE \
  || { echo "m3-$1-s$2 not run or failed: stopping here"; break; }; done
cd $S/runs && for s in 7 23 11; do python3 $S/mr_tools.py darkscan --from 61 --to 81 m3-pre-s$s/out m3-final-s$s/out | tee m3-darkscan-s$s.log | tail -2; \
  python3 $S/mr_tools.py cropsheet m3-crops-s$s.png 256 61,65,69,73,77,81 m3-pre-s$s/out m3-final-s$s/out | tail -1; done
```

`darkscan` takes about 1.5 s per 864x480 frame in pure Python, so about 3 min for the six runs.

Criteria, fixed before the run. The verdict is by eye on the crop sheets: the GPU session gives a first reading and the user gives the final one. darkscan numbers are reported beside the verdict, and never decide it alone. For each seed, report the per-frame PRE and FINAL patch px and largest blob over frames 61 to 81, and their FINAL-over-PRE ratio at frames 73, 77 and 81.

- **Seed 7 (control pair).** PRE shows the patch (the control gate), and the FINAL row shows no dark cracked patch.
- **Seed 23.** The earlier build showed a smaller patch here.
  - If the PRE row shows a dark patch, the fix is confirmed at this seed when the FINAL row shows none.
  - If the PRE row shows none, there was nothing to remove at this seed. Report "no patch on either head".
- **Seed 11.** Expected: no patch on either head, since the earlier build showed none. Thin pale creases are expected on both heads (the earlier build had them) and are not a failure.

Pale cream scuffs count for neither side.

**The GPU session sends to the user:** `m3-crops-s7.png`, `m3-crops-s23.png` and `m3-crops-s11.png`, each captioned *"MovieRoll 864x480, 81 frames, seed N, prompt 'a red ball bouncing on a wooden table', F16 attention and F16 KV on both heads. Top row: before #1563 (`3c578bfce`). Bottom row: final main `<sha>`. Columns: frames 61, 65, 69, 73, 77, 81, 256 px crops around the ball."* Send the six MP4s only if the user asks.

Report: the six run summaries, the three darkscan tables and summary lines, and the verdict per seed under the criteria above.

## M4 (d): the default clip on the final head, for the user to judge (4090; expected 15 to 20 min; budget 20 min per run)

Defaults only: no lane pins. That is 864x480, 81 frames, 24 fps, F16 weights, F16 block attention and the KV cache type chosen by the card. Seeds 7, 23 and 11, the same prompt as the earlier runs, each gated.

```
for s in 7 23 11; do bash $S/gate.sh && bash $S/run.sh m4-s$s 1200 $DLL_FINAL video "$PROMPT" -m movieroll -b cuda --gpu 0 --width 864 --height 480 --frames 81 --seed $s $COMMON \
  || { echo "m4-s$s not run or failed: stopping here"; break; }; done
cd $S/runs && for s in 7 23 11; do D=$(dirname $(find m4-s$s/out -name frame_0001.png)); mkdir -p m4-s$s/every10; \
  for n in 1 11 21 31 41 51 61 71 81; do cp $D/$(printf frame_%04d.png $n) m4-s$s/every10/; done; \
  ffmpeg -loglevel error -y -i $D/frame_%04d.png -vf "select=not(mod(n\,10)),scale=432:-2,tile=3x3" -frames:v 1 m4-s$s/contact-every10.png; \
  MP4=$(find m4-s$s/out -name "*.mp4" | head -1); [ -z "$MP4" ] && ffmpeg -loglevel error -y -framerate 24 -i $D/frame_%04d.png -c:v libx264 -pix_fmt yuv420p -crf 18 m4-s$s/clip.mp4 && MP4=m4-s$s/clip.mp4; \
  echo "seed $s: mp4 $MP4 sha256 $(sha256sum $MP4 | cut -c1-64); every10 $(ls m4-s$s/every10 | wc -l) frames; sheet m4-s$s/contact-every10.png"; done | tee m4-files.log; \
for s in 7 23 11; do python3 $S/mr_tools.py diff m3-final-s$s/out m4-s$s/out 2>/dev/null | tail -1; done
```

The last line checks determinism. If the M4 log's `Memory estimate` says the cache is F16, the M4 clips use the M3 FINAL lane and should be byte-identical to them. If it says F32, the lanes differ and the numbers are only reported.

Pass (engine side, fixed before the run): each run exits 0 with 81 PNGs at 864x480 and an MP4, with no out-of-memory exception and no "past the video memory" line (OOM-on-first-attempt retries are reported, not failures), and `Sampling took` within 1.5 times the recorded 68.5 to 69.5 s. Report each run's `Sampling took`, `VAE decode took`, wall time, GPU1 peak and max RSS.

**The GPU session sends to the user** (SendUserFile or its equivalent):

- the three MP4s
- the three `contact-every10.png` sheets (frames 1, 11, 21, ..., 81, 3x3)

Each caption reads: *"MovieRoll default clip, engine `<FINAL sha>`, 864x480, 81 frames at 24 fps, seed N, prompt 'a red ball bouncing on a wooden table', default lane (F16 weights, F16 block attention, KV `<F16 or F32 from the log>`)."* The every-10th PNGs stay in `$S/runs/m4-s<seed>/every10/` for a closer look on request.

## M2 (b): Vulkan on released weights (last of the main jobs; M2a and M2b expected 10 min, M2c and M2d about 45 to 60 min; approved)

**M2a: the tiny-config Vulkan facts (synthetic weights; gated; expected 3 to 5 min; budget 15 min).** Six facts:

- `MovieRollSamplerVulkanTests`: 1, the whole sampler against the CPU
- `MovieRollStreamingVulkanTests`: 4, the encode, the denoise, and the recompute with five chunks and with one
- `MovieRollVulkanTests`: 1, the decode

They passed on the PC's 3060 on 2026-11-27 and have never run on the box.

```
bash $S/gate.sh && cd $S/wt-final && timeout 900 systemd-run --user --scope -p MemoryMax=54G -p MemorySwapMax=0 /usr/bin/time -v \
  dotnet test tests/HartsyInference.Diffusion.Tests/HartsyInference.Diffusion.Tests.csproj -c Release -f net10.0 --no-build \
  --filter "FullyQualifiedName~MovieRoll&FullyQualifiedName~Vulkan" --logger "console;verbosity=detailed" > $S/m2a.log 2>&1; \
grep -E "Passed|Failed|Skipped|MAX_ERR|D2H_SYNCS|Total tests|device" $S/m2a.log | tail -20
```

The facts have no environment gate: each opens `new VulkanBackend()`, the device Vulkan ranks first, expected to be the 4090. Their only skip is `SKIPPED: no usable Vulkan device (...)`.

Pass: 6 passed, 0 skipped. A skip is reported with its reason line. A count other than 6 is reported with the test names; the filter matches by name, so main may have added or renamed facts.

**M2b: the released file on Vulkan, expected to be refused (gated; expected 1 to 3 min; budget 10 min).**

```
bash $S/gate.sh && bash $S/run.sh m2-vk-f32file 600 $DLL_FINAL video "$PROMPT" -m movieroll -b vulkan --width 480 --height 272 --frames 33 --seed 7 $COMMON; \
grep -iE "vulkan|cannot run|usable" $S/runs/m2-vk-f32file/log | head -8
```

Pass: a non-zero exit with "MovieRoll cannot run on Vulkan ... the weights take 33.x GB (held at its FP32 load dtype; the F16 cast is CUDA only). The device has N GB usable of 24.x GB". No DiT conversion and no GPU memory growth beyond about 1 GB. Report the device the log names; it is the device Vulkan ranked first, expected to be the 4090. A run that does not refuse is a finding: stop and report.

**M2c (approved): an F16 copy of the DiT (no GPU; expected 8 to 15 min; budget 40 min; writes 16.6 GB under `$S`).** CheckpointRepacker casts with round-to-nearest-even, as the CUDA load does when it casts the released F32 file to F16. M2d's B1 to B2 pair checks that the copy gives the same clip on CUDA.

```
mkdir -p $S/dit-f16 $S/mr-root-f16/Stable-Diffusion/MovieRoll/distilled-t2v $S/mr-root-f16/text_encoders $S/mr-root-f16/HunyuanVideo-1.5/vae && cd $S && df -h / /mnt/model-storage && \
timeout 2400 systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 /usr/bin/time -v dotnet $REPACK \
  $M/Stable-Diffusion/movieroll-distilled-t2v-fp32.safetensors $S/dit-f16/movieroll-distilled-t2v-fp16.safetensors --no-metadata --dtype fp16 > $S/m2c.log 2>&1; \
echo "exit $?" >> $S/m2c.log; tail -4 $S/m2c.log; python3 $S/mr_tools.py header $S/dit-f16/movieroll-distilled-t2v-fp16.safetensors; \
ln -s $S/dit-f16/movieroll-distilled-t2v-fp16.safetensors $S/mr-root-f16/Stable-Diffusion/MovieRoll/distilled-t2v/model.safetensors; \
for p in text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors text_encoders/byt5_small_glyphxl_fp16.safetensors HunyuanVideo-1.5/vae/diffusion_pytorch_model.safetensors; do \
  ln -s $(readlink $S/mr-root/$p) $S/mr-root-f16/$p; done; find $S/mr-root-f16 -type l -exec ls -la {} \;
```

Pass: exit 0, and the header shows only F16 tensors (the same count as the F32 file in M0a) and about 16.6 GB.

**M2d (approved, after M2c): the same clip on CUDA and on Vulkan (each gated; 480x272, 33 frames, two chunks, so the KV cache is used; seed 7; cache pinned to F32; latents written).**

| Arm | Backend | DiT file | Block attention | Role |
|---|---|---|---|---|
| B1 | CUDA | released F32 (cast to F16 on load) | F32 (`numerics.movieRollAttentionF16=false`) | control: the copy changes nothing |
| B2 | CUDA | F16 copy | F32 | **reference R** |
| B3 | CUDA | F16 copy | F16 (product default) | yardstick: the product's own accepted lane change |
| B4 | Vulkan (the device ranked first) | F16 copy | F32 (Vulkan never narrows) | under test |

```
for A in "b1 $S/mr-root cuda false" "b2 $S/mr-root-f16 cuda false" "b3 $S/mr-root-f16 cuda true" "b4 $S/mr-root-f16 vulkan false"; do set -- $A; \
  if [ "$3" = cuda ]; then DEV="-b cuda --gpu 0"; else DEV="-b vulkan"; fi; \
  bash $S/gate.sh && bash $S/run.sh m2-$1 1800 $DLL_FINAL video "$PROMPT" -m movieroll $DEV --width 480 --height 272 --frames 33 --seed 7 \
    --set paths.modelsRoot=$2 --set paths.sideModelAutofetch=false --set paths.allowDownloads=false --set diagnostics.logLevel=Info \
    --set numerics.movieRollAttentionF16=$4 --set vram.movieRollKv=f32 --set diagnostics.movieRollDumpLatents=$S/runs/m2-$1/latents.safetensors \
  || { echo "m2-$1 not run or failed: stopping M2d here"; break; }; done
cd $S/runs && for P in "m2-b1 m2-b2" "m2-b2 m2-b3" "m2-b2 m2-b4"; do set -- $P; echo "== $1 vs $2"; \
  python3 $S/mr_tools.py latents $1/latents.safetensors $2/latents.safetensors; python3 $S/mr_tools.py diff $1/out $2/out | tail -1; done | tee m2d-compare.log
```

The loop stops at the first arm whose gate refuses or whose run fails. Re-run the remaining arms by hand with the same lines, never reusing a tag.

The bound for B4, fixed before the run. Vulkan and CUDA's exact lane both do F32 arithmetic on the same F16 weights, so they should differ by less than the product's own F16-attention lane differs from F32 attention. **Pass** when both of these hold:

- Latents: relative RMS of B4 against B2 is at most that of B3 against B2.
- Frames: the clip's mean of per-frame mean abs of B4 against B2 is at most that of B3 against B2.

Report the max abs as well. B1 against B2 is expected `identical True` and byte-identical frames. If not, report the numbers; B2 stays the reference.

If B4 is refused or runs out of memory, for example at the Qwen text encoder (its dtype is in M0a), report the stage and the line. Vulkan then cannot run MovieRoll's released model on a 24 GB card even from an F16 copy. That is the answer to (b), and nothing else is tried.

Also report for B2, B3 and B4: `Sampling took`, `VAE decode took`, wall, GPU peak of the device used (`gpu.csv`; for B4 check which index rose), and max RSS.

**3060 (optional):** if `vulkaninfo --summary` in M0a listed the devices, run M2b's line with `-b vulkan:<index of the 3060>` and `paths.modelsRoot=$S/mr-root-f16` under the tag `m2-vk-3060`. Expected: refused, because 16.6 GB does not fit 12 GB. Without vulkaninfo, skip it and say so.

## M1c (deferred, optional, last): the recompute at the model's size, 864x480, 449 frames (4090; expected 20 to 40 min, up to about 1 h; budget 60 min)

Run this only after M2, and only if M1a passed and the 4090 is free. The default 81-frame clip already peaks at about 24.0 GB, and this one has a larger cache (about 11.6 GB of F16 KV at 18 chunks, by the memory plan's formula), so most blocks will stream. If it is refused or runs out of memory, report the line; that is a result, not a failure of M1. The KV type is the product's own choice, not pinned.

```
bash $S/gate.sh && bash $S/run.sh m1-864x449 3600 $DLL_FINAL video "$PROMPT" -m movieroll -b cuda --gpu 0 --width 864 --height 480 --frames 449 --seed 7 $COMMON
cd $S/runs && python3 $S/mr_tools.py jumps m1-864x449/out 306 | tail -14
```

M1's P3 applies with the same bound. The GPU session sends the MP4 with M1a's caption at 864x480.

## Needs the user

1. **Look at the M4 clips and sheets (d)** and give the quality judgement:
   - Does the ball stay round and red, and does it bounce plausibly?
   - Do the pale scuffs, creases or streaks grow over the clip?
   - Are there seams or flicker at the chunk boundaries (frames 17 to 18, 33 to 34, 49 to 50, 65 to 66)?
   - Is the table and background steady?
   - Is any frame unusable?
2. **Look at the M3 crop sheets (c):** is there a dark cracked patch on the top row (before) at seeds 7 and 23, and none on the bottom row (after)?
3. **Look at the M1a clip and sheets (a)** (and M1c's, if it runs): does the scene carry on past 12.7 s (frame 306) without a flash, jump or reset?
4. **Parity of the recompute against upstream** on released weights needs the upstream reference again (the box's venv was removed, and no installs are approved). It stays open unless the user decides otherwise.
5. **Clean up `$S`** (worktrees, about 1 to 3 GB of runs, and the 16.6 GB F16 copy) when the user decides. No job deletes anything.

## Expected time per job (in run order)

| Job | Expected | Budget |
|---|---|---|
| M0 | 30 to 45 min (no GPU) | 75 min |
| M1 (M1a and M1b) | 20 to 25 min | 30 min per run |
| M3 | 30 to 40 min (six runs of about 4 to 5 min each, plus scans) | 20 min per run |
| M4 | 15 to 20 min | 20 min per run |
| M2 | M2a and M2b 5 to 15 min; M2c and M2d 45 to 60 min | M2a 15 min, M2b 10 min, M2c 40 min, each M2d arm 30 min |
| M1c (deferred, optional) | 20 to 40 min, up to about 1 h | 60 min |

Without M1c, that is about 2.5 to 3 hours, most of it on the 4090.
