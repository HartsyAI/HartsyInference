# Duo v1 B8 Realization int8 repack: GPU-box jobs (RTX 4090), written 2026-12-04

Nothing here has run. Send through the manager to the GPU test session; the user types any approval in that session's own chat. No pods, no
downloads, no installs (the scripts below are standard-library Python 3 and bash), nothing deleted. Everything this writes goes under
`/mnt/model-storage/scratch/duo-quant/` (`$S`), except the build, which is a worktree in the box's existing repo checkout. Nothing on `/` outside
the repo worktree.

**Engine code:** PR branch `feat/duo-dit-quant`, head `0c0e1bb21593befa57c9b709e5ce05a1e7b48fec` (record `git rev-parse HEAD` in every report; a
later head replaces it only on the manager's word). The branch carries main `a8ed337b9` (merged in) and does not contain PR #1620 (decode fit), so sizes above
448x640 are out of scope here.

**What the jobs measure.** The int8 ConvRot repack of the merged Realization DiT (`DuoRepack quantize`, about 21.0 GB on disk in place of the 40.2 GB BF16
`--drop-adaln` merge, recorded as 38 GB in JOB B1, which is GiB; about 22.6 GB of weights in memory against 42.0 GB) on the 1.2 causal and distilled releases: per-step time, GPU peak, host RSS, page-cache reads and load time, against the BF16
numbers in `docs/Research/DUO_V1_WEIGHTS.md` (JOB B1, B1b, B1c, B1d); then a 6-block rollout's frames against the BF16 merge-at-load run of the same
inputs, where CUDA's int8 activation quantization and the drift over 50 trained blocks show (the CPU tests could measure neither). **The run-folder
inputs are random draws: no picture is quality evidence, and nothing here is parity.**

## Acceptance bound for Q6 (set before any run; do not change it after seeing results)

Frames of the int8 run against the BF16 merge-at-load run of the same run folder, 320x384, 6 blocks (102 frames), 2 steps, window 34 frames, in
0..255 RGB levels:

- **Block 0 (frames 1-17): mean absolute difference ≤ 8 levels.**
- **Drift: block 5 (frames 86-102) mean absolute difference ≤ 2 × block 0's.**

Both must hold to call the repack acceptable for the causal release at 2 steps. The maximum absolute difference and the soundtrack difference are
reported without a bound. A failure is reported as measured and the bound is not moved; the next step is then Q7 or a decision by the user.

## Rules (every job)

- One job at a time. `df -h / /mnt/model-storage` and the GPU gate (GPU 0 under 1,500 MiB used and no compute process; the command prints `GPU free`
  before it launches anything) are in the **same command** as the launch. Everything after the gate is inside the `if`, so a busy GPU launches
  nothing and kills nothing.
- `CUDA_VISIBLE_DEVICES=0`. Host cap `systemd-run --user --scope -p MemoryMax=<cap> -p MemorySwapMax=0` (the session's usual form if this one is
  refused): **40G** for the repacks and the int8 runs (B1c's cap for the merged route), **54G** for the BF16 merge-at-load runs (as JOB B1d).
- Hard budget per run with `timeout` (given per job). A run past it is stopped; report how far its log got.
- `/usr/bin/time -v` around every `dotnet`, and the sampler below on the dotnet PID.
- `vram.noAutopromote=true` and `paths.allowDownloads=false` on every CLI run.
- A missing input is reported, not fetched or rebuilt.

Set once per shell (the session knows `$REPO`, the box's HartsyInference checkout; over SSH `dotnet` may need its PATH set as in the earlier jobs):

```
S=/mnt/model-storage/scratch/duo-quant
WT=$REPO/.claude/worktrees/duo-quant
CLI=$WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll
REPACK=$WT/tools/DuoRepack/bin/Release/net10.0/DuoRepack.dll
```

Gate (a job that says "gated" pastes its lines in place of `<job lines>`):

```
cd $S && df -h / /mnt/model-storage && U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) && echo "GPU0 used $U MiB" \
 && nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; \
if [ -n "$U" ] && [ "$U" -lt 1500 ] && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then echo "GPU free"; \
  <job lines>; \
else echo "GPU busy ($U MiB used): not launched"; fi
```

Sampler (written in Q1; started in the background before each launch and stopped after): every 2 s, the newest process matching a pattern:
`VmRSS`/`VmHWM`/`RssAnon`/`RssFile`, its cgroup's `memory.current` and `file` bytes, the cumulative read sectors of `md0`, and GPU 0's memory.

```
cat > $S/sampler.sh <<'EOF'
#!/bin/bash
# usage: sampler.sh <log> <pattern>; samples the newest process matching <pattern> every 2 s until killed
while true; do
  P=$(pgrep -n -f "$2")
  if [ -n "$P" ] && [ -r /proc/$P/status ]; then
    CG=/sys/fs/cgroup$(sed -n 's/^0:://p' /proc/$P/cgroup)
    echo "$(date +%T) pid=$P $(grep -E '^(VmRSS|VmHWM|RssAnon|RssFile)' /proc/$P/status | tr -s ' \t' ' ' | tr '\n' ' ')" \
      "cg_current=$(cat $CG/memory.current 2>/dev/null) cg_file=$(awk '$1=="file"{print $2}' $CG/memory.stat 2>/dev/null)" \
      "md0_read_sectors=$(awk '$3=="md0"{print $6}' /proc/diskstats) gpu0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)"
  fi
  sleep 2
done >> "$1"
EOF
chmod +x $S/sampler.sh
```

## Q0 Inputs (no GPU, writes only `$S/q0-ls.log`; budget 5 min)

The jobs reuse the BF16 `--drop-adaln` merges and table files made for JOB B1b and the 1.2 causal release folder of JOB B1d. Their exact paths
are not recorded in the docs, so list them and **stop**; the manager fills the four variables below from the listing before Q2.

```
mkdir -p $S && df -h / /mnt/model-storage && ls -la /mnt/model-storage/scratch/ /mnt/model-storage/scratch/duo-b1/ 2>&1 | tee $S/q0-ls.log; \
for m in $(find /mnt/model-storage/scratch/duo-b1 -maxdepth 4 -name duo-repack-manifest.json 2>/dev/null); do \
  echo "== $m"; grep -E '"(tool|drop_adaln|family|lora_sha256)"' $m; done 2>&1 | tee -a $S/q0-ls.log; \
for r in $(find /mnt/model-storage/scratch/duo-b1 -maxdepth 2 -type d -name realization 2>/dev/null); do \
  echo "== $r"; ls -la $r $r/adaln_tables 2>&1; done | tee -a $S/q0-ls.log
```

Fill from the listing. Each merge must show `"tool": "DuoRepack merge"` and `"drop_adaln": "true"`, and its `lora_sha256` must be the release's
(pins table of `DUO_V1_WEIGHTS.md`: 1.2 causal `05332963…88a7`, distilled `27b0188a…5bd4`). Each release folder must hold
`realization/dcp/` and `realization/adaln_tables/duo_adaln_tables.safetensors` (51 times causal, 5 distilled; written with `backbone_identity`) and
`codec/`. `R12` must also hold `realization/backbone` and **no** `realization/merged` (Q6's BF16 run is the merge-at-load route; its log must
read `merged 317 LoRA modules`).

```
M12=<folder of the 1.2 causal --drop-adaln merge>          # lora_sha256 05332963...
MD=<folder of the distilled --drop-adaln merge>             # lora_sha256 27b0188a...
R12=/mnt/model-storage/scratch/duo-b1/rel-1.2-causal        # the merge-at-load release of JOB B1d
RD=<the distilled release folder of JOB B1b>                # distilled dcp, 5-time tables, codec
```

If a merge is missing or kept its `adaln_proj`, or a table file is missing, stop: rebuilding one is a separate ask (no job here rewrites anything
outside `$S`).

## Q1 Build the PR head (no GPU; budget 20 min)

```
mkdir -p $S && cd $REPO && df -h / /mnt/model-storage && git fetch origin main \
 && git worktree add $WT 0c0e1bb21593befa57c9b709e5ce05a1e7b48fec && cd $WT && git log -1 --format='%H %s' > $S/q1-head.txt \
 && timeout 1200 dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -c Release > $S/q1-build.log 2>&1 \
 && timeout 600 dotnet build tools/DuoRepack/DuoRepack.csproj -c Release >> $S/q1-build.log 2>&1; echo "exit $?" >> $S/q1-build.log; \
tail -3 $S/q1-build.log; ls -la $CLI $REPACK
```

Then write `$S/sampler.sh` (block above). Report the head SHA and the build tail.

## Q1b The int8 GEMM on the tiny model (gated; mandatory before Q4; budget 15 min)

The quant policy never widens an I8 weight on CUDA, so a `0 widened` line does not prove that the int8 GEMM ran. A weight that the resident int8
chain declines (a missing W8A8 or ConvRot kernel, an unsupported shape) is dequantized on the host on every call instead, which is correct but
slow. `DuoInt8GpuTests` runs the hidden-256 synthetic DiT of the CPU tests on CUDA three ways: BF16 weights, packed int8 and the same int8
dequantized beforehand. It requires the packed result to differ from the dequantized one (the int8 GEMM quantizes activations; the host fallback
would give the dequantized result exactly) and to stay within the CPU tests' bounds. It also prints a six-chunk drift on CUDA. It passed on the Windows PC's RTX 3060 on 2026-12-04 (packed against dequantized 5.07e-3, packed
against BF16 5.99e-3, rollout growth 1.07); the 4090 (sm_89) runs it again because its int8 GEMM may take another cuBLASLt route.

```
cd $WT && timeout 900 dotnet build tests/HartsyInference.Diffusion.Tests/HartsyInference.Diffusion.Tests.csproj -c Release > $S/q1b-build.log 2>&1; \
tail -2 $S/q1b-build.log
```

then the gate with these job lines:

```
cd $WT && CUDA_VISIBLE_DEVICES=0 timeout 600 dotnet test tests/HartsyInference.Diffusion.Tests/HartsyInference.Diffusion.Tests.csproj \
  -c Release --no-build --filter "FullyQualifiedName~DuoInt8GpuTests" --logger "console;verbosity=detailed" 2>&1 | tee $S/q1b.log | tail -20; cd $S
```

Pass: both tests passed (not skipped), with the line `first chunk on CUDA, relative L2 against BF16 weights: packed int8 ..., int8 dequantized
beforehand ...; packed against dequantized ...` and the CUDA rollout line. **If the packed-against-dequantized check fails, stop: the int8 runs
below would time the host-dequant path.** Report every printed line.

## Q2 The two int8 repacks (CPU only, no GPU gate; budget 40 min each)

Disk: about 21.0 GB each, 42 GB together, on `/mnt/model-storage`. The tool refuses an output inside the merge folder or a non-empty one and
creates the output only after its checks pass. Each reads its 38 GB merge once.

```
cd $S && df -h / /mnt/model-storage && for spec in "q12 $M12" "qd $MD"; do set -- $spec; \
 ($S/sampler.sh $S/$1-repack-mem.log DuoRepack.dll & echo $! > $S/sampler.pid); START=$(date +%s); \
 timeout 2400 systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 /usr/bin/time -v \
   dotnet $REPACK quantize --merged $2 --out $S/$1 > $S/$1-repack.log 2>&1; \
 echo "exit $? after $(( $(date +%s) - START )) s" >> $S/$1-repack.log; kill $(cat $S/sampler.pid); tail -4 $S/$1-repack.log; \
 du -sb $S/$1; grep -E '"(tool|quant|convrot_group|full_precision|lora_sha256|drop_adaln)"' $S/$1/duo-repack-manifest.json; done
```

Pass: exit 0; the log ends with `quantized 200 block linears to int8_tensorwise (ConvRot group 256, full precision unrotated: none); ... GB of
tensors`; about 21 GB each; the manifest's `lora_sha256` equal to its merge's. Report wall time, `Maximum resident set size` and `du -sb` for each.

## Q3 Release folders and run folders (CPU only; budget 5 min)

The int8 releases are new folders of symbolic links to the existing release files, with `realization/merged` pointing at the int8 repack (the
recipe reads `realization/merged` in place of the backbone, and refuses it unless its `lora_sha256` equals the hash of the release's own `dcp`):

```
cd $S && for spec in "rel-12-int8 $R12 $S/q12" "rel-d-int8 $RD $S/qd"; do set -- $spec; \
 mkdir -p $1/realization && ln -sfn $2/codec $1/codec && ln -sfn $2/realization/dcp $1/realization/dcp \
 && ln -sfn $2/realization/adaln_tables $1/realization/adaln_tables && ln -sfn $3 $1/realization/merged \
 && { [ -f $2/realization/complete.json ] && ln -sfn $2/realization/complete.json $1/realization/complete.json || true; } \
 && ls -laL $1 $1/realization $1/realization/adaln_tables; done
```

Run folders: J1's generator from `duo-decode-fit-gpu-jobs.md`, with the distilled re-noise added (`steps - 1` draws per block, laid out like the
initial noise, from the same seeded stream after the block's own noise):

```
cat > $S/make_duo_run.py <<'PYEOF'
import json, os, random, sys
from array import array

out, width, height = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
blocks = int(sys.argv[4]) if len(sys.argv) > 4 else 1
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
distilled = len(sys.argv) > 6 and sys.argv[6] == "distill"
tokens = (height // 32) * (width // 32)
rng = random.Random(1234)
os.makedirs(out, exist_ok=True)

def write(name, count):
    values = array("f", (rng.gauss(0.0, 1.0) for _ in range(count)))
    if sys.byteorder != "little":
        values.byteswap()
    with open(os.path.join(out, name), "wb") as handle:
        values.tofile(handle)

write("shared.bin", 64 * 5120)
write("reference.bin", tokens * 96)
entries = []
for block in range(blocks):
    write("body%d.bin" % block, 16 * 5120)
    write("video%d.bin" % block, 5 * tokens * 96)
    write("audio%d.bin" % block, 58 * 32)
    entry = {"bodyText": "body%d.bin" % block, "noiseVideo": "video%d.bin" % block, "noiseAudio": "audio%d.bin" % block}
    if distilled:
        write("rvideo%d.bin" % block, (steps - 1) * 5 * tokens * 96)
        write("raudio%d.bin" % block, (steps - 1) * 58 * 32)
        entry["renoiseVideo"] = "rvideo%d.bin" % block
        entry["renoiseAudio"] = "raudio%d.bin" % block
    entries.append(entry)
manifest = {"steps": steps, "shift": 5.0 if distilled else 1.0, "sharedText": "shared.bin", "referenceVideo": "reference.bin", "blocks": entries}
with open(os.path.join(out, "manifest.json"), "w") as handle:
    json.dump(manifest, handle)
print(out, width, height, "tokens", tokens, "blocks", blocks, "steps", steps, "distill" if distilled else "causal")
PYEOF
cd $S && for spec in "320 384 1 2 causal" "320 384 2 2 causal" "448 640 1 2 causal" "448 640 2 2 causal" "320 384 6 2 causal" "320 384 1 4 distill"; do \
 set -- $spec; timeout 300 python3 $S/make_duo_run.py $S/run-$1x$2-b$3-$5 $1 $2 $3 $4 $5; done > $S/q3.log 2>&1; cat $S/q3.log
```

The width comes first, as in J1, so `run-320x384-...` is 320 wide and 384 high, the size the earlier runs used.

## The run command (Q4 to Q7, gated)

Each run sets `REL` (release folder), `MODEL` (`duo-v1-2-causal` or `duo-v1-distill`), `W`, `H`, `F` (frames, 17 per block), `B` (blocks),
`KIND` (`causal` or `distill`), `STEPS`, `CAP` (`40G` int8, `54G` BF16 merge-at-load) and `TAG` first, then the gate with these job lines:

```
($S/sampler.sh $S/$TAG-mem.log "HartsyInference.Cli.dll video" & echo $! > $S/sampler.pid); \
 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -lms 500 > $S/$TAG-gpu.csv 2>&1 & SMI=$!; START=$(date +%s); \
 CUDA_VISIBLE_DEVICES=0 timeout 1800 systemd-run --user --scope -p MemoryMax=$CAP -p MemorySwapMax=0 /usr/bin/time -v \
  dotnet $CLI video -m $MODEL --model-path $REL --duo-run-folder $S/run-${W}x${H}-b$B-$KIND --frames $F --steps $STEPS -b cuda --gpu 0 \
  --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true \
  --width $W --height $H --duo-window-frames 34 --seed 1 -o $S/out-$TAG > $S/$TAG.log 2>&1; \
 echo "exit $? after $(( $(date +%s) - START )) s" >> $S/$TAG.log; kill $SMI $(cat $S/sampler.pid); \
 echo "GPU peak $(sort -n $S/$TAG-gpu.csv | tail -1) MiB" >> $S/$TAG.log; tail -4 $S/$TAG.log; \
 grep -E "Reading the|Quantized repack|AdaLN tables|DiT .* GB with reserve|merged 317|OOM|OutOfVram|Maximum resident|Elapsed" $S/$TAG.log
```

Report per run: exit and wall time, `Maximum resident set size`, GPU peak (MiB), the step times the CLI prints, the `[DuoRecipe]` lines
(`Reading the int8 quantized repack`, `Quantized repack: 200 int8 block linears, 0 widened ...`, the AdaLN tables line), the
`DiT ... GB with reserve ... resident|streaming` line, and from `$TAG-mem.log`: peak `RssAnon`, peak `RssFile`, peak `cg_file`, and the `md0`
bytes read (sectors × 512, last minus first) over the whole run and over the denoise steps. **Every int8 run must log `0 widened`.** A non-zero
count means the weights were widened on the host at load, so the timing is not the int8 GEMM's; report it and stop. (`0 widened` alone does not
show that the int8 GEMM ran on every call; Q1b checks that.)

## Q4 1.2 causal, int8, at the B1d sizes (budget 30 min per run)

In this order, each twice back to back (`a`, then `b`). Q2 has just written the repack, so its pages are probably still cached and both `a` and
`b` are expected warm; the `md0` reads say which state each run was in. The cold int8 datapoint is Q6's int8 run, which follows a 53 GB BF16
backbone read (label it by its `md0` reads, not by this expectation):

`REL=$S/rel-12-int8 MODEL=duo-v1-2-causal KIND=causal STEPS=2 CAP=40G`, then
- `W=320 H=384 F=17 B=1 TAG=q4-320x384-17f-a`, then `TAG=q4-320x384-17f-b`
- `W=320 H=384 F=34 B=2 TAG=q4-320x384-34f-a`, then `...-b`
- `W=448 H=640 F=17 B=1 TAG=q4-448x640-17f-a`, then `...-b`
- `W=448 H=640 F=34 B=2 TAG=q4-448x640-34f-a`, then `...-b`

Compare in the report with the BF16 figures already recorded (same release, other run-folder draws, so frames are not compared here). Merge-at-load,
JOB B1d: 320x384 at 5,210 ms per step, 15,812 MiB GPU, 54.43 GiB RSS, load to first denoise ≤ 281 s; 448x640 at 5,507 ms, 20,510 MiB, 54.81
GiB. BF16 merged route, JOB B1c: warm 11 to 15 s per step, cold about 140 s, 2.9 GiB RSS, load ≤ 51 s.

## Q5 Distilled release, int8 (budget 30 min per run)

`REL=$S/rel-d-int8 MODEL=duo-v1-distill KIND=distill STEPS=4 CAP=40G W=320 H=384 F=17 B=1`, twice: `TAG=q5-distill-17f-a`, then
`TAG=q5-distill-17f-b`. Then the BF16 merged route on the same run folder, for a frame comparison: `REL=$RD CAP=40G TAG=q5-distill-bf16-merged`.
Its denoise may be cold (about 140 s per step in B1c); the 1800 s budget covers 4 steps. Compare with Q6's script:
`python3 $S/frame_diff.py $S/out-q5-distill-bf16-merged $S/out-q5-distill-17f-b 17`. No bound for this pair; report the numbers.

## Q6 Drift: 6 blocks (102 frames) at 320x384, int8 against BF16 merge-at-load (budget 30 min per run)

Same run folder (`run-320x384-b6-causal`) for both:

1. BF16 merge-at-load: `REL=$R12 MODEL=duo-v1-2-causal KIND=causal STEPS=2 CAP=54G W=320 H=384 F=102 B=6 TAG=q6-bf16-102f`
2. int8: `REL=$S/rel-12-int8 MODEL=duo-v1-2-causal KIND=causal STEPS=2 CAP=40G W=320 H=384 F=102 B=6 TAG=q6-int8-102f`

Then the comparison (CPU only; standard library; reads the CLI's 8-bit RGB PNG frames `frame_NNNN.png` and `audio.wav`, PCM16 or float32):

```
cat > $S/frame_diff.py <<'PYEOF'
import glob, os, struct, sys, zlib

def png_rgb(path):
    data = open(path, "rb").read()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    pos, idat, width, height, channels = 8, b"", 0, 0, 3
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        if kind == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and color in (2, 6) and interlace == 0, (path, depth, color, interlace)
            channels = 3 if color == 2 else 4
        elif kind == b"IDAT":
            idat += body
        pos += 12 + length
    raw, stride, out, prev = zlib.decompress(idat), width * channels, bytearray(), bytearray(width * channels)
    for row in range(height):
        f, line = raw[row * (stride + 1)], bytearray(raw[row * (stride + 1) + 1:(row + 1) * (stride + 1)])
        for i in range(stride):
            a = line[i - channels] if i >= channels else 0
            b, c = prev[i], (prev[i - channels] if i >= channels else 0)
            if f == 1: line[i] = (line[i] + a) & 255
            elif f == 2: line[i] = (line[i] + b) & 255
            elif f == 3: line[i] = (line[i] + ((a + b) >> 1)) & 255
            elif f == 4:
                p = a + b - c; pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                line[i] = (line[i] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out += line if channels == 3 else bytes(v for j, v in enumerate(line) if j % 4 != 3)
        prev = line
    return width, height, out

def wav(path):
    data = open(path, "rb").read()
    pos, fmt, samples = 12, None, None
    while pos + 8 <= len(data):
        kind, length = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        body = data[pos + 8:pos + 8 + length]
        if kind == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif kind == b"data":
            samples = body
        pos += 8 + length + (length & 1)
    code, bits = fmt[0], fmt[5]
    if bits == 32 and code in (3, 0xFFFE):
        return list(struct.unpack("<%df" % (len(samples) // 4), samples))
    assert bits == 16, fmt
    return [v / 32768.0 for v in struct.unpack("<%dh" % (len(samples) // 2), samples)]

a_dir, b_dir, per_block = sys.argv[1], sys.argv[2], int(sys.argv[3])
fa = sorted(glob.glob(os.path.join(a_dir, "**", "frame_*.png"), recursive=True))
fb = sorted(glob.glob(os.path.join(b_dir, "**", "frame_*.png"), recursive=True))
print("frames", len(fa), len(fb))
assert len(fa) == len(fb) and len(fa) > 0 and len(fa) % per_block == 0
for block in range(len(fa) // per_block):
    total, count, peak = 0, 0, 0
    for k in range(block * per_block, (block + 1) * per_block):
        _, _, x = png_rgb(fa[k]); _, _, y = png_rgb(fb[k])
        assert len(x) == len(y)
        for u, v in zip(x, y):
            d = abs(u - v); total += d; peak = max(peak, d)
        count += len(x)
    print("block %d frames %d-%d: mean abs %.3f levels, max abs %d" % (block, block * per_block + 1, (block + 1) * per_block, total / count, peak))
wa = glob.glob(os.path.join(a_dir, "**", "audio.wav"), recursive=True)
wb = glob.glob(os.path.join(b_dir, "**", "audio.wav"), recursive=True)
if wa and wb:
    x, y = wav(wa[0]), wav(wb[0])
    n = min(len(x), len(y))
    diffs = [abs(x[i] - y[i]) for i in range(n)]
    print("audio samples %d %d: mean abs %.3e, max abs %.3e" % (len(x), len(y), sum(diffs) / n, max(diffs)))
PYEOF
cd $S && timeout 1200 python3 $S/frame_diff.py $S/out-q6-bf16-102f $S/out-q6-int8-102f 17 | tee $S/q6-diff.log
```

Verdict against the bound at the top, with the numbers: block 0 mean abs ≤ 8 levels, block 5 mean abs ≤ 2 × block 0's. Also report each block's
line and the audio line.

## Q7 (only if Q6 fails, and only on the manager's word) Full-precision fc2

A second 1.2 repack with `--full-precision mlp.fc2` (fc2 stored unrotated; CUDA unpacks it on the device and runs a dense GEMM, so its
activations are not quantized) to `$S/q12-fp2` (Q2's command with `q12-fp2 $M12` and the flag), a release folder `rel-12-int8-fp2` as in Q3, and
Q6's int8 run on it (`TAG=q6-int8fp2-102f`) compared with the same BF16 run under the same bound. Disk: another 21 GB.

## Afterwards

Copy `$S/*.log`, `$S/*-gpu.csv`, `$S/*-mem.log` and `$S/q1-head.txt` to the session's evidence folder, and report one table: job, release, size,
frames, exit, wall s, load to first denoise s (an upper bound: the log is buffered), per-step s, GPU peak MiB, max RSS GiB, `md0` GB read during
denoise, `DiT ... resident|streaming`; then Q6's per-block lines with the verdict. Leave `$WT` and `$S` in place (about 42 GB in `$S`).
