# Duo 640x832 out-of-memory fix: GPU-box jobs (RTX 4090), written 2026-12-04

Nothing here has run. For the GPU test session only; the user types any approval in that session's own chat. No pods, no downloads, no
installs, no Python packages (the run-folder script below is standard library only). Everything this writes goes under
`/mnt/model-storage/scratch/duo-fit/`, except the build, which is a worktree inside the box's existing repo checkout. Nothing on the box is
deleted.

**What changed (PR branch `fix/duo-decode-fit`, head `777cac21722bcc9d44fb979563a0c18ebd324b3b`; if the PR has moved, build its head and say
which).** The 640x832 failure was in block 0's history commit, right after
the second step and before any decode: the commit held every transformer block's full keys and values and then a second, sliced copy,
beside about 10 GB of codec weights placed before the denoise. Now a commit slices each block's rows as the block finishes; the codec
weights are placed only around each round of decodes (a streamed DiT's weights and the pool are released first); and `DuoMemoryPlan` refuses
a run whose denoise or decode peak does not fit, before the merge, with the estimate against the free memory.

**What to look for in each log** (`grep -E "Memory plan|DiT .* GB with reserve|Device memory at a decode|OOM|OutOfVram|needs about|merged 317" <log>`):
- `[Duo] Memory plan at WxH: history ..., denoise peak ..., decode peak ... (codec weights ..., decode scratch ...); device free ...` once per run.
- `[Duo] Device memory at a decode (codec weights placed in N ms): free ...` once per round of decodes (two for one block, three for two
  blocks). The smallest free figure among these, the placement time (the codecs, about 10 GB, are now uploaded once per round instead of
  once per run) and the GPU peak are the numbers that matter.
- No `[CudaMemory] OOM` line in a run that passes.

## Rules (every job)

- Workdir and logs under `/mnt/model-storage/scratch/duo-fit/`. `df -h /` and the GPU gate are in the same command as the launch.
- GPU gate: start only when GPU 0 shows under 1,500 MiB used and no other compute process; the command prints `GPU free` before it launches.
- `CUDA_VISIBLE_DEVICES=0`, host memory capped at 54G as the earlier Duo jobs ran (`systemd-run --user --scope -p MemoryMax=54G`).
- Hard budget per run: `timeout 1800` (30 min). A run past it is stopped; report how far its log got.
- `vram.noAutopromote=true` and `paths.allowDownloads=false` on every run, as before.
- The release folder is the 1.2 causal one used before: `/mnt/model-storage/scratch/duo-b1/rel-1.2-causal` (merge-at-load route).

Set these once per shell (the session knows `$REPO`, the box's HartsyInference checkout):

```
S=/mnt/model-storage/scratch/duo-fit
WT=$REPO/.claude/worktrees/duo-fit
```

## J0 Build the PR head (budget 20 min)

```
mkdir -p $S && cd $REPO && df -h / && git fetch origin fix/duo-decode-fit \
 && git worktree add $WT 777cac21722bcc9d44fb979563a0c18ebd324b3b && cd $WT && git log -1 --format='%H %s' > $S/j0-head.txt \
 && timeout 1200 dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -c Release > $S/j0-build.log 2>&1; echo "exit $?" >> $S/j0-build.log; tail -3 $S/j0-build.log
```

(Over SSH, `dotnet` may need its PATH set as in the earlier jobs.) Report the head SHA and the build's last lines.

## J1 Run folders (CPU only, budget 5 min)

The generalized run-folder script: `tokens = (H/32)*(W/32)`; shared 64 and per block body 16 Intent rows of 5120; reference `tokens` rows of
96; per block video noise `5*tokens` rows of 96 and audio noise 58 rows of 32; standard normal draws from `random.Random(1234)`; causal
manifest (`steps` 2, `shift` 1.0, `sharedText`, `referenceVideo`, per block `bodyText`, `noiseVideo`, `noiseAudio`). The draws differ from
the earlier runs' script, so frames are not comparable with them (they are random inputs either way).

```
cat > $S/make_duo_run.py <<'PYEOF'
import json, os, random, sys
from array import array

out, width, height = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
blocks = int(sys.argv[4]) if len(sys.argv) > 4 else 1
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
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
    entries.append({"bodyText": "body%d.bin" % block, "noiseVideo": "video%d.bin" % block, "noiseAudio": "audio%d.bin" % block})
manifest = {"steps": steps, "shift": 1.0, "sharedText": "shared.bin", "referenceVideo": "reference.bin", "blocks": entries}
with open(os.path.join(out, "manifest.json"), "w") as handle:
    json.dump(manifest, handle)
print(out, width, height, "tokens", tokens, "blocks", blocks)
PYEOF
cd $S && df -h / && for spec in "640 832 1" "640 1024 1" "1024 1280 1" "320 384 1" "448 640 1" "320 384 2" "640 832 2" "640 1024 2"; do \
 set -- $spec; timeout 300 python3 $S/make_duo_run.py $S/run-$1x$2-b$3 $1 $2 $3; done > $S/j1.log 2>&1; cat $S/j1.log
```

## The run command (J2 to J6)

Each run is this command with `W`, `H`, `F` (17 or 34 frames), `B` (blocks, `F/17`) and `TAG` set first. It samples GPU 0's memory every
500 ms into `$TAG-gpu.csv` for the peak.

```
cd $S && df -h / | tail -1 && U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0) && echo "GPU0 used $U MiB" \
 && nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; \
if [ -n "$U" ] && [ "$U" -lt 1500 ]; then echo "GPU free"; \
 nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 -lms 500 > $S/$TAG-gpu.csv 2>&1 & SMI=$!; START=$(date +%s); \
 CUDA_VISIBLE_DEVICES=0 timeout 1800 systemd-run --user --scope -p MemoryMax=54G \
  dotnet $WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll video -m duo-v1-2-causal \
  --model-path /mnt/model-storage/scratch/duo-b1/rel-1.2-causal --duo-run-folder $S/run-${W}x${H}-b$B --frames $F --steps 2 -b cuda --gpu 0 \
  --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true \
  --width $W --height $H --duo-window-frames 34 --seed 1 -o $S/out-$TAG > $S/$TAG.log 2>&1; \
 echo "exit $? after $(( $(date +%s) - START )) s" >> $S/$TAG.log; kill $SMI; \
 echo "GPU peak $(sort -n $S/$TAG-gpu.csv | tail -1) MiB" >> $S/$TAG.log; tail -4 $S/$TAG.log; \
else echo "GPU busy ($U MiB used): not launched"; fi
```

Everything after the gate is inside the `if`, so a busy GPU launches nothing and kills nothing.

Report for each: exit code and wall time, GPU peak (MiB), the per-step times the CLI prints, the `Memory plan` line, every
`Device memory at a decode` line, any `OOM` line, and the output frame and audio files written.

## J2 640x832, one block (the size that failed)

`W=640 H=832 F=17 B=1 TAG=j2-640x832-17f`, then the run command. Pass: exit 0, 17 frames and `audio.wav` written, no `OOM` line. This
covers the commit that failed before (after step 2) and the decode peak: the last block is still committed, so the final decode runs beside
the whole 34-frame window of history (reference, shared rows and block 0).

## J3 640x1024, one block (the size the product wants)

`W=640 H=1024 F=17 B=1 TAG=j3-640x1024-17f`. Plan arithmetic only so far: the decode peak is about 0.5 GB under the free memory the 4090
reported, with no workspace tail on the decode side and the VAE's attention scores counted as if materialized. This run decides. Pass as J2.
If it runs out of memory, report the last 40 log lines: the decode estimate is then short and the plan must be fixed, not the size claimed.

## J4 1024x1280, the early refusal

`W=1024 H=1280 F=17 B=1 TAG=j4-1024x1280-refusal`. Pass: a non-zero exit within a few minutes (no 5-minute load), the log holds
`Duo at 1024x1280 needs about ... GB on the device at its decode peak and ... GB is available` and no `merged 317 LoRA modules` line (the
refusal comes before the merge). Report the wall time and the refusal line. A refusal that comes only after the merge (a `merged 317` line
first) means the CLI path did not carry the planned request to construction: report it, it is a bug in the fix.

## J5 the earlier passing sizes again (no regression)

Three runs, one after another, each with the run command:
- `W=320 H=384 F=17 B=1 TAG=j5a-320x384-17f` (before: GPU peak 15.8 GB, step about 5.2 s)
- `W=448 H=640 F=17 B=1 TAG=j5b-448x640-17f` (before: GPU peak 20.5 GB)
- `W=320 H=384 F=34 B=2 TAG=j5c-320x384-34f` (two blocks: eviction, a second commit and a decode round between the blocks)

The frames are not expected to be byte-identical to the earlier runs (other run-folder draws). Report per-step times, the codec placement
times and GPU peaks; the plan expects lower peaks than before (the codecs are off the card during the denoise and the commit holds one copy),
and a cost of one codec upload per round of decodes.

## J6 two blocks at the product sizes

J2 and J3 already decode beside a full window of history. Two blocks add what one does not: block 1's denoise against that history, the
eviction of block 0, a second commit, and a round of decodes between the blocks (three codec placements in all).
- `W=640 H=832 F=34 B=2 TAG=j6a-640x832-34f`
- `W=640 H=1024 F=34 B=2 TAG=j6b-640x1024-34f` (only if J3 passed)

Pass as J2, with 34 frames and two blocks of audio.

## Afterwards

Copy `$S/*.log`, `$S/*-gpu.csv` and `$S/j0-head.txt` to the evidence folder the session uses, and report the table: job, size, frames,
exit, wall s, per-step s, GPU peak MiB, smallest `Device memory at a decode` free MiB, refusal line (J4). Leave `$WT` and `$S` in place.
