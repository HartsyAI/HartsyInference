# Ideogram 4 on the 4090: main against the Ideogram 4.6 branch, and INT8 with F16 on and off (GPU box job), written 2026-12-10

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/ideogram46-4090-gpu-jobs.md`.
The two prompts are `jobs/ideogram46-ab-p0.json` and `jobs/ideogram46-ab-p1.json` on the same branch.

Approved by the manager session "Impliment New Models". It queues **after the box's current jobs**. **RTX 4090 only**: no 3060, no pod.
For the GPU Agent session only; the user types any further approval in that session's own chat. Run the steps as written. Where a value
is to be read from the box, read it and report it; do not guess. No code changes, no PR.

**What it answers.**
- **Job 1 (gates a merge).** PRs #1742 and #1749 add Ideogram 4.6 and change code that plain Ideogram 4 also runs through: the input
  embedding, and the pipeline's second transformer, which is now optional. Does Ideogram 4 still make the same image, pixel for pixel,
  as `main`?
- **Job 2 (a diagnosis).** The INT8 layers appear to ignore a 1/64 output scale that the F16 path relies on to stay in range. Does that
  break Ideogram 4 INT8 on CUDA? Ideogram 4.6 INT8 has the same block layout, so the answer predicts whether 4.6 INT8 is affected.

This job runs Ideogram **4**, not 4.6. The 4.6 weights are gated and are not needed. No parity with the Python reference is claimed.

## Stop rule: weights

**Download nothing.** The CLI fetches missing files unasked, so check every file first, and keep the two `--set paths.*` download
switches in every command. All paths are under `/mnt/model-storage/Models`:

| File | sha256 | Needed for |
|---|---|---|
| `Stable-Diffusion/Ideogram4/ideogram4_fp8_scaled.safetensors` | `49a946f1b0f8bcf5eab7d3b1ecc7b453c104e034cb1b592032745692724bd306` | Job 1 |
| `Stable-Diffusion/Ideogram4/ideogram4_unconditional_fp8_scaled.safetensors` | `9b359007dae162cca7591d00868feea733eb7c56e56e3a214a4d5a9a2a07cd60` | both |
| `text_encoders/Ideogram4/qwen3vl_8b_fp8_scaled.safetensors` | `4ba424cf62e51392e4d1a39933e803706f4e823c1065f36aaf149c6453f66bcd` | both |
| `VAE/Flux/flux2-vae.safetensors` | `d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5` | both |
| `Stable-Diffusion/Ideogram4/ideogram4_int8_convrot.safetensors` | `a9164002943463b4c7b2abd88c82a488c088acc35762651e4d8604d6ce4a163d` | Job 2 only |

```
cd /mnt/model-storage/Models && sha256sum Stable-Diffusion/Ideogram4/*.safetensors text_encoders/Ideogram4/*.safetensors VAE/Flux/flux2-vae.safetensors
```

- **A file is at another path with the right sha256:** symlink it to the path above and say so. Look with
  `find -L /mnt/model-storage/Models \( -iname '*ideogram4*' -o -iname 'qwen3vl_8b*' -o -iname 'flux2-vae*' \)`.
- **One of the first four is missing or has another sha256:** stop and report what is there. Run nothing.
- **Only the INT8 file is missing or wrong:** run Job 1, skip Job 2, and say so.

## Code: two builds

| Arm | Commit | Branch |
|---|---|---|
| `main` | `902f827c7729e2031e5eebfa96ffe109c411e096` | origin/main, the base of both PRs |
| `branch` | `018ec32dafc9a56ccfcc59788a0d9b0c10195224` | origin/hartsy/ideogram46-pipeline (#1749 head, contains #1742) |

```
git -C <repo> fetch origin main hartsy/ideogram46-pipeline manager/gpu-box-jobs
git -C <repo> worktree add --detach <repo>/.claude/worktrees/ideogram46-main 902f827c7729e2031e5eebfa96ffe109c411e096
git -C <repo> worktree add --detach <repo>/.claude/worktrees/ideogram46-branch 018ec32dafc9a56ccfcc59788a0d9b0c10195224
for a in main branch; do (cd <repo>/.claude/worktrees/ideogram46-$a && git rev-parse HEAD && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release) || break; done
```

Record both `git rev-parse HEAD` lines. If a build fails, stop and report it. Use these exact commits even if the branches have moved.

## Gate and budget

- **Card:** the RTX 4090 only. Find its index with
  `nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv`, and run with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<that index>`. It must be idle: under 3.5 GB used, utilisation under 15%, no other
  `HartsyInference.Cli`. The launch function below checks this in the same command as the launch.
- **Lock:** `mkdir <repo>/.claude/gpu-lock.d`, then a marker
  `echo "GPU Agent ideogram46 $(date)" > <repo>/.claude/gpu-lock.d/gpu-agent`. Remove the marker and `rmdir` the folder when the job
  ends or dies.
- **Budget:** hard `timeout 900` on each run. The whole job, builds included, stops at 150 minutes. If a run passes its timeout, stop
  and report its log and step times.
- **If time is short:** if the first full run takes more than 8 minutes, run prompt p0 only in both jobs and say so.

## Setup

Set `R`, `G` and check the rest. Everything is written under `/mnt/model-storage/outputs/ideogram46-ab/`.

```
R=<repo>; G=<4090 index>
O=/mnt/model-storage/outputs/ideogram46-ab; M=/mnt/model-storage/Models
mkdir -p $O && cd $O
for p in 0 1; do git -C $R show origin/manager/gpu-box-jobs:jobs/ideogram46-ab-p$p.json > $O/p$p.json; done
echo '{}' > $O/empty.json
sha256sum $O/p0.json $O/p1.json
# 6b2ea5fe129ba79ba5b1441449865883bb10fa20ea391653f08bed97053d69d9  p0.json
# 96bf03e856d07af5294383b59063a9f8ad8da72c25f8690edcc0ac013338a276  p1.json

cat > $O/pngmd5.py <<'PY'
import hashlib, struct, sys, zlib
for path in sys.argv[1:]:
    data, at, idat, head = open(path, "rb").read(), 8, b"", b""
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        if kind == b"IHDR": head = body
        if kind == b"IDAT": idat += body
        at += size + 12
    raw = zlib.decompress(idat)
    print(hashlib.md5(head + raw).hexdigest(), "%dx%d" % struct.unpack(">II", head[:8]), path)
PY

# run <name> <arm> <prompt 0|1> <conditional file> <steps> [extra CLI arguments]
run() {
  local name=$1 arm=$2 p=$3 file=$4 steps=$5; shift 5
  [ -f "$M/Stable-Diffusion/Ideogram4/$file" ] || { echo "$name: MISSING FILE $M/Stable-Diffusion/Ideogram4/$file" | tee -a $O/summary.txt; return 8; }   # a missing path would run the catalog's own file
  local used util try
  for try in 1 2 3 4 5 6; do   # up to a minute for the previous run to leave the card
    IFS=', ' read -r used util < <(nvidia-smi -i $G --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    [ "$used" -lt 3500 ] && [ "$util" -lt 15 ] && ! ps -C dotnet -o args= | grep -q HartsyInference.Cli && break
    [ $try = 6 ] && { echo "$name: card busy ($used MiB, $util%)" | tee -a $O/summary.txt; return 9; }
    sleep 10
  done
  nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > $O/$name.vram & local watch=$!
  local start=$(date +%s)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G timeout 900 dotnet \
    $R/.claude/worktrees/ideogram46-$arm/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll image "$(cat $O/p$p.json)" \
    -m ideogram4 --model-path $M/Stable-Diffusion/Ideogram4/$file -b cuda --width 1024 --height 1024 --steps $steps --seed 4201 \
    --settings-file $O/empty.json --set diagnostics.logLevel=Info --set paths.modelsRoot=$M --set paths.allowDownloads=false --set paths.sideModelAutofetch=false \
    --set vram.sdpaForceTiled=true --set numerics.sdpaTile=256 "$@" -o $O/$name < /dev/null 2>&1 | tee $O/$name.log
  local code=${PIPESTATUS[0]}; kill $watch
  # The log has to name the file this run asked for; a wrong file fails the run.
  if [ "$code" = 0 ] && ! grep -q "Loading .*transformer.*: $file" $O/$name.log; then echo "$name: WRONG FILE, not $file" | tee -a $O/summary.txt; code=7; fi
  echo "$name exit $code wall $(( $(date +%s) - start ))s peak $(sort -n $O/$name.vram | tail -1) MiB" | tee -a $O/summary.txt
  find $O/$name -name '*.png' -exec python3 -I $O/pngmd5.py {} + 2>/dev/null | tee -a $O/summary.txt
  return $code
}
```

`pngmd5.py` uses the standard library only (no installs). It hashes the decoded image rows, because the PNG file itself carries metadata that
can differ between runs. `-o` is a folder. `empty.json` keeps the box's own settings out of the runs. The two `sdpa` settings fix the
attention tile size, which otherwise follows free VRAM and can change the last bits.

## Dry run

```
run dry branch 0 ideogram4_fp8_scaled.safetensors 2
```

It only has to exit 0 and write a PNG (2 steps look rough). If it does not, stop and report the log.

## Job 1: main against branch

Both arms, two prompts, two repetitions, alternating, 8 images:

```
F=ideogram4_fp8_scaled.safetensors
for rep in 1 2; do for p in 0 1; do for arm in main branch; do run j1_${arm}_p${p}_r${rep} $arm $p $F 20 || break 3; done; done; done
```

The expectation, stated before the run: **all four pixel md5s of a prompt are equal.**

| What you see | What it means |
|---|---|
| All four equal | PASS |
| The two `main` runs are equal, and a `branch` run differs | FAIL: the branch changed Ideogram 4. Report it, then go on to Job 2 |
| A run fails or the card is busy | The loop stops. Report the log; do not start Job 2 until it is explained |
| The two `main` runs differ from each other | Not decidable by md5: `main` itself does not repeat. Say so and send all four images |

## Job 2: INT8 with F16 on and off (`branch` arm only)

The conditional transformer is the INT8 file; the unconditional one stays FP8. The first line of each pair is the default, the second
turns the F16 activations off:

```
I=ideogram4_int8_convrot.safetensors
for p in 0 1; do
  run j2_f16_p$p branch $p $I 20
  run j2_f32_p$p branch $p $I 20 --set numerics.ditF16=false
done
```

A failed run is a result here, not a reason to stop: keep the log and go on. There is no pass or fail. Report for each run whether an
image came out, whether it is a normal picture or black, noisy or wrong, and every log line that has `NaN`, `Inf`, `non-finite`,
`uniform` or `black` in it.

If `j2_f32` runs out of memory, report that and do not change any setting to make it fit.

## What to record and send

**Table,** one row per run: name, exit code, pixel md5, wall clock, time per denoise step (mean of steps 2 onward, from the
`denoise [n/20] ... ms` lines), and peak VRAM from `summary.txt`. Add the idle VRAM of the card before the first run.

**Answers, in words:**
1. Job 1: pixel-identical, yes or no, for p0 and for p1, with the md5s.
2. Job 1: is `branch` slower or faster than `main`, per step and in wall clock? The first run after a build also reads the weights from
   disk, so compare the second repetitions.
3. Job 2: does the default (F16) give a good image, and does F16 off give a good image?

**Show the user** (SendUserFile, one-line caption each: run, weights, F16 on or off, steps, wall clock): the `main` and `branch` images of
repetition 2 for both prompts, and all Job 2 images.

Send the numbers and paths to the session that messaged you this job (reply to that message). If you cannot reach it, message the manager
session "Impliment New Models" (id `local_6353515f-62b1-4741-90dc-94deb90bfd2e`).

Results go to the branch `box/ideogram46-ab-results` as one commit with no force: `summary.txt`, the logs, the report, and the PNGs.

Say what you did not check. No quality or parity claim comes from a good-looking picture. Leave both worktrees in place until the
manager says the PRs are merged.
