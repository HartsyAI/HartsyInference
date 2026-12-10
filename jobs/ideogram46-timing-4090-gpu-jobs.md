# Ideogram 4.6: where the time goes, INT8 against bf16, RTX 4090 (GPU box job), written 2026-12-10

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/ideogram46-timing-4090-gpu-jobs.md`.

Approved by the manager session "Impliment New Models". It queues **after the box's current jobs**. **RTX 4090 only**: no 3060, no pod. For the GPU Agent
session only; the user types any further approval in that session's own chat. Run the steps as written. No code changes, no PR.

**Why.** The step times reported so far (about 370 ms for INT8, 185 ms for bf16) are wrong: the engine stopped its step timer before it waited for the
card, so they are the time to queue the work. 185 ms is below what the 4090 can compute for this model. The pin below measures each step to its end and
logs the time of each stage. The job answers two questions:
1. Is INT8 really slower per step than bf16, and does the engine's wider gate for its fused INT8 kernel help?
2. What is the 116 s of a cold bf16 run made of?

## Stop rule: weights

Nothing is downloaded. All paths are under `/mnt/model-storage/Models`, and the sha256 values are in `jobs/ideogram46-real-4090-gpu-jobs.md`:
`Stable-Diffusion/Ideogram4/ideogram_4.6_int8_convrot.safetensors`, `diffusion_models/ideogram_4.6_bf16.safetensors`,
`text_encoders/qwen3vl_8b_int8_convrot.safetensors`, `VAE/Flux/flux2-vae.safetensors`. If one is missing, stop and report.

## Code

Pin **`27163b2f77dbd5c771b4bc7df53ba3fee81524f6`** on `origin/hartsy/ideogram46-real-weights` (#1767). Reuse the worktree of the real-weights job:

```
git -C <repo> fetch origin hartsy/ideogram46-real-weights manager/gpu-box-jobs
git -C <repo>/.claude/worktrees/ideogram46-real checkout --detach 27163b2f77dbd5c771b4bc7df53ba3fee81524f6
cd <repo>/.claude/worktrees/ideogram46-real && git rev-parse HEAD && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
```

## Gate and budget

The same card check, lock and marker rules as the real-weights job (4090 idle: under 3.5 GB used, under 15% busy, no other `HartsyInference.Cli`). Hard
`timeout 600` per run; the whole job stops at 40 minutes, the build not counted. No other heavy disk or GPU work should run beside it.

## The runs

```
R=<repo>; G=<4090 index>
O=/mnt/model-storage/outputs/ideogram46-timing; M=/mnt/model-storage/Models; mkdir -p $O && cd $O
git -C $R show origin/manager/gpu-box-jobs:jobs/ideogram46-real-p0.json > $O/p0.json; echo '{}' > $O/empty.json
INT8=$M/Stable-Diffusion/Ideogram4/ideogram_4.6_int8_convrot.safetensors; BF16=$M/diffusion_models/ideogram_4.6_bf16.safetensors

# run <name> <full path of the transformer> [extra CLI arguments]
run() {
  local name=$1 file=$2; shift 2
  [ -f "$file" ] || { echo "$name: MISSING FILE $file" | tee -a $O/summary.txt; return 8; }
  local used util try
  for try in 1 2 3 4 5 6; do
    IFS=', ' read -r used util < <(nvidia-smi -i $G --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    [ "$used" -lt 3500 ] && [ "$util" -lt 15 ] && ! ps -C dotnet -o args= | grep -q HartsyInference.Cli && break
    [ $try = 6 ] && { echo "$name: card busy ($used MiB, $util%)" | tee -a $O/summary.txt; return 9; }
    sleep 10
  done
  local start=$(date +%s)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G timeout 600 dotnet \
    $R/.claude/worktrees/ideogram46-real/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll image "$(cat p0.json)" \
    -m ideogram4.6-dev --model-path "$file" -b cuda --width 1024 --height 1024 --seed 4201 --settings-file $O/empty.json \
    --set diagnostics.logLevel=Info --set paths.modelsRoot=$M --set paths.allowDownloads=false --set paths.sideModelAutofetch=false "$@" \
    -o $O/$name < /dev/null 2>&1 | tee $O/$name.log
  local code=${PIPESTATUS[0]}
  if [ "$code" = 0 ] && ! grep -q "Loading transformer.*: $(basename "$file")" $O/$name.log; then echo "$name: WRONG FILE" | tee -a $O/summary.txt; code=7; fi
  echo "$name exit $code wall $(( $(date +%s) - start ))s $(grep -o 'stages: .*' $O/$name.log | tail -1)" | tee -a $O/summary.txt
  return $code
}

for i in 1 2 3; do run bf16_$i $BF16; done
for i in 1 2 3; do run int8_$i $INT8; done
for i in 1 2; do run int8_wide_$i $INT8 --set numerics.int8MmaWideGate=true; done
run bf16_f32 $BF16 --set numerics.ditF16=false
run int8_f32 $INT8 --set numerics.ditF16=false
grep -h "\] step \|\[VRAM\]" bf16_3.log int8_3.log int8_wide_2.log
```

The first run of each file shows the cost of reading it from disk if it is not in the page cache; the later ones show the rest. Do not drop caches.

## What to record and send

- `summary.txt` in full, and the `[Ideogram4] step n/12 ... ms` lines of `bf16_3`, `int8_3` and `int8_wide_2`. Step 1 includes one-time setup; give the mean
  of steps 2 to 12.
- The `[VRAM] Ideogram4/denoise` line of one run per file.
- The pixel md5 of `int8_3` and `int8_wide_2` (`pngmd5.py` in `jobs/ideogram46-4090-gpu-jobs.md`): the wider gate should not change the picture, or only its last
  bits. If the md5s differ, send both images.
- The read speed of the disk during `bf16_1`, if `iostat` or the box's monitoring shows it.

Send the numbers to the session that messaged you this job. If you cannot reach it, message the manager session "Impliment New Models" (id
`local_6353515f-62b1-4741-90dc-94deb90bfd2e`). Results stay on the box unless the user approves a push there.
