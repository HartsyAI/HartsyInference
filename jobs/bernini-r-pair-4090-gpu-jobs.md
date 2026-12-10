# Bernini-R A14B pair on the 4090: memory, speed and real clips (GPU box job), written 2026-12-10

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/bernini-r-pair-4090-gpu-jobs.md`.

Asked for by the manager session "Impliment New Models" for draft PR #1738. It queues **after the box's current jobs**. **RTX 4090 only**:
no 3060, no pod. For the GPU Agent session only; the user types any approval, the download below included, in that session's own chat. Run
the steps as written. Where a value is to be read from the box, read it and report it; do not guess. No code changes, no PR.

**What it answers.** Bernini-R (ByteDance, Apache-2.0) is a video model on plain Wan 2.2 weights: a high-noise and a low-noise expert of
14.5 GB each. The engine keeps one expert on the card at a time and streams the blocks that do not fit.
1. What memory and step time does the pair take at 848x480, 81 frames? There is no measured figure yet.
2. Do a picture edit, a video edit, an edit with a reference picture and a text-to-video clip come out right on the released pair?

**Why the CLI and not SwarmUI.** The code is on a draft branch, SwarmUI has no class for this model yet, and runs 1 to 5 are memory and
step-time readings that need the engine's own log lines from a process with nothing else in it. Do not touch the live SwarmUI instance.

**Why the 4090.** On the PC's 12 GB RTX 3060 a 480x272, 17-frame, 4-step clip worked, but the PC has too little free system memory to keep
both experts cached, and the full size did not finish a step in 14 minutes.

## Stop rule: files

The CLI fetches missing files unasked, so check every file first and keep the two `--set paths.*` download switches in every command. All
weight paths are under `/mnt/model-storage/Models`.

**Expected to be missing on the box: ask the user for this fetch (31.1 GB and 13.6 MB).**

| File under `/mnt/model-storage/Models` | Bytes | sha256 | Source (Hugging Face, ungated, Apache-2.0) |
|---|---|---|---|
| `Stable-Diffusion/Wan/wan2.2_bernini_r_high_noise_fp8_scaled.safetensors` | 15,574,833,216 | `9ff3d7369da98f8eaf71045f7d0e99d5e344eea5e7dc934a930608786fe73f52` | `Comfy-Org/Bernini-R`, `diffusion_models/wan2.2_bernini_r_high_noise_fp8_scaled.safetensors` |
| `Stable-Diffusion/Wan/wan2.2_bernini_r_low_noise_fp8_scaled.safetensors` | 15,574,833,216 | `ce35c070f345c91abe43d6bf29b0eccb8687e4026fadc0e0a70a73c9afb7bbb3` | `Comfy-Org/Bernini-R`, `diffusion_models/wan2.2_bernini_r_low_noise_fp8_scaled.safetensors` |

Pin the repository to revision `f7fd9812e54095d0c511d5e7429e6d8f6acc381a`, for example
`https://huggingface.co/Comfy-Org/Bernini-R/resolve/f7fd9812e54095d0c511d5e7429e6d8f6acc381a/diffusion_models/<file>`.

Test media and prompts, from `https://raw.githubusercontent.com/bytedance/Bernini/e6c2cf11843470b08491745947abcba9c3c6b079/assets/testcases/<path>`
(Apache-2.0), into `/mnt/model-storage/outputs/bernini-r-pair/in/<path>`:

| Path | Bytes | sha256 |
|---|---|---|
| `t2v/t2v.json` | small | `814e20adf8e5c4a55cbf0479c46a3daba5ad448d74d73a8ad35677dd31e14084` |
| `i2i/i2i.json` | small | `967911df831ee72835d170c4e80b666f74241a2cf99ad8fce15db28c50d9e33f` |
| `i2i/source.png` | 2,887,189 | `e31099e4d036772090aa314e8e8ddc209c42291b080115e92d4a9584c6ac63a8` |
| `v2v/v2v_case1.json` | small | `e67993d8d232876055d632e64a2d172468ec7f86d196408b2440b084ed6d531f` |
| `v2v/source_case1.mp4` | 7,089,376 | `a1bf05d790e0b17caa82a0d179e383cf53c35a3fb7e0bbd7960f08d6e1fd4c85` |
| `rv2v/rv2v_case1.json` | small | `3c059754d37cacbacba2508be1b94ae511c0d2a50a59a14ec877844383c86749` |
| `rv2v/source_case1.mp4` | 3,462,707 | `486dc896f389b1dcc9bf719f70960fbe6936bd088a4b4a77040ad93529466c3e` |
| `rv2v/ref_case1.jpg` | 185,401 | `bfe19b3554b01d6a1c8d119e9435ac8405f4698a1e3d110167e10ee6bebd29c2` |

**Expected to be there already** (every Wan model uses them; source `Comfy-Org/Wan_2.1_ComfyUI_repackaged`):

| File under `/mnt/model-storage/Models` | Bytes | sha256 | Source path |
|---|---|---|---|
| `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors` | 6,735,906,897 | `c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68` | `split_files/text_encoders/` |
| `VAE/Wan/wan_2.1_vae.safetensors` | 253,815,318 | `2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b` | `split_files/vae/` |

- **A file is at another path with the right sha256:** symlink it to the path above and say so. Look with
  `find -L /mnt/model-storage/Models \( -iname '*bernini*' -o -iname 'umt5_xxl_fp8*' -o -iname 'wan_2.1_vae*' \)`.
- **Anything is missing or has another sha256, and the user has not approved fetching it:** stop and report what is there. Run nothing.
- **`ffmpeg` or `ffprobe` is not on PATH:** runs 1, 2 and 5 still work (frames only, no `video.mp4`). Skip runs 3 and 4 and say so. Install
  nothing.

## Code

PR #1738 (branch `feat/bernini-r`; the fetch below works after the branch is merged and deleted too), commit `2bff88fabcee8dcd512a40b7e6dda3d623759e70`. Use this exact commit even if the branch has moved.

```
git -C <repo> fetch origin refs/pull/1738/head manager/gpu-box-jobs
git -C <repo> worktree add --detach <repo>/.claude/worktrees/bernini-r-pair 2bff88fabcee8dcd512a40b7e6dda3d623759e70
cd <repo>/.claude/worktrees/bernini-r-pair && git rev-parse HEAD && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
```

Record the `git rev-parse HEAD` line. If the build fails, stop and report it.

## Gate and budget

- **Card:** the RTX 4090 only. Find its index with
  `nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv`, and run with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<that index>`. It must be idle: under 3.5 GB used, utilisation under 15%, no other
  `HartsyInference.Cli`. The launch function below checks this in the same command as the launch.
- **Disk:** `/` must have at least 10 GB free. The launch function checks it. Everything is written under
  `/mnt/model-storage/outputs/bernini-r-pair/`; nothing goes on the root volume outside the worktree.
- **System memory:** the job reads two 14.5 GB files. Record `free -g` before run 1.
- **Lock:** `mkdir <repo>/.claude/gpu-lock.d && echo "GPU Agent bernini-r-pair $(date)" > <repo>/.claude/gpu-lock.d/gpu-agent`. Remove the
  marker and `rmdir` the folder when the job ends or dies.
- **Budget:** each run has its own `timeout`. The whole job, build included and downloads not, stops at 210 minutes. If a run passes its
  timeout, report its log and step times and go to the next run.
- **If time is short:** run 1 alone answers question 1.

## Setup

```
R=<repo>; G=<4090 index>
W=$R/.claude/worktrees/bernini-r-pair; M=/mnt/model-storage/Models; O=/mnt/model-storage/outputs/bernini-r-pair; I=$O/in
mkdir -p $I/t2v $I/i2i $I/v2v $I/rv2v && cd $O && echo '{}' > $O/empty.json && free -g | tee $O/memory.txt
# The engine does not read progressive JPEG, which this one is.
[ -f $I/rv2v/ref_case1.png ] || ffmpeg -v error -i $I/rv2v/ref_case1.jpg $I/rv2v/ref_case1.png
prompt() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['prompt'])" $I/$1; }

# run <name> <timeout seconds> <prompt file> [extra CLI arguments]
run() {
  local name=$1 cap=$2 text; text=$(prompt $3); shift 3
  local used util try free
  free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  [ "$free" -ge 10 ] || { echo "$name: only ${free} GB free on /" | tee -a $O/summary.txt; return 8; }
  for try in 1 2 3 4 5 6; do   # up to a minute for the previous run to leave the card
    IFS=', ' read -r used util < <(nvidia-smi -i $G --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    [ "$used" -lt 3500 ] && [ "$util" -lt 15 ] && ! ps -C dotnet -o args= | grep -q HartsyInference.Cli && break
    [ $try = 6 ] && { echo "$name: card busy ($used MiB, $util%)" | tee -a $O/summary.txt; return 9; }
    sleep 10
  done
  nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > $O/$name.vram & local watch=$!
  local start=$(date +%s)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G timeout $cap dotnet \
    $W/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll video "$text" -m bernini-r-a14b -b cuda --seed 42 \
    --settings-file $O/empty.json --set paths.modelsRoot=$M --set paths.allowDownloads=false --set paths.sideModelAutofetch=false \
    --set diagnostics.logLevel=debug "$@" -o $O/$name < /dev/null > $O/$name.log 2>&1
  local code=$?; kill $watch
  echo "$name exit $code wall $(( $(date +%s) - start ))s idle $used MiB peak $(sort -n $O/$name.vram | tail -1) MiB" | tee -a $O/summary.txt
  grep -aE '\[VRAM\]|Wan in-context|\[Bernini-R\]|no free memory' $O/$name.log | cut -c1-400 | tee -a $O/summary.txt
  tr '\r' '\n' < $O/$name.log | grep -aoE 'denoise \[[0-9]+/[0-9]+\] +[0-9]+ ms' | tee $O/$name.steps | tail -3 | tee -a $O/summary.txt
  return $code
}

# mosaic <name>: five frames of a run side by side
mosaic() {
  local dir; dir=$(dirname "$(find $O/$1 -name 'frame_0001.png' | head -1)")
  local n=$(ls $dir/frame_*.png | wc -l); local every=$(( n > 4 ? (n - 1) / 4 : 1 ))
  ffmpeg -v error -y -i $dir/frame_%04d.png -vf "select='not(mod(n,$every))',scale=360:-2,tile=5x1" -frames:v 1 $O/$1-mosaic.png
}
```

`-o` is a folder. `empty.json` keeps the box's own settings out of the runs. The model's defaults are 848x480, 81 frames, 16 fps, 40 steps,
guidance 4 and shift 5; the engine finds the low-noise file itself, because the two files are one catalog entry.

## Runs, in this order

```
run r1_full_4steps  1500 t2v/t2v.json --steps 4
run r2_image_edit   1200 i2i/i2i.json --init-image $I/i2i/source.png --frames 1
run r3_video_edit   2700 v2v/v2v_case1.json --ref-video $I/v2v/source_case1.mp4 --width 640 --height 368 --frames 33
run r4_ref_edit     3600 rv2v/rv2v_case1.json --ref-video $I/rv2v/source_case1.mp4 --ref-image $I/rv2v/ref_case1.png --width 640 --height 368 --frames 33
run r5_text_video   4200 t2v/t2v.json
```

| Run | Forwards per step | What it is for |
|---|---|---|
| r1 | 2 | Steps 1 and 2 are the high-noise expert, 3 and 4 the low-noise one. Steps 2 and 4 are the clean step times; 1 and 3 also load an expert. Its picture is too rough to judge |
| r2 | 2 | 848x848, one frame: delete the bicycle |
| r3 | 2 | add a snowman beside the dog |
| r4 | 4 | put the reference shirt on the person |
| r5 | 2 | 40 steps at the full size |

- **If r1 fails, runs out of memory, or its log has `no free memory after a large allocation`:** that is a result. Report it, change no setting
  to make it fit, and go on to r2 only.
- **r5 only if it fits:** skip it if 40 times r1's slower step is over 65 minutes, or if the job would pass 210 minutes. Say which.
- The time caps for r2 to r5 are scaled from the 1.3B model on the 3060, not measured.

Then `for n in r3_video_edit r4_ref_edit r5_text_video; do mosaic $n; done` for the runs that finished.

## What to record and send

**Table,** one row per run: name, exit code, wall clock, time per step for each expert, idle and peak VRAM. The low-noise expert starts at
timestep 875: step 18 of 40 (so steps 1 to 17 are the high-noise one). The first step after each switch also loads weights, so leave it out of
the mean and give it on its own.

**Placement:** for r1, both experts' `[VRAM] Wan high-noise expert/denoise` and `Wan low-noise expert/denoise` lines (resident blocks, streamed
blocks, headroom), word for word.

**Pictures, in words, after looking at them:**
1. r2: is the bicycle gone, and is the rest of the picture as it was?
2. r3: is the snowman there and in the same place in every frame, and do the dog and the path match the source?
3. r4: does the person wear the pinstripe shirt, and does the motion follow the source?
4. r5: is it a polar bear playing a guitar, steady from frame to frame?
5. In any run: a change of subject, a flash, noise or a colour shift. Any of these is a defect; say which frame.

**Show the user** (SendUserFile, one-line caption each: run, size, frames, steps, wall clock, peak VRAM): r2's picture, and `video.mp4` and the
mosaic of r3, r4 and r5.

Send the numbers and paths to the session that messaged you this job (reply to that message). If you cannot reach it, message the manager
session "Impliment New Models" (id `local_6353515f-62b1-4741-90dc-94deb90bfd2e`).

Results go to the branch `box/bernini-r-pair-results` as one commit with no force: `summary.txt`, `memory.txt`, the logs, the `.steps` files,
the mosaics, r2's picture and the `video.mp4` files. Not the frame folders.

Say what you did not check. No parity claim comes from a good-looking picture: what is checked against ByteDance's code so far is the 1.3B
model and a tiny pair, not the released pair. Leave the worktree in place until the manager says the PR is merged.
