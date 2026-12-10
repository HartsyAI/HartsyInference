# FLUX.3 Image Klein on the 4090: real pictures, speed and memory (GPU box job), written 2026-12-10

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/flux3-klein-4090-gpu-jobs.md`.

Asked for by the manager session "Impliment New Models" for #1755 (#1750 and #1753 are merged). It queues **after the box's current jobs**.
**RTX 4090 only**: no 3060, no pod. For the GPU Agent session only; the user types any approval, the downloads below included, in that
session's own chat. Run the steps as written. Where a value is to be read from the box, read it and report it; do not guess. No code changes,
no PR.

**What it answers.** FLUX.3 Klein (Black Forest Labs, 5.6B) comes in two builds: **distilled** (16 steps, no guidance) and **Base** (guided).
1. Do text-to-image and a reference edit come out right on the real weights, in BF16 and in INT8?
2. What do a step and a whole picture cost in time and VRAM at 1024x1024, when the whole model fits on the card?
3. What does BFL's prompt upsampler change, starting from a one-line prompt?
4. BFL moved its schedule shift from 6.93 to 16 in October, and runs Base for 50 steps at CFG 4. The engine still uses 6.93, and 25 steps at
   CFG 3.5. Which looks better?

**Why the CLI and not SwarmUI.** The code is on a draft branch that the SwarmUI extension does not use yet, the prompt upsampler has no
SwarmUI control, and the readings need the engine's own log lines from a process with nothing else in it. Do not touch the live SwarmUI
instance.

**Why the 4090.** The PC's 12 GB RTX 3060 runs the same pictures in its own queue, but there the 11.1 GB BF16 files have to stream from system
memory. The 4090 gives the resident figures.

## Stop rule: files

The CLI fetches missing files unasked, so check every file first and keep the two `--set paths.*` download switches in every command. All
weight paths are under `/mnt/model-storage/Models`.

**Source of the weights.** BFL's own repository `black-forest-labs/flux-3-image-klein-comfy` is gated. `ml-resources/flux-3-image-klein-comfy` is
an ungated copy. Every sha256 below is the one BFL's repository lists for its file, and the copy lists the same one. Licence: FLUX Kommunity
License v1.0 (non-commercial, with a limited commercial use of outputs); the upsampler is Apache-2.0. Pin the copy to revision
`3ba0f7064cbb1666a71e2820d3cc5c2273bb6cd0`:
`https://huggingface.co/ml-resources/flux-3-image-klein-comfy/resolve/3ba0f7064cbb1666a71e2820d3cc5c2273bb6cd0/<source path>`.

| File under `/mnt/model-storage/Models` | Bytes | sha256 | Source path |
|---|---|---|---|
| `Stable-Diffusion/flux3-image-klein-bf16.safetensors` | 11,097,404,512 | `c3e9813cdd049c831c836b2e9db61150e49a93fc1a4c63b256494642fee0bd7c` | `diffusion_models/` + same name |
| `Stable-Diffusion/flux3-image-klein-int8-convrot.safetensors` | 5,827,874,779 | `847d8933548afd93df4af2cac2498e70891bf28d9dae06d695f536992e168fe2` | `diffusion_models/` + same name |
| `Stable-Diffusion/flux3-image-klein-base-bf16.safetensors` | 11,076,957,072 | `5c921759dc03663dbb67df11d8e3d317d2d5b893b31b969c95dc77ebf861b19c` | `diffusion_models/` + same name |
| `Stable-Diffusion/flux3-image-klein-base-int8-convrot.safetensors` | 5,807,427,339 | `8949ecfc1bf3871b08be02cf43ec7276a4914e1a86eade6b5eb8f4204426bc92` | `diffusion_models/` + same name |
| `text_encoders/qwen3vl_4b_bf16.safetensors` | 8,875,719,408 | `f0b24fc5c8d7c0ea6ca909da14c20af5cac53f22506be942c6c956f838b9630f` | `text_encoders/` + same name |
| `text_encoders/qwen3vl_4b_int8_convrot.safetensors` | 4,858,559,240 | `32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c` | `text_encoders/` + same name |
| `VAE/flux2-vae.safetensors` (already on the box) | 336,213,556 | `d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5` | not from this copy: `Comfy-Org/flux2-dev`, `split_files/vae/flux2-vae.safetensors` |
| `LLM/flux-3-image-klein-pup/model.safetensors` (group 3 only) | 18,819,722,392 | `f5062a1fba3e63afe5c88349a311903fec06c959b362f1247127e63d5c860ed4` | `text_encoders/qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors` (the same file, renamed) |

The upsampler folder also needs these small files (group 3 only), from BFL's ungated Apache-2.0 repository
`https://huggingface.co/black-forest-labs/flux-3-image-klein-pup/resolve/a57899549f8f6f64c6c4d88db30827d496ff76d0/<file>`, into
`LLM/flux-3-image-klein-pup/`:

| File | Bytes | sha256 |
|---|---|---|
| `chat_template.jinja` | 7,756 | `a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715` |
| `config.json` | 2,903 | `7d7fc026d8bcb9f1fc505af1004779330fe59bb3256fe0271ec2568e8dc89db1` |
| `generation_config.json` | 163 | `e92258e3c39afbaa73fd53a98640c56f6d42fb091e1664697bd5396a1dcbb761` |
| `preprocessor_config.json` | 443 | `3a159dfec9978a186a72ba085e0ad6a050f3968d8b364218d7bd13f5c89381f2` |
| `processor_config.json` | 1,191 | `d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1` |
| `system_prompts.json` | 12,602 | `b5da3ed8bc04ab59dbdb747930f7dbff847e868903fed8028f85ee1a4ac82fb4` |
| `tokenizer.json` | 19,989,325 | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| `tokenizer_config.json` | 1,164 | `7488550a894dcf741616126e322ea31d66cf9457b59ec5825f4c7efdced421f8` |

Test prompts and pictures, from
`https://raw.githubusercontent.com/black-forest-labs/flux-3-image-klein/bfc8889a4497f846416f253a3972a1941ac698b9/examples/<path>` (Apache-2.0
repository), into `/mnt/model-storage/outputs/flux3-klein/in/<path>`:

| Path | Bytes | sha256 | What it is |
|---|---|---|---|
| `distilled/man_dog.json` | 1,592 | `96f3d3c2397de30700d7ab2c458f532f3cbcd12bba879875c330e60fe75456a6` | caption for text-to-image |
| `distilled/3_bandana.json` | 1,563 | `468d3ee42d0086887006312c07f976bd42e3faba65e7b59497abfc4e795f4571` | caption for the edit |
| `base/man_dog.json` | 1,588 | `f9c1e4c86827d10a83d833d0a967b64d93eb926467262eeb6dcfa14f319b7439` | the same for Base |
| `base/3_bandana.json` | 1,550 | `8d57c0c2ac9e7e292de266923e81e2b82a242c443de623ef63d7a40d4b3adec6` | the same for Base |
| `inputs/3.png` | 1,607,957 | `60ff18c6ce360237604f7f76bd9fe0d4081dcd742a79b0403de7c4903e8823ee` | the reference picture: a golden retriever on a beach |
| `distilled/man_dog.png` | 2,002,141 | `9a2ea16c6dffb4953ff28a488ae998b2809a25fca7f2ffb380cf38da437dd5bd` | BFL's own result |
| `distilled/3_bandana.png` | 1,602,587 | `b941937e36795f4659e386744d63c57f0f63f6da3cc4dad6e8f8206dddd18040` | BFL's own result |
| `base/man_dog.png` | 1,972,922 | `29dadc939f2939820c41ac92e448f5aa67c7a9a8c88265ae9fdebfcce42155f1` | BFL's own result |
| `base/3_bandana.png` | 1,613,314 | `f767343a297a1a4f9093975d1bbc1f0cc4fe5b6336f12bc45ddb79a8c9b6c89e` | BFL's own result |

- **A file is at another path with the right sha256:** symlink it to the path above and say so. Look with
  `find -L /mnt/model-storage/Models \( -iname '*flux3*' -o -iname '*flux-3*' -o -iname 'qwen3vl_4b*' -o -iname 'flux2-vae*' \)`.
- **The VAE:** `d64f3a68...` is the file the engine pins for FLUX.2 and FLUX.3, and the one the PC's runs used. BFL's `-comfy` repository ships
  `868fe7b3...` (336,211,292 bytes) instead. The two were compared on the PC tensor by tensor: the same 250 weights, byte for byte, under other
  names; only `bn.num_batches_tracked`, which nothing reads, differs. Do not fetch the second one. If the VAE is at `VAE/Flux/flux2-vae.safetensors`
  instead, symlink it as above.
- **A diffusion model, text encoder or VAE is missing, or any file has another sha256, and the user has not approved fetching it:** stop and
  report what is there. Run nothing. Never use a file whose sha256 differs, and never fetch one from another source.
- **Only the upsampler is missing:** run groups 1, 2 and 4, skip group 3, and say so.

## Code

Branch `feat/flux3-klein-finish-4` (#1755, contains the merged #1750 and #1753), commit `7dcb3f4ba41f2a8b90a549591c7e9290e9e601fb`. Use this exact commit even if the branch
has moved.

```
git -C <repo> fetch origin feat/flux3-klein-finish-4 manager/gpu-box-jobs
git -C <repo> worktree add --detach <repo>/.claude/worktrees/flux3-klein 7dcb3f4ba41f2a8b90a549591c7e9290e9e601fb
cd <repo>/.claude/worktrees/flux3-klein && git rev-parse HEAD && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
```

Record the `git rev-parse HEAD` line. If the build fails, stop and report it.

**Do not use an earlier commit** (the first version of this file named 5bd08210a): there, an edit with one reference picture lost the picture on
the GPU and drew a different dog. If such a run already exists, keep its output apart and run the edits again.

## Gate and budget

- **Card:** the RTX 4090 only. Find its index with
  `nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv`, and run with
  `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<that index>`. It must be idle: under 3.5 GB used, utilisation under 15%, no other
  `HartsyInference.Cli`. The launch function below checks this in the same command as the launch.
- **Disk:** `/` must have at least 10 GB free. The launch function checks it. Everything is written under
  `/mnt/model-storage/outputs/flux3-klein/`; nothing goes on the root volume outside the worktree. Group 3 may also write a converted copy of
  the upsampler (up to 10 GB) to `LLM/flux-3-image-klein-pup/_gguf-cache/`.
- **Lock:** `mkdir <repo>/.claude/gpu-lock.d && echo "GPU Agent flux3-klein $(date)" > <repo>/.claude/gpu-lock.d/gpu-agent`. Remove the marker
  and `rmdir` the folder when the job ends or dies.
- **Budget:** each run has its own `timeout`. The whole job, build included and downloads not, stops at 120 minutes. If a run passes its
  timeout, report its log and go to the next run.
- **If time is short:** groups 1 and 2 answer questions 1 and 2.

## Setup

```
R=<repo>; G=<4090 index>
W=$R/.claude/worktrees/flux3-klein; M=/mnt/model-storage/Models; O=/mnt/model-storage/outputs/flux3-klein; I=$O/in
mkdir -p $I/distilled $I/base $I/inputs && cd $O && echo '{}' > $O/empty.json && free -g | tee $O/memory.txt
caption() { python3 -I -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['prompt'], end='')" $I/$1; }

# run <name> <timeout seconds> <catalog id> <bf16|int8-convrot> <prompt text> [extra CLI arguments]
run() {
  local name=$1 cap=$2 id=$3 build=$4 text=$5; shift 5
  local used util try free f files dit=flux3-image-klein te=qwen3vl_4b_bf16
  [ $id = flux3-klein-base ] && dit=flux3-image-klein-base
  [ $build = int8-convrot ] && te=qwen3vl_4b_int8_convrot
  files=("$M/Stable-Diffusion/$dit-$build.safetensors" "$M/text_encoders/$te.safetensors" "$M/VAE/flux2-vae.safetensors")
  [[ " $* " == *" --prompt-upsampler "* ]] && files+=("$M/LLM/flux-3-image-klein-pup/model.safetensors")
  for f in "${files[@]}"; do
    [ -f "$f" ] || { echo "$name: MISSING FILE $f" | tee -a $O/summary.txt; return 7; }
  done
  free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  [ "$free" -ge 10 ] || { echo "$name: only ${free} GB free on /" | tee -a $O/summary.txt; return 8; }
  for try in 1 2 3 4 5 6; do   # up to a minute for the previous run to leave the card
    IFS=', ' read -r used util < <(nvidia-smi -i $G --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
    [ "$used" -lt 3500 ] && [ "$util" -lt 15 ] && ! ps -C dotnet -o args= | grep -q HartsyInference.Cli && break
    [ $try = 6 ] && { echo "$name: card busy ($used MiB, $util%)" | tee -a $O/summary.txt; return 9; }
    sleep 10
  done
  nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits -lms 200 > $O/$name.vram & local watch=$!
  local start=$(date +%s)
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$G timeout $cap dotnet \
    $W/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll image "$text" -m $id -b cuda \
    --model-path "${files[0]}" --text-encoder "${files[1]}" --vae "${files[2]}" \
    --settings-file $O/empty.json --set paths.modelsRoot=$M --set paths.allowDownloads=false --set paths.sideModelAutofetch=false \
    "$@" -o $O/$name < /dev/null > $O/$name.log 2>&1
  local code=$?; kill $watch
  echo "$name exit $code wall $(( $(date +%s) - start ))s idle $used MiB peak $(sort -n $O/$name.vram | tail -1) MiB" | tee -a $O/summary.txt
  grep -aE 'FLUX.3|\[VRAM\]|upsampler\]|no free memory|Error' $O/$name.log | cut -c1-300 | tee -a $O/summary.txt
  tr '\r' '\n' < $O/$name.log | grep -aoE 'denoise \[[0-9]+/[0-9]+\] +[0-9]+ ms' | tee $O/$name.steps | tail -3 | tee -a $O/summary.txt
  return $code
}
```

`-o` is a folder. `empty.json` keeps the box's own settings out of the runs. The line "needs 1 file(s) not on disk: text encoder" at the start
of a log is harmless: it names the catalog's default encoder, and the run uses the one given by path.

## Dry run

```
run dry 300 flux3 int8-convrot "a red fox in fresh snow" --width 256 --height 256 --steps 2 --seed 1
```

It only has to exit 0 and write a PNG (2 steps look rough). If it does not, stop and report the log.

## Group 1: distilled, 16 steps

```
REF="--reference-image $I/inputs/3.png"
T="$(caption distilled/man_dog.json)"; E="$(caption distilled/3_bandana.json)"
for b in bf16 int8-convrot; do
  run d_${b}_t2i  400 flux3 $b "$T" --seed 7
  run d_${b}_edit 400 flux3 $b "$E" --seed 22 $REF
done
```

## Group 2: Base, 25 steps at CFG 3.5

```
T="$(caption base/man_dog.json)"; E="$(caption base/3_bandana.json)"
for b in bf16 int8-convrot; do
  run b_${b}_t2i  600 flux3-klein-base $b "$T" --seed 7
  run b_${b}_edit 600 flux3-klein-base $b "$E" --seed 22 $REF
done
```

## Group 3: one-line prompts, without and with the prompt upsampler

```
T="A man walking with his dog, afternoon sun"; E="put a red bandana around the dog's neck"
for m in flux3 flux3-klein-base; do
  run u0_${m}_t2i  600 $m bf16 "$T" --seed 7
  run u0_${m}_edit 600 $m bf16 "$E" --seed 22 $REF
  run u1_${m}_t2i  900 $m bf16 "$T" --seed 7 --prompt-upsampler default
  run u1_${m}_edit 900 $m bf16 "$E" --seed 22 $REF --prompt-upsampler default
done
```

The upsampler runs first with the card to itself and leaves it before the image model loads, so its time is in the wall clock and not in the
steps. Its caption is in the log, on the `[Features][PromptUpsampler]` line. `default` picks the widest precision that fits; report which one
it took.

## Group 4: BFL's October settings

`--sigma-shift` takes the natural logarithm here: 2.7725887 is a shift of 16. Without it the shift is 6.93.

```
T="$(caption distilled/man_dog.json)"; E="$(caption distilled/3_bandana.json)"
run s16_d_t2i  400 flux3 bf16 "$T" --seed 7 --sigma-shift 2.7725887
run s16_d_edit 400 flux3 bf16 "$E" --seed 22 $REF --sigma-shift 2.7725887
T="$(caption base/man_dog.json)"; E="$(caption base/3_bandana.json)"
run s16_b_t2i  900 flux3-klein-base bf16 "$T" --seed 7 --sigma-shift 2.7725887 --steps 50 --cfg 4
run s16_b_edit 900 flux3-klein-base bf16 "$E" --seed 22 $REF --sigma-shift 2.7725887 --steps 50 --cfg 4
```

- **A run fails or runs out of memory:** that is a result. Keep its log, change no setting to make it fit, and go on with the next run.
- The time caps are estimates, not measurements.

## What to record and send

**Table,** one row per run: name, exit code, wall clock, mean time per step, idle and peak VRAM, resident and streamed block counts. The
log prints no time for the first step, so the mean covers the second step on (`<name>.steps`).

**Placement:** for `d_bf16_t2i`, `d_bf16_edit` and `b_bf16_edit`, the `[VRAM] FLUX.3/denoise` lines word for word.

**Pictures, in words, after looking at them:**
1. Every run: a normal picture, or black, noisy, blurred or tiled?
2. The text-to-image runs: one man and one dog on a leash, with correct hands, legs and faces?
3. The edits: is the dog, the beach and the sky the same as in `in/inputs/3.png`, with only a red bandana added? Is the output 1024x1024?
4. BF16 against INT8, same prompt and seed: what differs?
5. Group 3: what did the upsampler change? Paste the four captions.
6. Group 4 against groups 1 and 2: which of each pair looks better, and why?
7. Against BFL's own pictures in `in/distilled` and `in/base`: the composition will differ, because the engine draws its own noise. Is the
   quality comparable?

**Files:** leave all PNGs, logs and `summary.txt` in `/mnt/model-storage/outputs/flux3-klein/`, and send `summary.txt` and every PNG to the manager
session in a form the user can open. No parity with BFL's code is claimed by this job; that comparison runs on the PC.
