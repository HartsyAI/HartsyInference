# Ideogram 4.6 dev on real weights, RTX 4090 (GPU box job), written 2026-12-10, corrected the same day

**Correction.** Parts A, B and C ran on 2026-12-10 at af87e3444. **Part B of that run is void**: the bf16 file was at
`diffusion_models/ideogram_4.6_bf16.safetensors`, this file named another folder, and the engine fell back to the INT8 file without a message. B1 and
A1 have the same pixels, and so do B2 and A4. The path is corrected below. Every run now checks that its file exists and that the log names that file.

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/ideogram46-real-4090-gpu-jobs.md`.
The four prompts are `jobs/ideogram46-real-p0.json`, `-p1.json`, `-e1.json` and `-e3.json` on the same branch.

Approved by the manager session "Impliment New Models". It queues **after the box's current jobs**. **RTX 4090 only**: no 3060, no pod.
For the GPU Agent session only; the user types any further approval in that session's own chat. Run the steps as written. Where a value
is to be read from the box, read it and report it; do not guess. No code changes, no PR.

**What it answers.** Ideogram 4.6 dev is a 9.3B image model that also edits images. The engine's port has passed only tests on tiny random
weights so far. Does it make good images and edits from the released weights on a 24 GB card, how fast, and in how much memory? When this
file was written the port had not run on the real weights anywhere, so a failure is a useful result.

**Why the CLI from a branch.** The port is in four draft PRs (#1742, #1749, #1751, #1767) and nothing on main, SwarmUI or a release knows this
model. The branch below also carries #1764, without which INT8 files can overflow in F16.

**No parity with Ideogram's own code is claimed or tested here.** That comparison needs torch, which the box does not have, so it runs on the
user's PC.

## Stop rule: weights

Everything is under `/mnt/model-storage/Models`. `ideogram-ai`'s own repositories are gated. The copies below are ungated, and each is usable
only because its sha256 is the one the official repository `ideogram-ai/Ideogram-4.6-dev-Comfy` (@d93b247) publishes for the same file, or, for the
VAE, the one the engine pins.

| Path | Bytes | sha256 | Source | Needed for |
|---|---|---|---|---|
| `Stable-Diffusion/Ideogram4/ideogram_4.6_int8_convrot.safetensors` | 9588217306 | `065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af` | [1] | A and C |
| `text_encoders/qwen3vl_8b_int8_convrot.safetensors` | 9350798360 | `8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f` | [2] | all parts |
| `VAE/Flux/flux2-vae.safetensors` | 336213556 | `d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0ec1fa1ca02f9c4b5` | [3] | all parts |
| `diffusion_models/ideogram_4.6_bf16.safetensors` | 18563372656 | `33efa1039530cd9e1545fd8d169e11c2d68dcac6988f447b2f4be53cf7b30d29` | [4] | Part B only |

- [1] `https://huggingface.co/visualbruno/Ideogram-4.6-dev-Comfy/resolve/9428166050331d71e8376674049d9125776e9333/ideogram_4.6_int8_convrot.safetensors`
- [2] `https://huggingface.co/visualbruno/Ideogram-4.6-dev-Comfy/resolve/9428166050331d71e8376674049d9125776e9333/qwen3vl_8b_int8_convrot.safetensors`
- [3] `https://huggingface.co/visualbruno/Ideogram-4.6-dev-Comfy/resolve/9428166050331d71e8376674049d9125776e9333/flux2-vae.safetensors`. The box
  probably has it from FLUX.2. It is not the official 4.6 file byte for byte, but 250 of its 251 tensors are, and the last is an unused counter.
- [4] `https://huggingface.co/prithivMLmods/Ideogram-4.6-dev-GGUF/resolve/dd10609bc2cfb678d810357a6741221127b4c5b3/diffusion_models/ideogram_4.6_bf16.safetensors`

**Do not use `AcademiaSD/Ideogram4.6_weights`.** Its bf16 transformer is 264 bytes longer than the official file and has another sha256
(`abcabd71...`), and its other files were quantized again. Source [4] replaces it.

The weights are under Ideogram's non-commercial licence. Keep them on the box: no upload, no mirror.

```
cd /mnt/model-storage/Models && sha256sum Stable-Diffusion/Ideogram4/ideogram_4.6_int8_convrot.safetensors diffusion_models/ideogram_4.6_bf16.safetensors text_encoders/qwen3vl_8b_int8_convrot.safetensors VAE/Flux/flux2-vae.safetensors
```

This job downloads nothing itself. Fetching the files is the separate task the manager sent.

- **The right file is at another path:** symlink it to the path above and say so.
- **One of the first three is missing, or has another sha256:** stop and report what is there. Run nothing.
- **Only the bf16 file is missing or wrong:** skip Part B, run the others, and say so.

## Code

- **Pin:** `af87e34445f694ec8f86e7fe155ce7e97953e485` on `origin/hartsy/ideogram46-real-weights` (#1767).

```
git -C <repo> fetch origin hartsy/ideogram46-real-weights manager/gpu-box-jobs
git -C <repo> worktree add --detach <repo>/.claude/worktrees/ideogram46-real af87e34445f694ec8f86e7fe155ce7e97953e485
cd <repo>/.claude/worktrees/ideogram46-real && git rev-parse HEAD && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
```

If the build fails, stop and report it. Use this exact commit even if the branch has moved.

## Gate and budget

- **Card:** the RTX 4090 only. Find its index with
  `nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv`. It must be idle: under 3.5 GB used, utilisation under 15%, no other
  `HartsyInference.Cli`. The launch function below checks this with `nvidia-smi` in the same command as the launch.
- **Lock:** `mkdir <repo>/.claude/gpu-lock.d`, then `echo "GPU Agent ideogram46-real $(date)" > <repo>/.claude/gpu-lock.d/gpu-agent`. Remove the marker
  and `rmdir` the folder when the job ends or dies.
- **Budget:** hard `timeout 900` on each run. Part A stops at 75 minutes, Part B at 45 and Part C at 30, builds and hashing not counted. If a run passes its
  timeout, stop that part and report its log and step times.

## Setup

Set `R` and `G`. Everything is written under `/mnt/model-storage/outputs/ideogram46-real/`.

```
R=<repo>; G=<4090 index>
O=/mnt/model-storage/outputs/ideogram46-real; M=/mnt/model-storage/Models; mkdir -p $O && cd $O
for p in p0 p1 e1 e3; do git -C $R show origin/manager/gpu-box-jobs:jobs/ideogram46-real-$p.json > $O/$p.json; done
echo '{}' > $O/empty.json
INT8=$M/Stable-Diffusion/Ideogram4/ideogram_4.6_int8_convrot.safetensors; BF16=$M/diffusion_models/ideogram_4.6_bf16.safetensors

# run <name> <full path of the transformer> <prompt> [extra CLI arguments]
run() {
  local name=$1 file=$2 prompt=$3; shift 3
  [ -f "$file" ] || { echo "$name: MISSING FILE $file" | tee -a $O/summary.txt; return 8; }   # a missing path would run the catalog's own file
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
    $R/.claude/worktrees/ideogram46-real/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll image "$prompt" \
    -m ideogram4.6-dev --model-path "$file" -b cuda --seed 4201 --settings-file $O/empty.json --set diagnostics.logLevel=Info \
    --set paths.modelsRoot=$M --set paths.allowDownloads=false --set paths.sideModelAutofetch=false "$@" -o $O/$name \
    < /dev/null 2>&1 | tee $O/$name.log
  local code=${PIPESTATUS[0]}; kill $watch
  # The log has to name the file this run asked for; a wrong file fails the run.
  if [ "$code" = 0 ] && ! grep -q "Loading .*transformer.*: $(basename "$file")" $O/$name.log; then echo "$name: WRONG FILE, not $(basename "$file")" | tee -a $O/summary.txt; code=7; fi
  echo "$name exit $code wall $(( $(date +%s) - start ))s idle $used peak $(sort -n $O/$name.vram | tail -1) MiB" | tee -a $O/summary.txt
  return $code
}
png() { find $O/$1 -name '*.png' | head -1; }   # the image a run wrote; -o is a folder
```

The model always takes 12 steps without guidance, so no step or CFG option is passed. A prompt that starts with `{` is the structured JSON form
the model was trained on; anything else is plain language. `empty.json` keeps the box's own settings out of the runs.

## Part A: the INT8 file

Start with A0. If it fails or its image is black, noise or unrelated to the prompt, stop the whole job and report the log and the image.

```
run A0 $INT8 "$(cat p0.json)" --width 512 --height 512
```

Then, in this order, because the edits use earlier images as their input:

```
run A1 $INT8 "$(cat p0.json)" --width 1024 --height 1024
run A2 $INT8 "$(cat p1.json)" --width 1024 --height 1024
run A3 $INT8 "A hand-painted shop sign that reads FRESH BREAD above a small bakery window, morning light, photograph." --width 1024 --height 1024
run A4 $INT8 "$(cat e1.json)" --reference-image "$(png A2)"
run A5 $INT8 "Change the horse from brown to white. Keep everything else the same." --reference-image "$(png A1)"
run A6 $INT8 "Change the horse from brown to white. Keep everything else the same." --reference-image "$(png A1)" --snapback off
run A7 $INT8 "$(cat e3.json)" --reference-image "$(png A1)" --reference-image "$(png A2)"
run A8 $INT8 "$(cat p0.json)" --width 1024 --height 1024 --set numerics.ditF16=false
run A9 $INT8 "$(cat p0.json)" --width 2048 --height 2048
```

| Run | What it is | What to look for |
|---|---|---|
| A1 | Text to image, JSON prompt: astronaut on a horse | A clean photograph that matches the prompt |
| A2 | Text to image, JSON prompt: travel poster | The title reads LAKE AURORA, in the upper part, and the canoe is red |
| A3 | Text to image, plain language | The sign reads FRESH BREAD |
| A4 | Edit, JSON instruction | The title reads LAKE BOREAL, the canoe is yellow, and nothing else changed |
| A5 | Edit, plain language | The horse is white, and nothing else changed |
| A6 | The same edit without snapback, the step that copies unchanged pixels back from the source | How A5 and A6 differ away from the horse |
| A7 | Two reference images combined | The astronaut and horse of image 1 in front of the lake of image 2 |
| A8 | A1 with F16 off | The same picture as A1, apart from small details |
| A9 | 2048 x 2048 | Whether it finishes, and its peak VRAM. An out-of-memory error is a result: report it and go on |

If a run other than A0 fails, keep its log and go on. Skip an edit whose input image is missing.

## Part B: the bf16 file

The transformer alone is 18.6 GB. The engine decides by itself whether to keep it on the card or stream it; do not change a setting to make it fit.

```
run B1 $BF16 "$(cat p0.json)" --width 1024 --height 1024
run B2 $BF16 "$(cat e1.json)" --reference-image "$(png A2)"
```

Compare B1 with A1, and B2 with A4: the same seed and prompt, so the pictures should show the same scene with small differences. Report the
`[VRAM] Ideogram4/denoise` log line, which says `resident` or `streamed`. If B1 runs out of memory, report that and skip B2.

## Part C: the magic prompt

A language-model step that rewrites a short request as the JSON form before the image is made: Ideogram's LoRA on the Qwen3-VL-8B that is also the text
encoder. It needs four files in `/mnt/model-storage/Models/loras/Ideogram46/`, and no other safetensors file may be in that folder:

| File | Bytes | Check | Source |
|---|---|---|---|
| `qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors` | 840052936 | sha256 `6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0` | [5] |
| `system_prompts.json` | 3589 | `git hash-object` gives `6850152f13c1414ef08dabac7ec46ecdb474f3d6` | [6] |
| `generation_config.json` | 241 | `git hash-object` gives `875d2f2732e354d298c4de513e635a378407236a` | [6] |
| `tokenizer.json` | 11422650 | sha256 `be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506` | [6] |

- [5] `https://huggingface.co/visualbruno/Ideogram-4.6-dev-Comfy/resolve/9428166050331d71e8376674049d9125776e9333/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors`
- [6] `https://huggingface.co/Ouinche/Ideogram-4.6-dev-MLX-4bit/resolve/57f2a5273b91425b2096719640d93bfa81051c38/magic-prompt/<file name>`. The official
  repository publishes a git object id, not a sha256, for its small JSON files, so `git hash-object <file>` is the check for those.

If one of the four is missing or wrong, skip Part C and say so. Part C stops at 30 minutes.

```
L=$M/loras/Ideogram46
run C1 $INT8 "a fox reading a newspaper on a park bench in autumn" --width 1024 --height 1024
run C2 $INT8 "a fox reading a newspaper on a park bench in autumn" --width 1024 --height 1024 --magic-prompt $L
run C3 $INT8 "make it winter" --reference-image "$(png C1)"
run C4 $INT8 "make it winter" --reference-image "$(png C1)" --magic-prompt $L
grep -h "Magic prompt" C2.log C4.log
```

C1 and C3 are the same requests without the magic prompt. C2 asks the language model twice and C4 once, with the picture in front of it. Report the
`Magic prompt caption` line of C2 and C4 in full, the token counts, and how long the step takes. If the model's answer is not valid JSON the run stops with
that message: report it and go on. The answer is sampled, so it changes with the seed.

## What to record and send

**Table,** one row per run: name, exit code, wall clock, idle and peak VRAM (from `summary.txt`), time per denoise step (mean of steps 2 to 12, from
the `denoise [n/12] ... ms` lines), text-encoding time, and `resident` or `streamed` from the `[VRAM]` line. Every process loads the model from disk,
so report the step times apart from the wall clock.

**In words:** for each image, whether it matches the "what to look for" column, and any text exactly as it reads in the picture. Then every warning or
error line in the logs.

**Show the user** (SendUserFile, one-line caption each: run, file, size, seconds per step, wall clock) the images of A1 to A9, B1, B2 and C1 to C4, each edit next
to its input image.

Send the numbers and paths to the session that messaged you this job (reply to that message). If you cannot reach it, message the manager session
"Impliment New Models" (id `local_6353515f-62b1-4741-90dc-94deb90bfd2e`).

Results go to the branch `box/ideogram46-real-results` as one commit with no force: `summary.txt`, the logs, the report and the PNGs. Do not commit any
weight file.

Say what you did not check. No quality or parity claim comes from a good-looking picture. Leave the worktree and the weights in place until the manager
says the PRs are merged.
