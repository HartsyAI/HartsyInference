# H3 splat orbit preset on the 4090: first real orbit (GPU box job), third version, written 2026-12-09

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/h3-splat-orbit-gpu-jobs.md`.

Approved by the manager session "Impliment New Models". It queues **after the box's current jobs**. **RTX 4090 only.** For the GPU Agent
session only; the user types any further approval in that session's own chat. Run the steps as written; where a value is to be read from
the box, read it and report it, do not guess.

**History.** The first attempt (PR #1720 head d952be62d) stopped in O1 at H3's VRAM pre-flight. At 39 frames and 992x992 the recipe kept
the 20.96 GB fp8 DiT resident, so the request was refused 1,026 MB short. PR #1722 now decides residency per request from the request's
own activation floor and streams the DiT when only the activations fit. This version runs the branch that holds both PRs. The previous
second version's `--vram-mode Aggressive` is dropped, so the default policy is what gets tested. The weights the box already linked and
downloaded stand; reuse them.

**What it answers.**
- **First real orbit.** PR #1720 adds `hartsy video --preset h3-splat-orbit`, ring 1 of tazmannner/H3-Image-to-Splat: the subject still
  matted onto mid-grey, then a MiniMax-H3 FL2VA 360-degree eye-level orbit with that still as first and last frame (124 frames, 20 steps,
  CFG 1, shift 12/3), then a BiRefNet matte of every frame.
- **First streamed fp8 DiT on the 4090.** It also measures what streaming costs per step.

No parity is claimed.

## Code: the pin

Run **`a05e673f8b88a8ce248cce231788a5aed84584cd`** on branch `hartsy/h3-orbit-box-run`. It is PR #1722 head `e6249983b` (on origin/main `00c35f682`) merged with PR
#1720 head `66922b8a7`, and its CPU tests pass. The worktree `.claude/worktrees/h3-orbit-run` exists from the first attempt. Fetch,
check out the new SHA there, and rebuild:

```
git -C <repo>/.claude/worktrees/h3-orbit-run fetch origin hartsy/h3-orbit-box-run
git -C <repo>/.claude/worktrees/h3-orbit-run checkout --detach a05e673f8b88a8ce248cce231788a5aed84584cd
cd <repo>/.claude/worktrees/h3-orbit-run && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
```

Record `git rev-parse HEAD` in the report.

## Weights and input

These are unchanged from the first attempt and already on the box (sha256 checked then):
- `diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors` (symlink, `12944c1f...`)
- `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` (`35a88d51...`)
- `vae/MiniMaxH3/minimax_h3_video_vae_fp16.safetensors` (`7c1f1314...`)
- `vae/MiniMaxH3/minimax_h3_audio_vae_fp32.safetensors` (`8e505d95...`)
- `Vision/BiRefNet-matting/model.safetensors` (`a9875de5...`)

All are under `/mnt/model-storage/Models`. Download nothing.

The input is `/mnt/model-storage/outputs/h3-orbit/fullbody-character.png` (from `portraits/fullbody-character.png` on this branch,
sha256 `78e774c2...`). It is square, so the preset generates at 992x992.

## Gate and budget

- **Card:** the 4090 is idle (under 3.5 GB used, util under 15%, no `HartsyInference.Cli` or other heavy GPU process), with the
  `nvidia-smi` check in the same command as the launch.
- **Lock:** `mkdir <repo>/.claude/gpu-lock.d`, then a marker `echo "GPU Agent h3-orbit $(date)" > <repo>/.claude/gpu-lock.d/gpu-agent`.
  `rmdir` it when the job ends or dies.
- **Budget:** hard `timeout` on every run: O0a/O0b 15 min each, O1 30 min, O2 150 min.
- **Stop rule for O2:** after its third denoise step, if `s/step x 20` plus about 10 min for the mattes passes 140 min, kill it and
  report the step times.
- **Logs:** log progress to a file. Outputs go under `/mnt/model-storage/outputs/h3-orbit/`.

## The runs

Common arguments:

```
dotnet <worktree>/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll video --preset h3-splat-orbit \
  --init-image /mnt/model-storage/outputs/h3-orbit/fullbody-character.png -m minimax-h3 \
  --model-path /mnt/model-storage/Models/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors -b cuda --seed 42 \
  -o /mnt/model-storage/outputs/h3-orbit/<run> --set paths.modelsRoot=/mnt/model-storage/Models \
  --set paths.allowDownloads=false --set paths.sideModelAutofetch=false < /dev/null
```

| Run | Extra arguments | What it is |
|---|---|---|
| O0a | `--frames 22 --steps 4 --width 512 --height 512` | Small clip, default policy: expect `resident` in the residency log |
| O0b | the same plus `--vram-mode Aggressive` | The same clip streamed: the step-time difference from O0a is the streaming cost |
| O1 | `--frames 39 --steps 10` | The clip the first attempt was refused on (992x992): expect `streamed` and no refusal |
| O2 | none | The preset: 124 frames, 20 steps, 992x992 |

- Run O1 only if O0a and O0b finish.
- Run O2 only if O1 finishes and its frames are coherent (a recognisable character on grey).
- If a run fails, stop and report the error with the log.

## What to record and send

For each run, record:
- **Logs:** the `[VRAM] MiniMax-H3/denoise` and `[MiniMaxH3]` residency lines (resident or streamed, and the figures), and the
  execution summary line.
- **Times:** seconds per denoise step (mean of steps 2 onward), text encoding, VAE decode, the frame-matte phase, and total wall time.
- **Memory:** peak VRAM from `nvidia-smi` sampled every 5 s, separately during the denoise and the matte phase.
- **The rest:** the run folder listing and `git rev-parse HEAD`.

**Show the user** (SendUserFile, one-line caption each: run, size, frames, steps, resident or streamed, wall time):
- the `video.mp4` of the largest run that finished (O2, else O1);
- its `still.png`;
- its matted frames `rgba/frame_0001.png`, `frame_0031.png`, `frame_0062.png`, `frame_0093.png`, `frame_0124.png` (for O1:
  1, 10, 20, 30, 39).

Then send the numbers and paths to the session that messaged you this job (reply to that message). If you cannot reach it,
message the manager session "Impliment New Models" (id `local_6353515f-62b1-4741-90dc-94deb90bfd2e`). Results go to the branch
`box/h3-splat-orbit-results` as one commit (logs, `cameras.json`, output hashes, the report; not the frames), no force.

Say plainly what the frames show:
- Does the camera go round the subject (side, back, other side, and back to the front)?
- Is it the same character throughout?
- Does the last frame match the first?
- Are the mattes clean?

Say what you did not check. No parity or quality claim comes from a good-looking video.
