# H3 splat orbit preset on the 4090: first real orbit (GPU box job), written 2026-12-09

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/h3-splat-orbit-gpu-jobs.md`.

**ON HOLD (2026-12-09): do not run this job until the session that sent it says so.** `--vram-mode Aggressive` does not
change H3's residency. `MiniMaxH3Recipe` keeps the fp8 DiT resident whenever free VRAM is at least the weights plus a
fixed chunk reserve (1.78 GB), whatever the requested size and VRAM mode. The geometry floor is then checked against
what is left. So on the 4090 any clip longer than about 5 frames at 992x992 is refused exactly as O1 was. That needs an
engine change before this job can produce an orbit.

**Re-pin 2026-12-09 (second version).** The first attempt (PR head d952be62d) stopped in O1 at H3's VRAM preflight. At 39f and
992x992 the DiT was placed resident (20.96 GB). The feasibility floor then needed 3,447 MB of activations on top of it, which
left it 1,026 MB short. This version pins the review-fixed head below and runs every H3 step with `--vram-mode Aggressive`
(the DiT always streams). That takes the DiT weights out of the activation budget. It also adds O3, a lower-resolution
fallback for when 124 frames at 992x992 do not fit even when streamed. The weights the box already linked and downloaded for
the first attempt stand; reuse them. The worktree `.claude/worktrees/h3-orbit-run` exists from the first attempt: `git -C` it to
fetch and check out the new head, then rebuild, instead of adding it again.

Nothing here has run on the box. Approved by the manager session "Impliment New Models". It queues **after the box's current jobs**. **RTX 4090 only.**
For the GPU Agent session only; the user types any further approval in that session's own chat. Run the steps as written. Where a step says
**the box fills in**, take the value from the place it names and report it; do not guess.

**What it answers.** PR #1720 adds `hartsy video --preset h3-splat-orbit`, ring 1 of the tazmannner/H3-Image-to-Splat ComfyUI workflow: a subject still
put on a mid-grey background (BiRefNet matte), a MiniMax-H3 FL2VA 360-degree eye-level orbit with that still as first and last frame (124 frames, 20
steps, CFG 1, shift 12/3), then a BiRefNet matte of every frame. Only the matting has run so far (CPU, with a stand-in for H3). This job runs the H3
orbit for the first time. No parity is being claimed; this is a first real output.

## Code: the pin

Run the **PR head `66922b8a7554fc7be474dd87fe6688be457b76ed`** (branch `hartsy/h3-image-to-splat-a1f9b1`, PR #1720, draft, based on origin/main
`18a402e2b`). If #1720 has merged, use `origin/main` at or after its merge commit instead. Record `git rev-parse HEAD` in the report. Build in a new
worktree under the repo (no installs, nothing on the root disk outside the repo or the worktree):

```
git fetch origin hartsy/h3-image-to-splat-a1f9b1
git worktree add <repo>/.claude/worktrees/h3-orbit-run 66922b8a7554fc7be474dd87fe6688be457b76ed
cd <repo>/.claude/worktrees/h3-orbit-run && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
```

## Weights: check first, then the download list

The box holds MiniMax-H3 files from earlier work. **First** run
`find /mnt/model-storage -iname '*minimax_h3*' -o -iname '*qwen3vl_32b*' -o -ipath '*BiRefNet-matting*' | xargs -r ls -l` and `sha256sum` each match
against the table. Reuse any file whose sha256 matches (link or move it to the target below; do not copy a second 20 GB file). Download only what is
missing, with `curl -L -C -`, then verify sha256 and size; if a hash differs, stop and report.

The engine finds the H3 components by walking up from the DiT file (`diffusion_models/`, `vae/`, `text_encoders/` beside each other), and
BiRefNet-matting under the models root's `Vision/BiRefNet-matting/`. Targets are under the models root `/mnt/model-storage/Models`:

| File (target under `/mnt/model-storage/Models`) | Source | Size (bytes) | sha256 |
|---|---|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors` | `https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors` | 20,958,205,608 | `12944c1f7791637e7de12208aef04da82bd26b95271b1b47d817364315ade993` |
| `text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | 15,687,142,551 | `35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6` |
| `vae/MiniMaxH3/minimax_h3_video_vae_fp16.safetensors` | `https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 | `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522` |
| `vae/MiniMaxH3/minimax_h3_audio_vae_fp32.safetensors` | `https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` |
| `Vision/BiRefNet-matting/model.safetensors` | `https://huggingface.co/ZhengPeng7/BiRefNet-matting/resolve/main/model.safetensors` | 884,878,856 | `a9875de5b1e6c8eb5fdaa8c727a82927ce442cdc87ba3abee6a77e6fa46c25bb` |

At most about 43.3 GB if nothing is on the box. Sizes and hashes are the repos' LFS metadata (Comfy-Org/MiniMax-H3 at `4b53a351`,
ZhengPeng7/BiRefNet-matting at `eccde0a8`) and equal the engine catalog's pins. Licences: MiniMax H3 Community License (its default terms grant
rights only outside the EU, UK, Republic of Korea and US; this is an internal test run, record nothing public); BiRefNet MIT.

## Input image

`portraits/fullbody-character.png` on this branch (1024x1024, sha256 `78e774c29da9173ae28e6fb10d7d8badc26621e33ea072e402653c326a6f87ca`): a generated
full-body anime-style character on white. It replaces `portraits/standin.png` for this job: that one is a head-and-shoulders crop cut off at the frame's
edge, which an orbit cannot go round. For a square input the preset generates at 992x992 (1.0 MP held to H3's area cap).

```
git show origin/manager/gpu-box-jobs:portraits/fullbody-character.png > /mnt/model-storage/outputs/h3-orbit/fullbody-character.png
```

## Gate and budget

- Card: the 4090 is idle: under 3.5 GB used, util under 15%, no `HartsyInference.Cli` or other heavy GPU process. Put the `nvidia-smi` check in the same command as the launch.
- Lock: take `mkdir <repo>/.claude/gpu-lock.d` (atomic) and write a marker file with your session name inside it (`echo "GPU Agent h3-orbit $(date)" > <repo>/.claude/gpu-lock.d/gpu-agent`); `rmdir` it when the job ends or dies. Do not clear a lock you did not create.
- Budget: **120 min in total**. O1 (smoke) hard `timeout` 30 min; O2, and O3 if it runs, hard `timeout` 90 min together. Log progress to a file. If a run stops making progress, kill it and report.
- Outputs under `/mnt/model-storage/outputs/h3-orbit/` (not the root disk).

## The runs

Common arguments:

```
dotnet <worktree>/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll video --preset h3-splat-orbit \
  --init-image /mnt/model-storage/outputs/h3-orbit/fullbody-character.png -m minimax-h3 \
  --model-path /mnt/model-storage/Models/diffusion_models/minimax_h3_fl2va_pruned_fp8_scaled.safetensors -b cuda --seed 42 \
  -o /mnt/model-storage/outputs/h3-orbit/<run> --set paths.modelsRoot=/mnt/model-storage/Models \
  --vram-mode Aggressive --set paths.allowDownloads=false --set paths.sideModelAutofetch=false < /dev/null
```

| Run | Extra arguments | What it is |
|---|---|---|
| O1 smoke | `--frames 39 --steps 10` | Short orbit, about a third of a turn per the prompt's pacing; checks the whole path end to end |
| O2 full | none | The preset: 124 frames, 20 steps, CFG 1, shift 12/3, 992x992 |
| O3 fallback | `--width 640 --height 640` | Only if O2 is refused at the preflight: 124 frames at 640x640, the rest of the preset unchanged |

Run O2 only if O1 finishes and its frames are coherent (a recognisable character on grey). If O1 fails, stop and report the error with the log.
If O2 is refused at the VRAM preflight, record the refusal line, including its "longest clip that fits" figure. Then run O3. If O3 is
refused too, stop and report both lines; do not try other sizes. Budgets: O1 30 min, O2 and O3 together 90 min (O2's own
timeout counts against it).

## What to record and send

For each run: the log with per-stage timings (still matte, text encoding, each denoise step, VAE decode, frame mattes, total wall), peak VRAM from
`nvidia-smi` sampling every 5 s **during H3 and during the frame-matte phase separately** (the preset frees memory between stages, so the matte phase
should sit near 1 to 2 GB), whether the DiT ran resident or streamed, the execution summary line (profile, path, steps), the run folder listing, and
`git rev-parse HEAD`.

**Show the user** (SendUserFile, one-line caption each: run, size, frames, steps, backend, wall time): the `video.mp4` of the largest run that finished (O2, else O3, else O1),
`still.png`, and the matted frames `rgba/frame_0001.png`, `frame_0031.png`, `frame_0062.png`, `frame_0093.png`, `frame_0124.png` (O1: 1, 10, 20, 30, 39); for O3 the same numbers as O2.
Then **send the numbers and the output paths to the session that messaged you this job** (reply to that message). If you cannot reach it, message
the manager session "Impliment New Models" (id `local_6353515f-62b1-4741-90dc-94deb90bfd2e`). Results go to the branch `box/h3-splat-orbit-results`
as one commit (the logs, `cameras.json`, the output hashes, the report; not the frames), no force.

Say plainly what the frames show: does the camera go round the subject (side, back, other side, back to the front), is the character the same one
throughout, does frame 124 match frame 1, are the mattes clean. What you did not check, say so; no parity or quality claim comes from a good-looking video.
