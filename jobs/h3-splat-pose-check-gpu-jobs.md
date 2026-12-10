# H3 splat half, step P0: DA3 pose check on the O2 orbit frames (GPU box job), written 2026-12-09

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/h3-splat-pose-check-gpu-jobs.md`.
The analysis script is `jobs/h3-splat-pose-check.py` on the same branch.

Approved by the manager session "Impliment New Models". It queues **after the box's current jobs**. **RTX 3060 only**: no
4090, no pod. For the GPU Agent session only; the user types any further approval in that session's own chat. Run the steps
as written. Where a value is to be read from the box, read it and report it; do not guess. No code changes, no PR.

**What it answers.** This is the no-code first step of the splat-half plan. Can Depth Anything 3 (already in the engine,
Apache-2.0) recover the cameras of the generated H3 orbit (O2 of the H3 orbit job: 124 frames, 992x992, seed 42), as one clean
ring that closes on itself? If it can, a Gaussian-splat trainer can take DA3 poses and VGGT-1B (non-commercial) is not
needed. If it cannot, the splat series stops here.

DA3 attends at most 8 views per call (`Da3Model.MaxViews`). So each run is 8 frames:
- the ring runs spread 8 frames around the whole orbit;
- the seam runs put frames 1 and 124 (the orbit's first and last frame) in one call.

No parity is claimed. DA3-SMALL is the gating model because its CUDA lane is Verified. DA3-BASE has CPU parity only, so it is a
second opinion.

## Stop rule: weights

Do not download anything. Before building, check that both files exist and match their catalog sha256:
- `/mnt/model-storage/Models/Vision/DA3-SMALL/model.safetensors`: `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`
- `/mnt/model-storage/Models/Vision/DA3-BASE/model.safetensors`: `e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5`

Handle a missing or mismatched file as follows:
- **DA3-SMALL is missing or wrong:** stop and report what is there (`ls -la /mnt/model-storage/Models/Vision/`,
  `sha256sum`). Run nothing.
- **Only DA3-BASE is missing or wrong:** skip R2 and R4, run the rest, and say so.

Every command below also passes `--model-path` and `--set paths.allowDownloads=false`.

## Code

- **Pin:** main **`742e18a2886c7d114cd5119bfae60bd053b6a010`** (alpha.471).
- **Worktree:** reuse `.claude/worktrees/h3-orbit-run`.
- **Build:**

```
git -C <repo>/.claude/worktrees/h3-orbit-run fetch origin main
git -C <repo>/.claude/worktrees/h3-orbit-run checkout --detach 742e18a2886c7d114cd5119bfae60bd053b6a010
cd <repo>/.claude/worktrees/h3-orbit-run && dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -f net10.0 -c Release
git -C <repo> fetch origin manager/gpu-box-jobs
git -C <repo> show origin/manager/gpu-box-jobs:jobs/h3-splat-pose-check.py > /mnt/model-storage/outputs/h3-pose-check/pose_check.py
```

Create `/mnt/model-storage/outputs/h3-pose-check/` first. Record `git rev-parse HEAD` of the worktree.

## Inputs: which O2 frames

- **Source folder:** `/mnt/model-storage/outputs/h3-orbit/O2-full/h3-splat-orbit-frames-001/`. Its RGB frames are on mid-grey, and
  its `cameras.json` holds the nominal azimuths (frame k at `360 x (k-1) / 123` degrees).
- **Listing:** list the folder and report the RGB frame file names. They should be `frame_0001.png` to `frame_0124.png`, the same
  numbering as `rgba/`.
- **Which files:** use the RGB frames, not `rgba/`. If the names differ, map frame k to the k-th RGB frame in name order and say so.

Copy (do not link) each set into its own folder, named `fNNNN.png` after the frame number, with nothing else in the folder:

| Set | Folder | Frames | What it tests |
|---|---|---|---|
| ring | `/mnt/model-storage/outputs/h3-pose-check/in-ring/` | 1, 16, 32, 47, 63, 78, 94, 109 | 8 views about 44 degrees apart around the whole orbit |
| seam | `/mnt/model-storage/outputs/h3-pose-check/in-seam/` | 109, 113, 117, 121, 124, 1, 5, 9 | the join: frame 124 should be the same camera as frame 1 |

```
S=/mnt/model-storage/outputs/h3-orbit/O2-full/h3-splat-orbit-frames-001
D=/mnt/model-storage/outputs/h3-pose-check
mkdir -p $D/in-ring $D/in-seam
for f in 1 16 32 47 63 78 94 109; do cp $S/frame_$(printf %04d $f).png $D/in-ring/f$(printf %04d $f).png; done
for f in 109 113 117 121 124 1 5 9; do cp $S/frame_$(printf %04d $f).png $D/in-seam/f$(printf %04d $f).png; done
sha256sum $D/in-ring/* $D/in-seam/* > $D/inputs.sha256
```

## Gate and budget

- **Card:** the RTX 3060 only.
  - Find its index with `nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv`.
  - Run with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<that index>`, so the 4090 is invisible to the process.
  - It must be idle: under 1.5 GB used, utilisation under 15%, no other `HartsyInference.Cli`. Put the `nvidia-smi` check in
    the same command as the launch.
- **Lock:** take the box's GPU lock as for the last job (`mkdir <repo>/.claude/gpu-lock.d` plus a marker file
  `GPU Agent h3-pose-check $(date)`), or the 3060's own lock if the box keeps one per card. Release it when the job ends or dies.
- **Budget:**
  - Hard `timeout 600` on each of the four runs.
  - The whole job, including the build, stops at 45 minutes.
  - If a run passes its timeout, stop and report the log.
- **Logs:** each run's console goes to `$D/<run>.log` via `tee`.

## The runs

Common form (one call = one scene of 8 views; DA3 runs at about 504 px on the long side):

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<3060 index> timeout 600 dotnet \
  <worktree>/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll vision $D/<in-folder> \
  -m <model> --mode depth --model-path /mnt/model-storage/Models/Vision/<DA3-SMALL|DA3-BASE>/model.safetensors -b cuda \
  -o $D/<run> --set paths.modelsRoot=/mnt/model-storage/Models --set paths.allowDownloads=false \
  --set paths.sideModelAutofetch=false < /dev/null 2>&1 | tee $D/<run>.log
```

| Run | Input | Model | Gating |
|---|---|---|---|
| R1 | `in-ring` | `da3-s` (DA3-SMALL) | yes |
| R2 | `in-ring` | `da3-b` (DA3-BASE) | no, second opinion |
| R3 | `in-seam` | `da3-s` | yes |
| R4 | `in-seam` | `da3-b` | no, second opinion |

- **Output folder:** the CLI makes a run folder under `-o` and writes `view-00.*` to `view-07.*` there. View NN is the NN-th
  input file in name order, so `f0001.png` is view 00 in both sets. Each `view-NN.result.json` holds
  `camera.worldToCamera` (3x4 row-major world-to-camera `[R | t]`, OpenCV axes) and `fx`/`fy`/`cx`/`cy`.
- **Analysis:** stdlib Python, with no installs:

```
python3 -I $D/pose_check.py ring $D/in-ring $D/R1 $S/cameras.json $D/R1-ring.json
python3 -I $D/pose_check.py ring $D/in-ring $D/R2 $S/cameras.json $D/R2-ring.json
python3 -I $D/pose_check.py seam $D/in-seam $D/R3 $D/R3-seam.json
python3 -I $D/pose_check.py seam $D/in-seam $D/R4 $D/R4-seam.json
```

**What the script computes.** It fits the camera centres (`C = -R^T t`) to one plane and one circle, then reports:
- planarity: RMS height off the plane, divided by the radius;
- radius spread: coefficient of variation;
- recovered azimuth steps: they must all go one way and make one full turn;
- azimuth error against the nominal `cameras.json` angles, after a free offset and sign;
- look-at error: the angle between each optical axis and the ring centre;
- camera tilt against the ring plane.

For the seam it reports the rotation angle between frames 1 and 124, and their centre gap divided by the 1-to-5 step.

## Pass or fail

**PASS** when both of these hold:
- **R1 is a clean ring:** `clean_ring: true`. That means planarity at most 0.05, radius spread at most 0.10, every look-at
  error at most 10 degrees, and the 8 azimuth steps all in one direction making one full turn.
- **R3 closes:** `closes: true`. That means frame 124 is within 5 degrees of rotation of frame 1, and their centre gap is at
  most half the 1-to-5 step. The nominal 1-to-5 step is 11.7 degrees.

**FAIL** otherwise.

- **Non-gating figures:** the azimuth error against nominal is recorded but does not gate, because H3's orbit speed is not known
  to be even. R2 and R4 do not gate either. Report all of them, and say if DA3-BASE disagrees with DA3-SMALL.
- **Mirrored direction:** an orbit recovered clockwise instead of counter-clockwise is not a failure; the script reports it.

## What to record and send

- **Per run:**
  - the run folder listing;
  - every `view-NN.result.json`, copied next to the analysis JSON;
  - the script's JSON output;
  - wall time and peak 3060 memory from `nvidia-smi`, sampled every 2 s.
- **Ring runs, a per-frame table:** frame, nominal azimuth, recovered azimuth (offset- and sign-aligned), azimuth error, look-at
  error, tilt, fx.
- **Verdict:** the pass/fail line with the two gating numbers.
- **Folder:** everything under `/mnt/model-storage/outputs/h3-pose-check/`.
- **Results branch:** one commit to `box/h3-splat-pose-check-results` with the logs, the JSONs, `inputs.sha256` and the report,
  no frames and no force. If the box's rule is that a results commit needs the user's yes, hold it and say so.

Send the numbers, the verdict and the paths to the session that messaged you this job (reply to that message). If you cannot
reach it, message the manager session "Impliment New Models" (`local_6353515f-62b1-4741-90dc-94deb90bfd2e`).

**Not claimed.** This checks pose consistency only. It is not a reconstruction or a quality check, and it says nothing about the
frames between the sampled ones.
