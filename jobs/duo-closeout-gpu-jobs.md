# Duo close-out: GPU-box jobs G1 to G6 (RTX 4090 + RTX 3060), written 2026-12-08

Read with `git fetch origin manager/gpu-box-jobs && git show origin/manager/gpu-box-jobs:jobs/duo-closeout-gpu-jobs.md`.

Nothing here has run. These jobs are for the GPU Tester session only. The user types any approval in that session's own chat. Run the jobs
exactly as written. Where a step says **the box fills in**, take the value from the place it names, write it into the job's log, and report it.
Do not guess a value.

**Code: the pin.** G1, and every job from G3 on, runs `origin/main` at **`e05092b3baf812a6cfc2cc1833b90679c4371b77`** (`PIN`). Record
`git rev-parse HEAD` in every report.

`PIN` is #1667, the video-decoder clamp fix. It contains `adfb3a57d588671270b1a31270fbf02e71472b2b` (#1666, the history eviction-order
fix), checked with `git merge-base --is-ancestor`. That commit in turn contains `e5be4757117759ba5429376fa934525e8948de62`, and so every
earlier Duo PR:

- #1640, the early memory refusal;
- #1645, Qwen3-ASR in BF16 towers and `--speech-device`;
- #1647, the Intent cache's host file pages given back after upload. It is behind `vram.dropResidentFilePages`, which is on by default for a
  quant cache.

**What the box has run.** G0 ran at `adfb3a57d`, and G2 is running at `adfb3a57d`. Their results stand under that SHA: do not rerun them.
Next, in this order:

1. G0b rebuilds at `PIN` in a new worktree, and reruns the option checks.
2. G3, G1, G4, G4b, G5 and G6 run that build, under the usual card and cut-line rules.

**What changed since `adfb3a57d`:**

- **#1667 changes pixels only where tiles or frames overlap.** It moved the video VAE's clamp to after the tile and frame blends. So G2
  (`adfb3a57d`) and G3 (`PIN`) can differ at tile seams for that reason alone. G3's report must say whether its frames differ from G2's at
  the tile seams.
- **The live route lags upstream's demo by one block.** Upstream's live demo uses a different video decoder, SolarX, which the engine has
  not ported. So the live route (G5) carries one block (0.708 s) of extra video latency against upstream's demo. Say so beside G5's
  latency figures.

The page-cache job on `origin/page-cache-jobs` pinned the #1647 PR head. G1 replaces it on main.

**History, for the record only.** Earlier versions of this job pinned `e5be475…` (G0 and G1) and then `adfb3a57d` (every job). A G1 already
run at either SHA stands, since its page-cache timing depends on neither fix. If so, say which SHA it ran at, and do not run it again.

**What these jobs answer (plan C.3).**

| Job | Question | Cards | Budget |
|---|---|---|---|
| G1 | With the fix on, does the int8 DiT stay in the host page cache by chunk 3, and does the denoise time per chunk drop? | both | 45 min per arm |
| G2 | Do the pictures degrade past 10 s with the release's own steps and a face, with no Intent, no interruption and no history reset? | 4090 | 2 h |
| G3 | Which single setting causes the degradation? | 4090 | 2 h |
| G4 | The demo clip and the measured speed, with Qwen3-ASR, on the BF16 Realization | both | 3 h |
| G4b | Optional speed arm: G4 on the int8 Realization, only if G1 kept the int8 DiT resident | both | 2 h |
| G5 | Realised live cadence with the fix on | both | 90 min |
| G6 | The CLI default size, 576x768: a clip or the plan's refusal figures | both | 1 h |

**Cut line: G4b, G5 and G6 are below it. Run them only after G1 to G4 are done.**

**History memory after the fix.** The fix keeps one block more of history. So these figures will be larger than in the 12-05 report
(`DUO_V1_WEIGHTS.md`):

- the history bytes;
- the memory-plan lines and every refusal;
- how many blocks each window in G3's ladder keeps.

The PR gives these figures, **from PR #1666, computed, to be confirmed by the box's plan lines**:

| Figure | Before the fix | After |
|---|---|---|
| History at 320x384, window 51 (78 shared rows assumed) | 4.34 GB | 6.23 GB |
| Realization need in a conversation at J2's settings | 6.47 GB | about 8.36 GB |

That 8.36 GB is against the 9.34 GB available at J2's settings. So G4, with Qwen3-ASR on the 4090, has about 1.89 GB less room than the split
was computed for. Its first rerun rule (a smaller window) is likely to be needed.

Record the new figures as measured, from the `[Duo] ... history rows` and `Memory plan` lines. Report them beside the PR's figures. Do not
compare them with the 12-05 figures as if nothing had changed; where an old figure is quoted in this job, it is from before the fix.

**Order.** G0 is done and G2 is running. Run the rest one at a time, in this order: G0b, G3, G1, G4, then G4b, G5 and G6 below the cut line.

- G3 runs after G2 has ended, because G3's branch is chosen from G2's result.
- While the SwarmUI instance holds the 3060, the both-card jobs (G1, G4) wait, and the 4090-only job (G3) runs in the meantime.
- G4 needs the results of G1, G2 and G3.

**Nothing here is parity.** The jobs have:

- a stand-in portrait: a generated face of no real person, made with FLUX.2 Klein 4B at 768x1024 with seed 2222. It is
  `portraits/standin.png` on this courier branch, sha256 `35b82b9f0275c45b8739132c8b0fe01a8f1ca2a4d777ad06b8689bfa7e3ab1d7`;
- random Intent rows in G2 and G3;
- a scripted chat;
- a grey still as the user's camera.

Report every number as a measurement of this setup only.

## Standing rules (every job)

- **Devices.** Set `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0`, so that in-process `cuda:0` is the RTX 4090 and `cuda:1` is the
  RTX 3060. G2 and G3 use `CUDA_VISIBLE_DEVICES=1` alone, so they cannot touch the 3060. `nvidia-smi` numbers the cards in PCI bus order, so
  its index 1 must be the 4090. The gate checks that by name and refuses otherwise.
- **Free-check in the launch command.** Every launch command starts with the gate, and runs nothing unless the gate prints `GPU free`. The
  gate also prints `df -h / /mnt/model-storage`. Everything after the gate sits inside an `if ... fi`, so a busy card launches nothing and kills
  nothing.
- **The 3060 belongs to the SwarmUI instance while it generates.** Jobs that need both cards (G1, G4, G5, G6) wait for it. The gate allows an
  idle Swarm process of up to 1,500 MiB and rustdesk up to 1,024 MiB. Before the first launch of each of those jobs, ask the user in this
  chat for an explicit "GPU free", and wait for it. G2 and G3 gate on the 4090 alone.
- **Disk.** Nothing is written on the root volume outside the repo worktrees. Outputs, logs and scratch go under
  `/mnt/model-storage/scratch/duo-closeout` (`$G`), and so does `TMPDIR`.
- **No installs, and no downloads without the user's typed yes in this chat.** Every CLI run gets
  `--set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models`, so a missing file fails instead of being fetched. No
  pods.
- **No model deletions.** Nothing is deleted.
- **Named units.** Each run is a named systemd scope (`systemd-run --user --scope --unit=duo-gN-...`) under a hard `timeout`. A run is
  stopped by its unit name: `systemctl --user kill --signal=INT <unit>.scope`, then `systemctl --user stop <unit>.scope`. Never stop a run with
  `pkill -f`. If a run's log gains no new line for 25 minutes, stop it by its unit name and report how far it got.
- **Log level.** The CLI's default log level is Warning, and the lines these jobs read are Info lines: `[preload] ... advised away`,
  `Mapped the quant cache`, `[Qwen3-VL] Layer split`, `Recogniser ... placed`, `Heard`, `[Duo] Memory plan`, `[DuoRecipe] ...`. So every CLI run
  also gets `--set diagnostics.logLevel=info`. `--set` works on both `hartsy duo` and `hartsy video`: `Program.cs` takes it off every command
  line before the parser sees it.
- **Results go in git, as each job ends.** Commit and push them to the results branch `box/duo-closeout-results` (made in G0):
  - the logs, the `chunks.tsv` files, the sample CSVs, a short `SUMMARY.md` with the numbers, and the side-by-side frame PNGs;
  - no weights, no videos, and no raw frame folders.

  Stage files by explicit path (`git add box-results/duo-closeout/<job>`), and use `git add -u` for files already tracked. Never use
  `git add -A` or `git add .`. Never force-push. Add no `Co-Authored-By` or "Generated with" lines.
- **Show the user.** Show every output clip and every extracted or side-by-side frame to the user, in this chat or in an artifact. The user
  watches remotely on a phone.
- **Report to the manager after each job.** Send the numbers to the manager session by name: **"Impliment New Models"**.

Set these once per shell (the session knows `$REPO`, the box's HartsyInference checkout):

```
export PIN=e05092b3baf812a6cfc2cc1833b90679c4371b77 G=/mnt/model-storage/scratch/duo-closeout MR=/mnt/model-storage/Models
export WT=$REPO/.claude/worktrees/duo-closeout-e05092b RW=$REPO/.claude/worktrees/duo-closeout-results
export CLI=$WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll
export API=$WT/src/HartsyInference.API/bin/Release/net10.0/HartsyInference.API.dll
export LIVE=$WT/tools/DuoLiveClient/bin/Release/net10.0/DuoLiveClient.dll
export B=$MR/Duo/Duo-1.0-causal-base SPEECH=$MR/Duo/Duo-1.0-causal-base/speech
export Q4=/mnt/model-storage/scratch/quant-io/cache/intent-q4_k.gguf
export RI8=/mnt/model-storage/scratch/duo-live/rel-int8
export R12=/mnt/model-storage/scratch/duo-b1/rel-1.2-causal
export RDI8=/mnt/model-storage/scratch/duo-quant/rel-d-int8
export KN="--set paths.allowDownloads=false --set paths.modelsRoot=$MR --set vram.noAutopromote=true --set diagnostics.logLevel=info"
mkdir -p $G/logs $G/out $G/tmp $G/frames $G/script-g1 $G/script-g4 $G/portrait
```

The folders these jobs use:

- `RI8` is the int8 causal release folder that run J6 used, with the Q7 repack (fc2 unrotated). This path is the page-cache job's reading
  of it; G0 confirms it.
- `R12` is the BF16 1.2 causal release on the merge-at-load route (JOB B1d), which is J2's route.
- `RDI8` is the distilled int8 release (JOB Q5, every linear ConvRot).

The box fills in three more variables in G0: `RD`, `J2OUT` and `M1`. From G0b on, every job runs the build at `PIN`: `$CLI`, `$API` and
`$LIVE`. G0 and G2 ran the `adfb3a57d` build, in the worktree `.claude/worktrees/duo-closeout-adfb3a5`.

## G0 Build, inputs, scripts and option checks (no GPU; budget 45 min; done at `adfb3a57d`)

**G0 has run at `adfb3a57d`, and its results stand: do not run it again.** It is kept here as the record of what it did. Its inputs, fill
values, release folders, scripts and run folders are the ones every later job uses. Only the build moves to `PIN`, in G0b.

**Build.**

```
cd $REPO && git fetch origin && git merge-base --is-ancestor e5be4757117759ba5429376fa934525e8948de62 $PIN && echo "PIN contains e5be475" \
 && git worktree add --detach $WT $PIN && cd $WT && git rev-parse HEAD | tee $G/logs/g0-sha.log
timeout 1500 dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -c Release -f net10.0 > $G/logs/g0-build.log 2>&1; echo "cli exit $?" >> $G/logs/g0-build.log
timeout 1500 dotnet build src/HartsyInference.API/HartsyInference.API.csproj -c Release -f net10.0 >> $G/logs/g0-build.log 2>&1; echo "api exit $?" >> $G/logs/g0-build.log
timeout 600 dotnet build tools/DuoLiveClient/DuoLiveClient.csproj -c Release >> $G/logs/g0-build.log 2>&1; echo "client exit $?" >> $G/logs/g0-build.log
grep -E "exit [0-9]+$" $G/logs/g0-build.log; ls -la $CLI $API $LIVE
cd $REPO && { [ -d $RW ] || git worktree add -b box/duo-closeout-results $RW $PIN; } && mkdir -p $RW/box-results/duo-closeout
```

Over SSH, `dotnet` may need its PATH set, as in the earlier jobs. Stop and report if any build exit is not 0.

**Stand-in portrait.** It is on the courier branch: a generated face of no real person (FLUX.2 Klein 4B, 768x1024, seed 2222).

```
cd $REPO && git fetch origin manager/gpu-box-jobs && git cat-file -e origin/manager/gpu-box-jobs:portraits/standin.png \
 && git show origin/manager/gpu-box-jobs:portraits/standin.png > $G/portrait/standin.png && file $G/portrait/standin.png \
 && echo "35b82b9f0275c45b8739132c8b0fe01a8f1ca2a4d777ad06b8689bfa7e3ab1d7  $G/portrait/standin.png" | sha256sum -c - && ls -la $G/portrait
```

**Pass:**

- `file` reads `PNG image data, 768 x 1024, 8-bit/color RGB`;
- `sha256sum -c` prints `OK`;
- the file is 1,351,885 bytes.

If any check fails, stop and report it. Do not use another picture.

**Inputs (read only).**

```
{ ls -la $RI8 $RI8/realization $R12 $R12/realization $RDI8 $RDI8/realization $B $SPEECH $SPEECH/recognizer $SPEECH/forced-aligner $Q4
  grep -E '"(tool|quant|full_precision|lora_sha256|drop_adaln)"' $RI8/realization/merged/duo-repack-manifest.json
  grep -E '"(tool|quant|full_precision|lora_sha256|drop_adaln)"' $RDI8/realization/merged/duo-repack-manifest.json
  for f in $RI8/realization/complete.json $R12/realization/complete.json $RDI8/realization/complete.json; do echo "$f: $(head -c 300 $f 2>&1 | tr -d '\n')"; done
  for t in "-d $RI8/intent" "-d $RI8/intent_adapter" "-d $RI8/codec" "-d $R12/realization/backbone" "-d $R12/realization/dcp" \
    "-f $R12/realization/adaln_tables/duo_adaln_tables.safetensors" "-d $R12/codec" "-d $B/intent" "-d $B/intent_adapter" \
    "-f $SPEECH/recognizer/config.json" "-f $SPEECH/forced-aligner/config.json" "-f $MR/audio/stt/openai--whisper-base/config.json" "-f $Q4"; do
    test $t && echo "ok $t" || echo "MISSING $t"; done
  test -e $R12/realization/merged && echo "R12 HAS merged/ (not merge-at-load)" || echo "ok R12 has no merged/"
  echo "RDI8 dcp -> $(readlink $RDI8/realization/dcp)"; echo "RDI8 codec -> $(readlink $RDI8/codec)"
  which ffmpeg ffprobe curl; ffmpeg -version | head -1; command -v fincore || echo "no fincore"; command -v python3
  find /mnt/model-storage/scratch -maxdepth 4 -type d \( -iname 'j2*' -o -iname 'j6*' \) 2>/dev/null
  find /mnt/model-storage/scratch -maxdepth 3 -name '*.log' \( -iname 'j2*' -o -iname 'j6*' \) 2>/dev/null
  dotnet $CLI settings get vram.dropResidentFilePages; dotnet $CLI settings get diagnostics.logLevel
} > $G/logs/g0-inputs.log 2>&1; cat $G/logs/g0-inputs.log
```

Stop and report if any of these hold:

- a line says `MISSING`;
- R12 has `merged/`;
- RI8's manifest does not show `DuoRepack quantize` and a `full_precision` entry naming `mlp.fc2` (the Q7 repack), or its `lora_sha256` does
  not start with `05332963`;
- ffmpeg is missing;
- the `settings get vram.dropResidentFilePages` value line comes from the machine's settings file. The ON arm then would not be the
  default; report the line.

If neither `fincore` nor `python3` exists, the residency columns read 0. Say so, and run G1 for its times and `md0` reads only.

**The box fills in.** Write each value into `$G/logs/g0-fill.log` with the evidence it came from, and export it:

- `RD`: the distilled release folder of JOB B1b, which holds the distilled `dcp`, its 5-time AdaLN tables, `codec` and the backbone. RDI8's
  `realization/dcp` is a link into it (duo-dit-quant Q3 built it that way), so `RD` is the folder two levels above the `RDI8 dcp ->` target.
  `/mnt/model-storage/scratch/duo-quant/q0-ls.log` also names it.
  - Confirm `sha256sum $RD/realization/dcp/__0_0.distcp` starts with `27b0188a`.
  - Confirm `$RD/realization/backbone` and `$RD/realization/adaln_tables/duo_adaln_tables.safetensors` exist.
  - If the backbone is missing, stop and report.
- `J2OUT`: the output folder of run J2, the typed three-turn conversation at 320x384, Q4_K split 40,24, 510 frames. It is J2's `-o`, from
  J2's command line or log. The `find` above lists the candidates. Confirm `ls $J2OUT/frame_0510.png` exists. If no J2 frames survive, set
  `J2OUT=` (empty): G2 then extracts its own frames only, and says so.
- `M1`: the `-m` that J6 used, from J6's command line or log (expected `duo-v1-2-causal`).
  - Also write J6's whole command line into the fill log.
  - If J6 used a Q4_K cache other than `$Q4`, use J6's, and export it as `Q4`.
  - If J6 used other values than G1's for `--window-frames`, `--max-intent-tokens`, `--steps` or `--intent-split`, report them and use G1's
    as written. G1 fixes them.

**Release folders.** These are folders of symbolic links; nothing is copied.

- `rel-d-mal`: the distilled release without its merged repack, so that G2 and G3 take the BF16 merge-at-load route, J2's route.
- `rel4-d-mal` and `rel4-c-mal`: the same route with the Intent files added, for G4 (distilled, or causal if the manager overrides). The
  Intent, its adapter and the codecs are identical between the releases by sha256 (plan section 2.2).
- `rel4-distill`: the distilled int8 release with the Intent files, for G4b and G5.

```
mkdir -p $G/rel-d-mal/realization && ln -sfn $RD/codec $G/rel-d-mal/codec \
 && for d in backbone dcp adaln_tables; do ln -sfn $RD/realization/$d $G/rel-d-mal/realization/$d; done \
 && { [ -f $RD/realization/complete.json ] && ln -sfn $RD/realization/complete.json $G/rel-d-mal/realization/complete.json || true; } \
 && mkdir -p $G/rel4-d-mal && ln -sfn $G/rel-d-mal/realization $G/rel4-d-mal/realization && ln -sfn $RD/codec $G/rel4-d-mal/codec \
 && mkdir -p $G/rel4-c-mal && ln -sfn $R12/realization $G/rel4-c-mal/realization && ln -sfn $R12/codec $G/rel4-c-mal/codec \
 && mkdir -p $G/rel4-distill && ln -sfn $RDI8/realization $G/rel4-distill/realization && ln -sfn $RDI8/codec $G/rel4-distill/codec \
 && for r in rel4-d-mal rel4-c-mal rel4-distill; do ln -sfn $B/intent $G/$r/intent && ln -sfn $B/intent_adapter $G/$r/intent_adapter; done \
 && ls -laL $G/rel-d-mal $G/rel-d-mal/realization $G/rel4-d-mal $G/rel4-c-mal $G/rel4-distill $G/rel4-distill/realization
```

**Scripts.** The conversation scripts follow run S1: a spoken turn at 0 s, then typed turns at 9 s and 15 s. G1 uses the rainbow test
portrait, which J6 used; G4 uses the stand-in.

- G1 stops at 6 chunks (4.25 s), so only the spoken turn reaches it.
- G4 stops at 20 chunks (14.2 s), so the third turn, at chunk 21, never fires.

```
cp $WT/tests/HartsyInference.Engine.Tests/Fixtures/Duo/user_speech_16k.wav $G/script-g1/user.wav \
 && cp $WT/tests/HartsyInference.Diffusion.Tests/Fixtures/Duo/duo_l3_portrait_tall.png $G/script-g1/portrait.png \
 && cp $G/script-g1/user.wav $G/script-g4/user.wav && cp $G/portrait/standin.png $G/script-g4/portrait.png
for s in g1 g4; do cat > $G/script-$s/script.json <<'EOF'
{ "description": "You are a friendly assistant in a live video call. Listen to the user and answer briefly when they ask you something.",
  "portrait": "portrait.png",
  "turns": [ { "at": 0.0, "wav": "user.wav" },
             { "at": 9.0, "text": "Thanks. Can you tell me one more thing about it?" },
             { "at": 15.0, "text": "Sorry, stop there, that is enough." } ] }
EOF
done
```

**Helpers.** Write each of these once. `make_duo_run.py` and `resid.py` are standard-library Python 3, run with `python3 -I`. Nothing is
installed. The earlier duo-dit-quant and page-cache jobs ran Python the same way.

The gate takes `both` or `4090`:

```
cat > $G/gate.sh <<'EOF'
#!/bin/bash
# usage: gate.sh both|4090   prints "GPU free" or why not
df -h / /mnt/model-storage && free -g && nvidia-smi -L && nvidia-smi --query-gpu=index,name,memory.used --format=csv || exit 1
n1=$(nvidia-smi --query-gpu=name --format=csv,noheader -i 1)
echo "$n1" | grep -q 4090 || { echo "busy: nvidia-smi index 1 is '$n1', not the RTX 4090; stop and report"; exit 1; }
[ "$1" = 4090 ] && cards="1" || cards="0 1"
busy=0
for i in $cards; do
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i $i)
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $i)
  [ "$used" -lt 1500 ] || { echo "busy: card $i uses $used MiB"; busy=1; }
  while IFS=', ' read -r guuid pid mem; do
    [ "$guuid" = "$uuid" ] || continue
    args=$(ps -o args= -p "$pid" 2>/dev/null)
    if echo "$args" | grep -qi rustdesk && [ "$mem" -le 1024 ]; then continue; fi
    if echo "$args" | grep -qiE 'swarm|comfy' && [ "$mem" -le 1500 ]; then continue; fi
    echo "busy: card $i pid $pid ${mem} MiB: $args"; busy=1
  done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
done
[ "$busy" = 0 ] && echo "GPU free"
EOF
```

Residency, printed as `resident_bytes size_bytes path`. This is the page-cache job's `mincore` helper:

```
cat > $G/resid.py <<'EOF'
import ctypes, mmap, os, sys
libc = ctypes.CDLL("libc.so.6", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
page = os.sysconf("SC_PAGE_SIZE")
for path in sys.argv[1:]:
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        vec = ctypes.create_string_buffer((size + page - 1) // page)
        libc.mincore(addr, size, vec)
        resident = sum(b & 1 for b in vec.raw) * page
        libc.munmap(addr, size)
    finally:
        os.close(fd)
    print(min(resident, size), size, path)
EOF
```

The sampler runs every 5 s until it is killed, or takes one sample with `ONCE=1`. It writes one CSV line per sample:

- the time, and the chunks done (from `chunks.tsv`, which the CLI rewrites after every chunk) and the frames written;
- `MemFree`, `MemAvailable` and `Cached`;
- `md0` sectors read;
- the process's `RssFile` and `RssAnon`;
- the residency of the DiT shards, the Intent quant cache and the Intent's safetensors shards;
- both cards' memory.

```
cat > $G/sampler.sh <<'EOF'
#!/bin/bash
# usage: sampler.sh CSV PROCESS_PATTERN OUT_DIR DIT_DIR [INTENT_CACHE [INTENT_DIR]]
CSV=$1 PAT=$2 OUT=$3 DIT=$4 IC=$5 ID=$6
res() {
  [ $# -eq 0 ] && { echo "0 0"; return; }
  if command -v fincore >/dev/null 2>&1; then fincore --bytes --noheadings --output RES,SIZE "$@" 2>/dev/null
  elif command -v python3 >/dev/null 2>&1; then python3 -I $G/resid.py "$@"; else echo "0 0"; fi | awk '{r+=$1; s+=$2} END{printf "%d,%d", r, s}'
}
[ -s "$CSV" ] || echo "epoch,chunks,frames,memfree_kb,memavail_kb,cached_kb,md0_read_sectors,rss_file_kb,rss_anon_kb,dit_res,dit_size,icache_res,icache_size,ishards_res,ishards_size,gpu_mib" > "$CSV"
while true; do
  P=$(pgrep -n -f "$PAT"); rf=; ra=
  if [ -n "$P" ] && [ -r /proc/$P/status ]; then rf=$(awk '/^RssFile:/{print $2}' /proc/$P/status); ra=$(awk '/^RssAnon:/{print $2}' /proc/$P/status); fi
  ch=0; [ -f "$OUT/chunks.tsv" ] && ch=$(( $(wc -l < "$OUT/chunks.tsv") - 1 ))
  fr=$(find "$OUT" -name 'frame_*.png' 2>/dev/null | wc -l)
  mi=$(awk '/^MemFree:/{f=$2} /^MemAvailable:/{a=$2} /^Cached:/{c=$2} END{printf "%s,%s,%s", f, a, c}' /proc/meminfo)
  md=$(awk '{print $3}' /sys/block/md0/stat)
  dit=$(res $DIT/*.safetensors)
  if [ -n "$IC" ]; then ic=$(res $IC); else ic=0,0; fi
  if [ -n "$ID" ]; then is=$(res $ID/*.safetensors); else is=0,0; fi
  gpu=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '{printf "%s%s:%s", NR>1?"/":"", $1, $2}')
  echo "$(date +%s),$ch,$fr,$mi,$md,$rf,$ra,$dit,$ic,$is,$gpu" >> "$CSV"
  [ -n "$ONCE" ] && break
  sleep 5
done
EOF
```

The per-chunk boundaries, from a sample CSV. Each line gives the `md0` reads since the previous boundary (the first line counts from launch,
so it includes the load), and the state when the chunk count rose:

```
cat > $G/bounds.sh <<'EOF'
#!/bin/bash
awk -F, 'NR==1{next} !s{s=1; c=$2; m=$7; t0=$1}
 $2>c { printf "chunks done %d at +%d s: md0 %.0f MiB since the previous boundary; RssFile %.2f GiB; DiT resident %.1f%%; Intent cache resident %.1f%%; MemFree %.2f GiB; Cached %.2f GiB\n", $2, $1-t0, ($7-m)*512/1048576, $8/1048576, ($11>0?100*$10/$11:0), ($13>0?100*$12/$13:0), $4/1048576, $6/1048576; c=$2; m=$7 }' "$1"
EOF
```

The G1 warm-up, the same command before each arm:

1. It confirms that no earlier scope is running and that no process still maps the Intent cache.
2. It fills the host page cache by reading the BF16 1.2 backbone shards, which neither arm reads. This puts the host in J6's state (a full
   host, `MemFree` near 0).
3. It drops the cached pages of the int8 DiT shards, the Intent cache and the Intent shards, with `dd iflag=nocache count=0`. That needs no
   root. Pages that another process maps stay.

Each arm then starts with a full host and a cold DiT and Intent.

```
cat > $G/prep.sh <<'EOF'
#!/bin/bash
echo "== duo scopes still running:"; systemctl --user list-units --type=scope --no-legend 'duo-*'
echo "== processes mapping the Intent cache:"; grep -l "$(basename $Q4)" /proc/[0-9]*/maps 2>/dev/null
sync; S=$(date +%s); find -L $R12/realization/backbone -name '*.safetensors' -print0 | xargs -0 cat > /dev/null
echo "== filler read $(( $(date +%s) - S )) s"
for f in $RI8/realization/merged/*.safetensors $Q4 $RI8/intent/*.safetensors; do dd if="$f" iflag=nocache count=0 status=none; done
sleep 5; grep -E '^(MemFree|MemAvailable|Cached|Mapped):' /proc/meminfo
EOF
```

The frame picker. Chunk `k` holds frames `17k+1` to `17k+17` in both the video route and the conversation, so its middle frame is
`frame_(17k+9).png`. The picker copies that frame for chunks 2, 7, 12, 14, 17 and 19. When `J2OUT` is set, it also sets each one beside J2's
frame of the same index:

```
cat > $G/pick.sh <<'EOF'
#!/bin/bash
# usage: pick.sh OUTPUT_ROOT TAG
D=$(dirname "$(find "$1" -name frame_0001.png | head -1)"); echo "frames in $D: $(ls $D | grep -c '^frame_')"
for k in 2 7 12 14 17 19; do n=$(printf 'frame_%04d.png' $((17*k+9)))
  [ -f "$D/$n" ] || { echo "no $n (chunk $k)"; continue; }
  cp "$D/$n" "$G/frames/$2-chunk$k.png"
  if [ -n "$J2OUT" ] && [ -f "$J2OUT/$n" ]; then
    ffmpeg -nostdin -loglevel error -y -i "$D/$n" -i "$J2OUT/$n" -filter_complex hstack=inputs=2 "$G/frames/$2-vs-j2-chunk$k.png"
  fi
done; ls -la $G/frames/$2-*
EOF
chmod +x $G/gate.sh $G/sampler.sh $G/bounds.sh $G/prep.sh $G/pick.sh
```

**Run folders for G2 and G3** (`hartsy video --duo-run-folder`). The video route runs no Intent, so it reads its Intent rows from the folder.
The earlier B1 and Q jobs supplied them the same way. Each folder holds:

- `shared.bin`: 64 shared Intent rows of 5,120;
- per block: 16 body rows of 5,120, the initial video noise (`5 x tokens` rows of 96, with `tokens = (H/32)*(W/32)`) and the audio noise
  (58 rows of 32);
- for the distilled release, per block, 3 re-noise draws of each (`steps - 1`);
- the stand-in portrait, named as `referenceImage`. The engine encodes it into the reference rows; the folder holds no `referenceVideo`.

**The Intent rows are random draws (standard normal), not a real Intent's rows.** Say so in every G2 and G3 report.

The rows and the initial noise come from `Random(1234)`, and the re-noise from a separate `Random(5678)`. So the causal folder of G3 holds the
same rows and initial noise as G2's, and the two runs differ only in the release and the step count.

```
cat > $G/make_duo_run.py <<'EOF'
import json, os, random, shutil, sys
from array import array
# usage: python3 -I make_duo_run.py OUT WIDTH HEIGHT BLOCKS STEPS causal|distill PORTRAIT
out, width, height, blocks, steps, kind, portrait = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], sys.argv[7]
distilled = kind == "distill"
tokens = (height // 32) * (width // 32)
rng, rng_renoise = random.Random(1234), random.Random(5678)
os.makedirs(out)

def write(name, count, source):
    values = array("f", (source.gauss(0.0, 1.0) for _ in range(count)))
    if sys.byteorder != "little":
        values.byteswap()
    with open(os.path.join(out, name), "wb") as handle:
        values.tofile(handle)

write("shared.bin", 64 * 5120, rng)
entries = []
for block in range(blocks):
    write("body%d.bin" % block, 16 * 5120, rng)
    write("video%d.bin" % block, 5 * tokens * 96, rng)
    write("audio%d.bin" % block, 58 * 32, rng)
    entries.append({"bodyText": "body%d.bin" % block, "noiseVideo": "video%d.bin" % block, "noiseAudio": "audio%d.bin" % block})
if distilled:
    for block in range(blocks):
        write("rvideo%d.bin" % block, (steps - 1) * 5 * tokens * 96, rng_renoise)
        write("raudio%d.bin" % block, (steps - 1) * 58 * 32, rng_renoise)
        entries[block]["renoiseVideo"] = "rvideo%d.bin" % block
        entries[block]["renoiseAudio"] = "raudio%d.bin" % block
shutil.copyfile(portrait, os.path.join(out, "portrait.png"))
manifest = {"steps": steps, "shift": 5.0 if distilled else 1.0, "sharedText": "shared.bin", "referenceImage": "portrait.png", "blocks": entries}
with open(os.path.join(out, "manifest.json"), "w") as handle:
    json.dump(manifest, handle)
print(out, width, height, "tokens", tokens, "blocks", blocks, "steps", steps, kind)
EOF
cd $G && for spec in "run-g2-dry 2 4 distill" "run-g2 20 4 distill" "run-g3c 20 2 causal"; do set -- $spec; \
  timeout 600 python3 -I $G/make_duo_run.py $G/$1 320 384 $2 $3 $4 $G/portrait/standin.png; done > $G/logs/g0-runs.log 2>&1; cat $G/logs/g0-runs.log
cmp $G/run-g2/body19.bin $G/run-g3c/body19.bin && cmp $G/run-g2/video19.bin $G/run-g3c/video19.bin && echo "G2 and G3c share rows and noise"
```

The width comes first, so these folders are 320 wide and 384 high. That is J2's size.

**Option checks (no GPU; nothing loads).** These checks use the speech job's method. `hartsy duo` checks every option before it builds an
engine, and checks ffmpeg last. With `--ffmpeg no-such-ffmpeg`, a good command line therefore stops at the ffmpeg refusal. Each case below
must exit 1 and print `ffmpeg ('no-such-ffmpeg') does not run ...`.

There are five cases, one per line of the cases file:

1. G1's command;
2. G4 on the distilled BF16 release;
3. G4 on the causal BF16 release (the manager's override);
4. G4b on the distilled int8 release;
5. G6.

Any other message names the bad option: stop and report it.

```
cat > $G/option-cases.txt <<EOF
$G/script-g1 -m $M1 --model-path $RI8 --width 320 --height 384 --steps 2 --window-frames 51 --intent-split 40,24 --speech-model whisper:base --set vram.dropResidentFilePages=false
$G/script-g4 -m duo-v1-distill --model-path $G/rel4-d-mal --width 320 --height 384 --steps 4 --window-frames 51 --intent-split 36,28 --speech-engine qwen3-asr --speech-model $SPEECH --speech-device 0,cpu
$G/script-g4 -m duo-v1-2-causal --model-path $G/rel4-c-mal --width 320 --height 384 --steps 2 --window-frames 51 --intent-split 36,28 --speech-engine qwen3-asr --speech-model $SPEECH --speech-device 0,cpu
$G/script-g4 -m duo-v1-distill --model-path $G/rel4-distill --width 320 --height 384 --steps 4 --window-frames 51 --intent-split 36,28 --speech-engine qwen3-asr --speech-model $SPEECH --speech-device 0,cpu
$G/script-g4 -m duo-v1-distill --model-path $G/rel4-d-mal --steps 4 --window-frames 51 --intent-split 36,28 --speech-engine qwen3-asr --speech-model $SPEECH --speech-device 0,cpu
EOF
cat > $G/options.sh <<'EOF'
#!/bin/bash
# usage: options.sh CLI_DLL ; one option check per line of option-cases.txt
while IFS= read -r c; do
  echo "== $c"; timeout 120 dotnet $1 duo $c -b cuda --gpu 0 --seed 1 --intent-quant q4_k --intent-quant-cache $Q4 --intent-devices cuda:1 \
    --max-intent-tokens 4096 --max-chunks 1 --ffmpeg no-such-ffmpeg -o $G/out/option-check $KN 2>&1 < /dev/null | tail -2; echo "exit ${PIPESTATUS[0]}"
done < $G/option-cases.txt
EOF
chmod +x $G/options.sh && $G/options.sh $CLI > $G/logs/g0-options.log 2>&1; cat $G/logs/g0-options.log
```

The cases file is written with the variables expanded, so `M1` must be set before it is written.

**Report G0:**

- the SHA and the build exits;
- `g0-inputs.log`, `g0-fill.log` (`RD`, `J2OUT`, `M1`, J6's command line) and `g0-runs.log`;
- the `cmp` line and `g0-options.log`;
- one line of evidence for each item of the section **Filled in by the box, and not verified from source**, at the end of this job.

Then commit `g0-*.log` to `box-results/duo-closeout/G0/` and push. The first push is `git push -u origin box/duo-closeout-results`.

## G0b Rebuild at PIN `e05092b3b` (no GPU; budget 30 min; run it next)

G0 ran at `adfb3a57d`. Its inputs, fill values (`RD`, `J2OUT`, `M1`), release folders, scripts and run folders stand. Only the build moves
to `PIN`.

1. Set the variables again from "Set these once per shell". `WT` now names a new worktree, `duo-closeout-e05092b`. The `adfb3a57d`
   worktree stays in place, because G2 may still be running from it.
2. Export the fill values `RD`, `J2OUT` and `M1` again, from `$G/logs/g0-fill.log`.
3. Run the block below.

The block only builds, on the CPU, so it may run while G2 runs. If it overlaps G2, note the overlap in G2's report, since the build's CPU
load can slow G2's timings.

```
cd $REPO && git fetch origin && git merge-base --is-ancestor adfb3a57d588671270b1a31270fbf02e71472b2b $PIN && echo "PIN contains adfb3a57d" \
 && git worktree add --detach $WT $PIN && cd $WT && git rev-parse HEAD | tee $G/logs/g0b-sha.log && git log -1 --format='%H %s' | tee -a $G/logs/g0b-sha.log
timeout 1500 dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -c Release -f net10.0 > $G/logs/g0b-build.log 2>&1; echo "cli exit $?" >> $G/logs/g0b-build.log
timeout 1500 dotnet build src/HartsyInference.API/HartsyInference.API.csproj -c Release -f net10.0 >> $G/logs/g0b-build.log 2>&1; echo "api exit $?" >> $G/logs/g0b-build.log
timeout 600 dotnet build tools/DuoLiveClient/DuoLiveClient.csproj -c Release >> $G/logs/g0b-build.log 2>&1; echo "client exit $?" >> $G/logs/g0b-build.log
grep -E "exit [0-9]+$" $G/logs/g0b-build.log; ls -la $CLI $API $LIVE
$G/options.sh $CLI > $G/logs/g0b-options.log 2>&1; cat $G/logs/g0b-options.log
```

Stop and report if any of these hold:

- `PIN` does not contain `adfb3a57d`;
- `git -C $WT rev-parse HEAD` does not print `e05092b3baf812a6cfc2cc1833b90679c4371b77`;
- a build exit is not 0;
- an option check prints anything but the ffmpeg refusal.

Commit `g0b-*.log` to `box-results/duo-closeout/G0/` and push.

## G1 Page-cache A/B on main (both cards; budget 45 min per arm)

**What it runs.** The conversation of run J6: the int8 causal release (the Q7 repack) at 2 steps, 320x384, history window 51, seed 1. The
Intent is Q4_K, split 40,24 (4090 layers [0,40), 3060 [40,64)), with a 4,096-token context. The recogniser is Whisper base. The run stops at 6
chunks.

There are two arms, and one setting differs between them:

- **OFF:** `--set vram.dropResidentFilePages=false`, the old behaviour;
- **ON:** the setting left unset. The default is on for a quant cache.

Run OFF first, then ON. Before each arm, run the warm-up `prep.sh` and take one sample.

**Expectation, fixed before the run.** In ON:

- the `[preload] stage N: advised away X MiB` lines show non-zero MiB;
- the Intent cache's residency falls toward 0 after them;
- the DiT shards' residency rises toward 100% by chunk 3;
- the `md0` reads per chunk fall well below OFF's (about 61 GB per chunk in J6);
- the denoise time per chunk falls.

OFF should repeat J6:

- the Intent cache stays near 100% resident;
- the DiT stays near 40%;
- the denoise takes about 238 s per chunk.

The chunks' decisions and pictures are not a criterion. Report them if they differ between the arms.

**One arm.** Set `ARM=off EXTRA="--set vram.dropResidentFilePages=false"` for OFF, and `ARM=on EXTRA=""` for ON:

```
if $G/gate.sh both | tee -a $G/logs/gate.log | grep -q '^GPU free$'; then \
 timeout 900 $G/prep.sh > $G/logs/g1-$ARM-prep.log 2>&1; cat $G/logs/g1-$ARM-prep.log; \
 ONCE=1 $G/sampler.sh $G/logs/g1-$ARM-before.csv "HartsyInference.Cli.dll duo" $G/out/g1-$ARM $RI8/realization/merged $Q4 $RI8/intent; \
 cat $G/logs/g1-$ARM-before.csv; \
 ($G/sampler.sh $G/logs/g1-$ARM-samples.csv "HartsyInference.Cli.dll duo" $G/out/g1-$ARM $RI8/realization/merged $Q4 $RI8/intent & echo $! > $G/logs/sampler.pid); \
 systemd-run --user --scope --unit=duo-g1-$ARM -p MemoryMax=56G -p MemorySwapMax=0 /usr/bin/time -v -o $G/logs/g1-$ARM-time.log \
  timeout -s INT -k 900 2700 env TMPDIR=$G/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 \
  dotnet $CLI duo $G/script-g1 -m $M1 --model-path $RI8 -b cuda --gpu 0 --width 320 --height 384 --steps 2 --window-frames 51 --seed 1 \
   --intent-quant q4_k --intent-quant-cache $Q4 --intent-devices cuda:1 --intent-split 40,24 --max-intent-tokens 4096 --max-chunks 6 \
   --speech-model whisper:base -o $G/out/g1-$ARM $KN $EXTRA > $G/logs/g1-$ARM.log 2>&1; echo "exit $?" >> $G/logs/g1-$ARM.log; \
 sleep 10; kill $(cat $G/logs/sampler.pid); \
 tail -4 $G/logs/g1-$ARM.log; cat $G/out/g1-$ARM/chunks.tsv; $G/bounds.sh $G/logs/g1-$ARM-samples.csv; \
 grep -E "\[preload\]|Mapped the quant cache|Writing the quant cache|rebuilding it|\[mmap\]|Layer split|uploaded per use|Reading the int8|Quantized repack|Memory plan|open [0-9.]+ s|Heard|does not fit|OOM|OutOfVram" $G/logs/g1-$ARM.log; \
 grep -E "Maximum resident|Elapsed \(wall|Exit status" $G/logs/g1-$ARM-time.log; \
else tail -4 $G/logs/gate.log; echo "GPU busy: not launched"; fi
```

The arm's scope is `duo-g1-$ARM`. Before ON starts, `systemctl --user is-active duo-g1-off.scope` must print `inactive`.

**The arm is valid only if its log agrees.**

- **Both arms:** the log shows `Mapped the quant cache` and no `Writing the quant cache` or `rebuilding it` line. If an arm rebuilt the
  cache, discard the arm, run `sync`, and rerun it once.
- **Both arms:** the log shows `Reading the int8 quantized repack`, and its `Quantized repack: N int8 block linears, 0 widened ...` line reads
  `0 widened`. Report N: the Q7 repack's count is not recorded.
- **OFF:** no `advised away` line.
- **ON:** an `advised away` line with non-zero MiB for each stage whose `kept=` is above 0.
  - Sum the `of Y MiB mapped` figures. Expect about 16,740 MiB for the cache plus 1,481 MiB for the BF16 head, about 18,200 MiB in all.
  - **Abort rule:** if ON's lines are missing or read `advised away 0.0 MiB`, stop the arm at once
    (`systemctl --user stop duo-g1-on.scope`). Report those lines with any `[mmap] madvise` or `[mmap] posix_fadvise` warning. The kernel
    refused the advice.
- **Comparability:** the arms are compared only if both `-before.csv` samples show these. If not, run `prep.sh` again and rerun the arm
  once.
  - DiT residency at or below 5%;
  - Intent cache residency at or below 5%;
  - `MemAvailable` within 4 GiB of each other.

**Chunk numbering.** "Chunk 3" means the third chunk done. `bounds.sh` counts chunks done, and its line `chunks done 3` is the boundary
after the third chunk. `chunks.tsv` numbers its rows from 0, so the third to sixth chunks are its rows 2 to 5.

**Pass for the fix:** in ON, the DiT is at least 90% resident at the `chunks done 3` boundary, and the mean `denoise_ms` of `chunks.tsv`
rows 2 to 5 is below OFF's. Anything else is a result: report it as measured.

**The page-cache setting for G4 and G5 (decided here).** G4 and G5 keep the default (on), unless one of these holds:

- ON's mean `denoise_ms` over `chunks.tsv` rows 2 to 5 is more than 10% above OFF's;
- ON's mean `intent_ms` is more than twice OFF's, which is a sign of re-faults.

If either holds, they run with `--set vram.dropResidentFilePages=false`. Write the decision and its numbers in `SUMMARY.md`.

**Report G1, per arm:**

- **Run:** the SHA, the exact command, the exit code, and the wall time and max RSS from `time -v`.
- **Log lines:**
  - every `[preload]` line (the `kept=` and `advised away` lines), with the two MiB sums;
  - the `Mapped the quant cache` line and any `[mmap]` warning;
  - the `open N s` plan line;
  - the `Layer split` line.
- **Per chunk:** a table with one row per chunk:
  - `denoise_ms`, `decode_ms` and `intent_ms` from `chunks.tsv`;
  - the `md0` MiB read, from `bounds.sh`;
  - `RssFile` at the chunk's end.
- **State:** `MemFree`, `Cached`, DiT residency and Intent-cache residency at four points:
  - before the arm (`-before.csv`);
  - at the `chunks done 1`, `3` and `6` boundaries (`bounds.sh`).
- **Verdict:** ON against OFF, against the expectation above, and the setting chosen for G4 and G5.

Commit `g1-*` logs, `g1-*-samples.csv`, `g1-*-before.csv`, both `chunks.tsv` (renamed `g1-off-chunks.tsv` and `g1-on-chunks.tsv`) and
`SUMMARY.md` to `box-results/duo-closeout/G1/`, and push. Show the user both arms' `video.mp4` from `$G/out/g1-off` and `$G/out/g1-on`.

## G2 Realization only: distilled at its own 4 steps, 20 chunks, the stand-in face (4090 only; budget 2 h)

**The pin.** G2 runs at `adfb3a57d588671270b1a31270fbf02e71472b2b`, which holds the eviction-order fix (#1666). It is running there
now, and its results stand under that SHA: do not restart it at `PIN`. Report that SHA in every G2 result.

G3 and every job after it run at `PIN` (`e05092b3b`), the G0b build. #1667 changes pixels only in tile and frame overlaps, so G2's frames
compare with G3's everywhere except at those seams.

**Memory figures after the fix are new.** Record from each log:

- the `[Duo] N blocks, S steps each, H history rows` line;
- the `[Duo] Memory plan` line.

Report them beside the PR's computed figures at the top of this job. Do not present a difference from the 12-05 figures as a change in the
run.

**What it runs.** `hartsy video --duo-run-folder` with:

- the distilled release (`duo-v1-distill`) at its own 4 steps, shift 5 (from the release);
- 320x384, 20 blocks (340 frames, one 0.708 s chunk per block);
- history window 51 frames, as J2 had;
- the stand-in portrait;
- no Intent and no interruption.

The Realization takes the BF16 merge-at-load route, J2's route, from `$G/rel-d-mal`. Its log must show
`[DuoRecipe] merged 317 LoRA modules` and `AdaLN tables: 5 times`. JOB B1b showed the merged route gives byte-identical frames, but cold it
takes about 140 s per step, so it would not fit the budget.

**Host memory.** Merge-at-load peaked at a `RssAnon` of 39.5 GiB in JOB B1. The launch therefore also needs `MemAvailable` of at least 48 GiB,
under a 54G scope cap. That keeps the host clear of the SwarmUI process.

**Dry run first: 2 blocks (34 frames); budget 25 min.** It checks the run folder, the portrait encode, the step grid and the route before the
2 h run:

```
if $G/gate.sh 4090 | tee -a $G/logs/gate.log | grep -q '^GPU free$' && [ $(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo) -ge 48 ]; then \
 (nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 -lms 1000 > $G/logs/g2dry-gpu.csv & echo $! > $G/logs/smi.pid); \
 systemd-run --user --scope --unit=duo-g2-dry -p MemoryMax=54G -p MemorySwapMax=0 /usr/bin/time -v -o $G/logs/g2dry-time.log timeout 1500 \
  env TMPDIR=$G/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 dotnet $CLI video -m duo-v1-distill --model-path $G/rel-d-mal \
   --duo-run-folder $G/run-g2-dry --frames 34 --steps 4 -b cuda --gpu 0 --width 320 --height 384 --duo-window-frames 51 --seed 1 \
   -o $G/out/g2-dry $KN > $G/logs/g2dry.log 2>&1; echo "exit $?" >> $G/logs/g2dry.log; kill $(cat $G/logs/smi.pid); \
 echo "GPU peak $(sort -n $G/logs/g2dry-gpu.csv | tail -1) MiB" >> $G/logs/g2dry.log; tail -6 $G/logs/g2dry.log; \
 grep -E "merged 317|Reading the|AdaLN tables|Memory plan|blocks, .* steps each|Reference:|DiT .* GB with reserve|Device memory at a|needs about|OOM|OutOfVram" $G/logs/g2dry.log; \
 grep -E "Maximum resident|Elapsed \(wall" $G/logs/g2dry-time.log; find $G/out/g2-dry -name video.mp4 -o -name audio.wav | xargs ls -la; \
else tail -4 $G/logs/gate.log; free -g; echo "not launched: the 4090 or host memory is busy"; fi
```

**Pass:**

- exit 0;
- 34 frames, `audio.wav` and `video.mp4` written;
- the log shows `merged 317 LoRA modules`, `AdaLN tables: 5 times` and a `Reference: ... portrait` line.

A run-folder refusal names its file and the expected byte count: report it and stop.

**Projection.** Take the load time as the time to the first step line (an upper bound, since the log is buffered). G2's time is about the load
time plus 20 times the second block's time (its steps, its commit and its decode). If that projection passes 110 min, report it to the manager
before G2 and wait.

**G2 itself.** This is the dry-run command with these changes:

- `--duo-run-folder $G/run-g2 --frames 340`;
- `-o $G/out/g2`, logs `g2*` and unit `duo-g2`;
- `timeout 7200`;
- the sampler beside the run: `($G/sampler.sh $G/logs/g2-samples.csv "HartsyInference.Cli.dll video" $G/out/g2 $G/rel-d-mal/realization/backbone & echo $! > $G/logs/sampler.pid)`,
  started before the launch and killed with the `smi` one.

The video route writes its frames when the run ends, so a run stopped by its timeout leaves nothing. Hence the projection.

Then pick the frames:

```
$G/pick.sh $G/out/g2 g2; ffprobe -v error -show_entries format=duration:stream=nb_frames -of compact $(find $G/out/g2 -name video.mp4)
```

**Report G2:**

- the exit code, the wall time and max RSS, and the GPU peak;
- the step times the CLI prints;
- the `Memory plan`, `blocks ... steps each` and `DiT ... GB with reserve` lines;
- every `Device memory at a ... decode` line;
- the six frames at chunks 2, 7, 12, 14, 17 and 19, and their side-by-sides with J2.

Say in the report:

- the Intent rows are random draws;
- J2 had a real Intent, the rainbow test portrait, the causal release and 2 steps;
- so a difference from J2 is not attributed to any one setting.

**The branch for G3.** Show the user the clip and the frames, and ask in this chat: "G2: do the pictures degrade past 10 s (hatching,
colour smear, streaks, as in J2), or are they clean?" The user's answer picks G3's branch. If the user has not answered within 15 minutes,
decide from your own reading of the frames, and write that you did and why.

Commit `g2*` logs, `g2-samples.csv`, the six `g2-chunk*.png` and the `g2-vs-j2-*.png`, and `SUMMARY.md` to `box-results/duo-closeout/G2/`,
and push. Report to the manager with the branch chosen.

## G3 One change from G2 (4090 only; budget 2 h)

The G2 command, with exactly one change, chosen by G2's branch. Use the same gate, host-memory check, sampler and frame picker. Name the
logs, the unit and the output `g3-...`.

**Branch A, G2 degrades: the history window.** Upstream's default window is 144 frames (the `video` command's default too). The window
counts whole 17-frame blocks. Try the windows in this order and keep the first one the memory plan accepts:

| Window (frames) | History blocks kept before the fix | After the fix (PIN) |
|---|---|---|
| 144 | 7 | one more; record it from the log |
| 119 | 6 | one more; record it from the log |
| 102 | 5 | one more; record it from the log |
| 85 | 4 | one more; record it from the log |
| 68 | 3 | one more; record it from the log |

Under the old rule, 136 keeps the same as 144, so the ladder skips it.

The middle column is the old rule. The fix keeps one block more, so each window's history, and every refusal's figures, are larger than they
were before the fix. For each window, record the `[Duo] ... history rows` line, or the refusal line, as measured.

A refusal comes in seconds, before the merge. It is a result: record its line.

```
for WIN in 144 119 102 85 68; do
 if $G/gate.sh 4090 | tee -a $G/logs/gate.log | grep -q '^GPU free$' && [ $(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo) -ge 48 ]; then
  ($G/sampler.sh $G/logs/g3-win$WIN-samples.csv "HartsyInference.Cli.dll video" $G/out/g3-win$WIN $G/rel-d-mal/realization/backbone & echo $! > $G/logs/sampler.pid)
  systemd-run --user --scope --unit=duo-g3-win$WIN -p MemoryMax=54G -p MemorySwapMax=0 /usr/bin/time -v -o $G/logs/g3-win$WIN-time.log timeout 7200 \
   env TMPDIR=$G/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 dotnet $CLI video -m duo-v1-distill --model-path $G/rel-d-mal \
    --duo-run-folder $G/run-g2 --frames 340 --steps 4 -b cuda --gpu 0 --width 320 --height 384 --duo-window-frames $WIN --seed 1 \
    -o $G/out/g3-win$WIN $KN > $G/logs/g3-win$WIN.log 2>&1; E=$?; echo "exit $E" >> $G/logs/g3-win$WIN.log; kill $(cat $G/logs/sampler.pid)
  grep -E "needs about|does not fit|pass the cached forward|Memory plan" $G/logs/g3-win$WIN.log | tee -a $G/logs/g3-refusals.log
  [ "$E" = 0 ] && { echo "window $WIN accepted and ran"; break; }
  grep -qE "needs about|does not fit|pass the cached forward" $G/logs/g3-win$WIN.log || { echo "window $WIN failed without a plan refusal: stop and report"; break; }
 else tail -4 $G/logs/gate.log; echo "not launched: the 4090 or host memory is busy"; break; fi
done
```

If every window is refused, report the five refusal lines. G3 has then answered "no larger window fits". Then pick the frames:
`$G/pick.sh $G/out/g3-win<accepted> g3`.

**Branch B, G2 is clean: the causal release at 2 steps (J2's setting).** Make these changes to the G2 command:

- `-m duo-v1-2-causal --model-path $R12 --steps 2 --duo-run-folder $G/run-g3c`;
- the sampler's DiT folder `$R12/realization/backbone`;
- `-o $G/out/g3-causal`, unit `duo-g3-causal`, logs `g3-causal*`.

`run-g3c` holds G2's rows and initial noise. The log must show `merged 317 LoRA modules` and `AdaLN tables: 51 times`. Then pick the frames:
`$G/pick.sh $G/out/g3-causal g3`.

**Report G3:** as for G2, plus:

- the branch and the one setting changed;
- the build: G3 runs at `PIN` (`e05092b3b`) and G2 ran at `adfb3a57d`. #1667 moved the video VAE's clamp to after the tile and frame blends,
  so pixels can change in overlap regions only. Say whether G3's frames differ from G2's at the tile seams (the overlap bands of the
  decoder's tiles, and the first frames of each block). A difference only there is #1667's, not the one setting's;
- for branch A, every refusal line with its figures (history, denoise peak, available);
- the frames beside G2's at the same chunks, made with
  `ffmpeg -nostdin -loglevel error -y -i $G/frames/g2-chunkK.png -i $G/frames/g3-chunkK.png -filter_complex hstack=inputs=2 $G/frames/g2-vs-g3-chunkK.png`
  for each K.

Ask the user the same question about G3's frames. Commit the results to `box-results/duo-closeout/G3/` and push.

**What G3 hands to G4:**

| G2 | G3 | G4's release, steps and window |
|---|---|---|
| clean | causal 2 steps clean | distilled, 4 steps, window 51 |
| clean | causal 2 steps degrades | distilled, 4 steps, window 51 (the causal 2-step setting is the cause) |
| degrades | a larger window is clean | distilled, 4 steps, G3's window |
| degrades | a larger window still degrades, or none fits | distilled, 4 steps, window 51; the cause is still open |

Write the line in `SUMMARY.md`. The manager may override it: wait 30 minutes after the G3 report for a line of the form
`G4: MODEL=... REL=... STEPS=... WINDOW=...`. Without one, use the table.

## G4 Full conversation on the BF16 Realization, Qwen3-ASR, the stand-in face, 20 chunks (both cards; budget 3 h)

**What it runs.** `hartsy duo` with:

- the S1 script (a spoken turn, then typed turns) and the stand-in portrait;
- the release, steps and window from G3's table;
- the page-cache setting from G1;
- the recogniser `qwen3-asr` from the release's `speech/` folder. Its towers are BF16 by default since #1645; no flag sets that.

**Realization form: BF16 merge-at-load, the primary arm.** It is the quality reference, J2's route, and the route the Qwen3-ASR split was
computed beside.

- **Distilled (the table's choice):** `REL4=$G/rel4-d-mal MODEL4=duo-v1-distill STEPS4=4`. The log must show `merged 317 LoRA modules` and
  `AdaLN tables: 5 times`.
- **Causal (only on the manager's override):** `REL4=$G/rel4-c-mal MODEL4=duo-v1-2-causal STEPS4=2`. The log must show `AdaLN tables: 51 times`.

**Placement (from the Qwen3-ASR fit job, `origin/duo-asr-fit-jobs:jobs/duo-asr-fit-gpu-jobs.md`):**

- `--speech-device 0,cpu`: the recogniser on the 4090, the forced aligner on the CPU;
- `--intent-split 36,28`.

That job computed the split for window 51 beside the BF16 Realization's 6.47 GB, from before the eviction fix, and left the 4090 a margin
of 0.47 GB (computed). PR #1666 changes the figures (computed, to be confirmed by the box's plan lines): at J2's settings the Realization
needs about 8.36 GB against the 9.34 GB available, which is about 1.89 GB less room. That is more than the margin, so a refusal naming the
4090 is likely at window 51. The first rerun rule below (a smaller window) is then expected to be needed.

**Host memory.** Merge-at-load holds the merged DiT in host memory: a `RssAnon` of 39.5 GiB in JOB B1. Beside it sit the Intent and the CPU
aligner, which is about 5 GB in F32. J2 ran this route with the Intent; its host peak is not recorded. So:

- the scope cap is `MemoryMax=58G`;
- the launch also needs `MemAvailable` of at least 54 GiB.

Report the peaks of `RssAnon` and `RssFile`.

Set the variables first:

- `REL4`, `MODEL4`, `STEPS4` and `WIN4` from G3's table (or the manager's line);
- `PC4=""`, or `PC4="--set vram.dropResidentFilePages=false"` if G1 chose off;
- `SPLIT4=36,28`;
- `MAXC4` from the projection below.

**Projection (before the launch).** The time per chunk comes from J2: 215 s per chunk for the causal release at 2 steps, on this route with
the Intent. That figure is from before the eviction fix.

- **Per chunk:** for the distilled release at 4 steps (4 steps and a commit, against 2 and a commit), multiply by 5/3, about 358 s. For the
  causal release, take 215 s.
- **Open:** 10 minutes (the merge at load, the Intent and Qwen3-ASR).
- **Total:** the open plus 20 times the per-chunk time. For the distilled release, that is about 130 min.

If the total passes 165 min, set `MAXC4` to the number of chunks that fits in 165 min (at least 6), and tell the manager before the launch.
Otherwise set `MAXC4=20`. A run that ends at `--max-chunks` exits 0, with a muxed clip and its sound.

```
if $G/gate.sh both | tee -a $G/logs/gate.log | grep -q '^GPU free$' && [ $(awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo) -ge 54 ]; then \
 ($G/sampler.sh $G/logs/g4-samples.csv "HartsyInference.Cli.dll duo" $G/out/g4 $REL4/realization/backbone $Q4 $REL4/intent & echo $! > $G/logs/sampler.pid); \
 (nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -lms 2000 > $G/logs/g4-gpu2s.log & echo $! > $G/logs/smi.pid); \
 systemd-run --user --scope --unit=duo-g4 -p MemoryMax=58G -p MemorySwapMax=0 /usr/bin/time -v -o $G/logs/g4-time.log \
  timeout -s INT -k 900 10800 env TMPDIR=$G/tmp CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 \
  dotnet $CLI duo $G/script-g4 -m $MODEL4 --model-path $REL4 -b cuda --gpu 0 --width 320 --height 384 --steps $STEPS4 --window-frames $WIN4 \
   --seed 1 --intent-quant q4_k --intent-quant-cache $Q4 --intent-devices cuda:1 --intent-split $SPLIT4 --max-intent-tokens 4096 --max-chunks $MAXC4 \
   --speech-engine qwen3-asr --speech-model $SPEECH --speech-device 0,cpu -o $G/out/g4 $KN $PC4 > $G/logs/g4.log 2>&1; \
 echo "exit $?" >> $G/logs/g4.log; sleep 10; kill $(cat $G/logs/sampler.pid) $(cat $G/logs/smi.pid); \
 tail -6 $G/logs/g4.log; cat $G/out/g4/chunks.tsv; $G/bounds.sh $G/logs/g4-samples.csv; \
 grep -E "Recogniser|Memory plan|history rows|open [0-9.]+ s|Layer split|uploaded per use|\[preload\]|merged 317|AdaLN tables|Heard|does not fit|OutOfVram|out of memory" $G/logs/g4.log | head -60; \
 grep -E "Maximum resident|Elapsed \(wall" $G/logs/g4-time.log; \
else tail -4 $G/logs/gate.log; free -g; echo "not launched: GPU or host memory busy"; fi
```

**What happens at the timeout.** The timeout sends SIGINT, and the CLI cancels. The conversation checks for the cancel at the start of each
chunk, and passes it to the Realization's denoise, so the cancel lands within the current chunk. The recorder then writes `audio.wav` and
`video.mp4` from the chunks done, and the CLI exits 130. `-k 900` kills the run only if it is still alive 15 minutes after the SIGINT. A
clip cut by the timeout is shorter than asked, which is why the projection comes first.

**Refusals at open are results.** An open refusal takes a few minutes. Allow at most two reruns, in this order, each with `-o $G/out/g4r1`
(then `g4r2`), logs `g4r1*` (then `g4r2*`) and units `duo-g4r1` (then `duo-g4r2`):

1. If the refusal names the 4090, rerun with a smaller window:
   - `WIN4=51` if `WIN4` was above 51;
   - `WIN4=34` (the smallest the CLI takes) if it was 51.

   A run at window 34 keeps less history than J2's 51, and less than G2 and G3 measured. Say so beside the clip.
2. If the rerun is refused again, or the first refusal names the 3060, follow the ASR-fit job:
   - if the refusal names the 4090, rerun with `SPLIT4=35,29`;
   - if it names the 3060, rerun with `SPLIT4=37,27`.

Report every refusal's full text. A refusal after these is the result. An out-of-memory error mid-run is a defect. Report:

- the chunk and the stage it happened in;
- the last 40 log lines;
- the 4090's samples for the 30 s before it.

Do not retry it.

**Pass:**

- exit 0 (or 130 at the timeout), with `video.mp4` written;
- `Recogniser (qwen3-asr) placed: N GB on ... (cuda:0 ...)` with N near 4.09, and the aligner's `placed ... (cpu)` line;
- a `Heard N words ...` line whose words include "lights" and "kitchen".

**Report G4:**

- **Run:** the settings line (release, steps, window, page-cache setting, split), the exact command, the exit code, and the wall time and
  max RSS.
- **Opening and placement:** the `open N s; ...` plan line, both `Recogniser ... placed` lines, the `Layer split` line and any
  `uploaded per use` line.
- **Per stage:** the whole `chunks.tsv`, with:
  - the mean and max `end_to_end_ms`;
  - the mean `asr_ms`, `intent_ms`, `denoise_ms` and `decode_ms`;
  - the mean and worst `real_time_factor`.
- **Memory:**
  - the `history rows` and `Memory plan` lines (new figures after the fix);
  - the host `RssAnon` and `RssFile` peaks from `g4-samples.csv`;
  - `bounds.sh` per chunk;
  - the 4090's peak from `g4-gpu2s.log`.
- **Output:**
  - `video.mp4` with its audio: its size, and its duration from `ffprobe`;
  - the frames at chunks 2, 7, 12, 14, 17 and 19 (`$G/pick.sh $G/out/g4 g4`);
  - which chunks spoke, and where `interrupted` is true.

Show the user the clip with sound and the frames, and ask whether the clip is acceptable for its length. Commit the results to
`box-results/duo-closeout/G4/` and push.

## Cut line. G4b, G5 and G6 run only after G1 to G4 are done.

## G4b Optional speed arm: G4 on the int8 Realization (both cards; budget 2 h)

**Run G4b only if G1 passed for the fix**, that is, if in ON the int8 DiT was at least 90% resident at the `chunks done 3` boundary.
Otherwise skip it, and say why.

**G4b is a speed arm, not a quality reference.** The distilled int8 DiT on the box is the JOB Q5 repack:

- every linear in it is ConvRot int8, and no fc2-unrotated (Q7) form of it exists;
- its frames differed from BF16 by a mean of 21.34 levels of 255 on random inputs, with no bound set.

So report its times, and show its clip labelled "int8 speed arm". Do not judge quality from it.

Use G4's final command (after any rerun), with these changes:

- the release folder:
  - distilled: `REL4=$G/rel4-distill`;
  - causal (if G4 ran causal): `REL4=$RI8 MODEL4=$M1`;
- the sampler's DiT folder `$REL4/realization/merged`;
- `MemoryMax=52G`, with no `MemAvailable` check;
- `timeout -s INT -k 900 7200`;
- `-o $G/out/g4b`, unit `duo-g4b`, logs `g4b*`.

Before the launch, project its time from G1's chosen arm:

- per chunk: the mean `end_to_end_ms` of `chunks.tsv` rows 2 to 5, times 5/3 for the distilled release;
- open: G1's open time plus 3 minutes for Qwen3-ASR.

If the total passes 100 min, lower `--max-chunks` to fit, as in G4.

The log must show `Reading the int8 quantized repack` and `0 widened`. Report as G4, with each per-stage mean set beside G4's. Commit the
results to `box-results/duo-closeout/G4b/` and push.

## G5 Live route, distilled int8 at 4 steps, 12-chunk cap (both cards; budget 90 min)

**Against upstream's demo.** Upstream's live demo uses a different video decoder, SolarX, which the engine has not ported. So this route
carries one block (0.708 s) of extra video latency against upstream's demo. State that beside every latency figure in the G5 report.

This runs `GET /v1/native/duo/ws` as `jobs/duo-live-gpu-jobs.md` (L1 and L2) does, with this job's paths:

- the distilled int8 release at its own 4 steps (`duo-v1-distill`), as L1 ran. The folder is `$G/rel4-distill`: the JOB Q5 repack, with the
  Intent files linked in. As in G4b, its pictures are not a quality reference;
- the Intent at Q4_K, split 40,24;
- the Whisper recogniser;
- the stand-in portrait;
- the page-cache setting from G1.

The server reads its settings from `$G/home`. Every path in the open message is relative to the models root, `/mnt/model-storage`.

```
mkdir -p $G/home/.config/hartsyinference $G/live
cat > $G/home/.config/hartsyinference/settings.json <<'EOF'
{ "settings": { "paths.modelsRoot": "/mnt/model-storage", "paths.allowDownloads": false, "vram.noAutopromote": true } }
EOF
cat > $G/live/open-int8.json <<'EOF'
{ "session": { "model": "duo-v1-distill", "modelPath": "scratch/duo-closeout/rel4-distill", "portrait": "",
    "description": "You are a friendly assistant in a live video call. Listen to the user and answer briefly when they ask you something.",
    "width": 320, "height": 384, "steps": 4, "windowFrames": 51, "seed": 1, "maxIntentTokens": 4096,
    "intentQuant": "q4_k", "intentQuantCache": "scratch/quant-io/cache/intent-q4_k.gguf", "intentDevices": ["cuda:1"], "intentStageLayers": [40, 24],
    "speechModel": "Models/audio/stt/openai--whisper-base" },
  "leadChunks": 1, "maxAheadChunks": 2, "turns": "vad", "vadSilenceMs": 1200, "format": "pcm16", "imageFormat": "png" }
EOF
cat $G/live/open-int8.json
```

Edit this file if G0 changed a path: `intentQuantCache` is `$Q4`, written relative to `/mnt/model-storage`. If G1 chose off, add
`"vram.dropResidentFilePages": false` to the settings object.

`rel4-distill` is a folder of links into `scratch/duo-quant` and `Models/Duo`, all under the models root. If the server refuses
`modelPath` because a link resolves somewhere it does not accept, report the refusal and stop.

```
if $G/gate.sh both | tee -a $G/logs/gate.log | grep -q '^GPU free$'; then \
 cd $WT && ($G/sampler.sh $G/logs/g5-samples.csv "HartsyInference.API.dll" $G/out/g5 $RDI8/realization/merged $Q4 $B/intent & echo $! > $G/logs/sampler.pid); \
 systemd-run --user --scope --unit=duo-g5 -p MemoryMax=52G -p MemorySwapMax=0 /usr/bin/time -v -o $G/logs/g5-time.log timeout 5400 \
   env HOME=$G/home TMPDIR=$G/tmp HartsyInference__Backend=cuda CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 \
   dotnet $API --urls http://127.0.0.1:5056 > $G/logs/g5-server.log 2>&1 & \
 for i in $(seq 1 90); do curl -sf http://127.0.0.1:5056/health > /dev/null && break; sleep 2; done; echo "health after $i tries"; \
 curl -s http://127.0.0.1:5056/settings/engine/paths.allowDownloads | tee $G/logs/g5-settings.log; echo; \
 curl -s http://127.0.0.1:5056/settings/engine/paths.modelsRoot | tee -a $G/logs/g5-settings.log; echo; \
 grep -q '"value":false' $G/logs/g5-settings.log && grep -q '"value":"/mnt/model-storage"' $G/logs/g5-settings.log && echo "settings ok" && \
 timeout 5100 dotnet $LIVE --url ws://127.0.0.1:5056/v1/native/duo/ws --open $G/live/open-int8.json --portrait $G/portrait/standin.png \
   --wav $G/script-g4/user.wav --seconds 60 --gap 6 --turns vad --out $G/out/g5 --max-chunks 12 --idle-seconds 900 --timeout-seconds 5000 \
   > $G/logs/g5-client.log 2>&1; echo "client exit $?" >> $G/logs/g5-client.log; \
 systemctl --user kill --signal=INT duo-g5.scope; sleep 30; systemctl --user stop duo-g5.scope; kill $(cat $G/logs/sampler.pid); \
 tail -30 $G/logs/g5-client.log; grep -E "DuoConversation|DuoLive|Layer split|uploaded per use|advised away|does not fit" $G/logs/g5-server.log | tail -20; \
 grep -E "Maximum resident|Elapsed \(wall" $G/logs/g5-time.log; \
else tail -4 $G/logs/gate.log; echo "GPU busy: not launched"; fi
```

If `settings ok` is missing, report the two `curl` answers and stop. The scope is stopped either way. Then mux:

```
cd $G/out/g5 && timeout 600 ffmpeg -nostdin -y -framerate 24 -start_number 0 -i frames/frame_%06d.png -i audio.wav \
  -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest g5.mp4 > $G/logs/g5-mux.log 2>&1; echo "mux exit $?"; ls -la g5.mp4
```

**Report G5:** L2's report list. That is:

- `summary.txt` whole;
- the realised cadence: chunks per second against the 1.41 that real time needs, the inter-arrival mean, p50 and max against 708 ms, and
  the first-chunk latency;
- the real-time factor and the real-time flag;
- `A/V clock problems`;
- the whole `chunks.tsv`;
- the input caps from `stats.json`;
- the server's peaks and its `[preload]` lines.

Show the user `g5.mp4`. Commit to `box-results/duo-closeout/G5/` (no frames, no mp4) and push.

## G6 The CLI default size, 576x768 (both cards; budget 1 h)

Take G4's final command (after any rerun), with these changes:

- drop `--width 320 --height 384`, so the CLI's defaults (576x768) apply;
- `--max-chunks 6`, `timeout -s INT -k 900 3600`;
- `-o $G/out/g6`, unit `duo-g6`, logs `g6*`.

G0's (or G0b's) fifth option check covered this command line, for the distilled BF16 release. At PIN the history is one block larger
than in J3's figures below.

**A memory-plan refusal at open is the expected result.** At J3, 448x640 was refused, needing 11.99 GB against 10.46 GB available. Report
the refusal's full text: the history, the denoise peak and the available figure. Do not retry with other settings. If it runs, report as for
G4: show the user the clip and the frames at chunks 2 and 5, and the per-stage times.

Commit to `box-results/duo-closeout/G6/` and push.

## Afterwards

Leave `$WT`, `$WT`, `$RW` and `$G` in place. Report one table to the manager, with one row per job and these columns:

- the pin;

- the release, the steps, the size and the window;
- the page-cache setting;
- the exit code and the wall time;
- the mean denoise and decode per chunk;
- the DiT residency at chunk 3;
- the `md0` GB read per chunk;
- the GPU peaks;
- the verdict.

Add the results branch's last commit SHA.

## Filled in by the box, and not verified from source

In G0 (and G0b for the build items), report one line of evidence for each item below: the command output, the log line or the file that
settles it, or "not settled" with what was seen. An item that turns out wrong is a stop-and-report, not a guess.

**Filled in by the box:**

1. `RD`: the distilled release folder of JOB B1b. Settled from `readlink $RDI8/realization/dcp` or `duo-quant/q0-ls.log`, a `dcp` sha256 that
   starts with `27b0188a`, and the presence of the backbone and the tables.
2. `J2OUT`: J2's output folder, from J2's `-o`, holding `frame_0510.png`.
3. `M1` and J6's whole command line: J6's `-m`, Q4_K cache and flags.
4. `RI8`: that it is J6's folder and holds the Q7 repack. Settled from the manifest's `full_precision` and `lora_sha256`, and J6's
   `--model-path`.
5. The pins:
   - G0 and G2: `adfb3a57d`, from `g0-sha.log`;
   - G0b and every later job: `PIN` (`e05092b3b`), from `git rev-parse HEAD` in `$WT` and the `PIN contains adfb3a57d` line.

**Not verified from source, or a choice made in this job:**

6. Whether `fincore --bytes --noheadings --output RES,SIZE` works on the box (`command -v fincore` and one run on `$Q4`). The fallback is
   the `python3 -I` helper.
7. Whether `/sys/block/md0/stat` exists, and whether `md0` is the RAID that holds `/mnt/model-storage` (`lsblk`, `df`).
8. Python 3 is used, standard library only (`make_duo_run.py`, `resid.py`), although some earlier job texts say "No Python".
9. The run-folder sizes are copied from the 12-04 generator: 64 shared and 16 body rows of 5,120, `5 x tokens` video rows of 96, and 58
   audio rows of 32. The G2 dry run settles them; a wrong size is refused with the expected byte count.
10. 340 frames (20 blocks) on the video route: no cap was found, but the longest earlier run was 204 frames.
11. The video route writes its frames, audio and mp4 only when the run ends. That was read from the CLI's batch path (`FrameArtifact`),
    not run.
12. The cancel on SIGINT lands within the current chunk. That was read from `DuoConversationSession.Next`, not run.
13. The Q7 repack's int8 linear count, which is not recorded. Only `0 widened` is required.
14. The live client's frame layout, `frames/frame_%06d.png` from frame 0, is copied from the live job text.
15. Whether the API server accepts `modelPath` `scratch/duo-closeout/rel4-distill`, a folder of links under the models root.
16. The G1 warm-up (a filler read, then the drop) and its start-state check are this job's design, confirmed by the manager.
17. The `36,28` split and `--speech-device 0,cpu` were computed beside the BF16 Realization at window 51 before the eviction fix. At PIN
    the history is one block larger.
18. The G4 projection's per-chunk figure is J2's 215 s, from before the fix and for the causal release, scaled by 5/3 for the distilled
    release.
19. G4's host memory: merge-at-load beside the Intent and the CPU aligner, under `MemoryMax=58G`. J2's host peak is not recorded.
