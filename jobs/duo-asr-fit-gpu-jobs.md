# Duo with Qwen3-ASR on the 4090 + 3060: GPU-box jobs, written 2026-12-05

Nothing here has run. These jobs are for the GPU test session only, and the user types any approval in that session's own chat.

- No pods, downloads, installs or Python.
- Everything is written under `/mnt/model-storage/scratch/duo-asr-fit` (`$W`).
- The only exception is the build: a worktree inside the box's existing checkout (`$REPO`), as the earlier Duo jobs did.
- Nothing goes on `/` outside that worktree, and nothing is deleted.

**Code.** Build PR #1645 (branch `feat/duo-asr-fit`) at head `3e0e356b592f4332a7504486af7ac9d419f8d166`, or at a later head only if the manager names one. Record
`git rev-parse HEAD` in every report.

**What changed since the 2026-12-05 refusal.**
- The 2026-12-05 run placed 9.33 GB of Qwen3-ASR on the 4090. The plan then refused at open, with 1.79 GB available against the history's
  4.21 GB plus the forward's 1.07 GB.
- The PR removes two costs:
  - the decoders' split q/k/v and gate/up originals, which were placed beside their fused copies (2.47 GB);
  - the F32 widening of the audio towers' matrices, which now stay BF16 as stored (1.27 GB saved).
- Computed from the configs, not yet measured:
  - recogniser 4.09 GB;
  - forced aligner 1.53 GB;
  - 5.62 GB together.
- `--speech-device` places the recogniser and the aligner on chosen devices. `0,cpu` keeps the recogniser on the engine's device and
  runs the aligner on the CPU.

**Why this split (computed, not measured; 1 GB = 10⁹ B, 1 MiB = 2²⁰ B).**

The 4090, from the 2026-12-05 refusal:
- With the Intent's 40 Q4_K layers loaded, and before their KV, 1.79 GB was available beside 9.33 GB of recogniser.
- A Q4_K layer is about 0.279 GB, and its F32 KV at 4,096 tokens is 0.034 GB.
- With n0 layers and R0 GB of recogniser on the card, what is left once the KV is placed is about 22.28 − R0 − 0.3126·n0 GB.
- The Realization needs 6.47 GB of that, so 0.3126·n0 + R0 ≤ 15.81.

The 3060, from JOB I1:
- At Q6_K 45 + 19 the card used 646 MiB beyond the Intent's weights.
- Assume about 12,042 MiB usable, 266 MiB per Q4_K layer, 32 MiB of KV per layer, and the BF16 head (1,485 MiB) on this last stage.
- The plan keeps 1 GiB free for a forward: 298·n1 + R1 ≤ 8,863 MiB.
- The Intent's stage preload keeps 2 GiB free, or a layer is uploaded per use: 266·n1 + R1 ≤ 7,863 MiB.

Placements, with the recogniser R = 4.09 GB (3,896 MiB) and the aligner A = 1.53 GB (1,462 MiB):

| Placement | Split | 4090 left after its need | 3060 left (plan / preload) | Verdict |
|---|---|---|---|---|
| both on the 4090 | 32,32 needed | 0.19 GB | over by 679 MiB | does not fit |
| recogniser 4090, aligner 3060 | 37,27 | 0.16 GB | over by 650 MiB | does not fit |
| recogniser 4090, aligner CPU | **36,28** | 0.47 GB | 513 / 409 MiB | fits; chosen, with the largest smallest margin |
| recogniser 3060, aligner CPU | 50,14 | 0.18 GB | 792 / 240 MiB | fits, with smaller margins |

S2 therefore runs `--speech-device 0,cpu --intent-split 36,28`. The margins are under half a GB on each card, and the 3060 figures are
estimates, so a refusal at open is possible. That is a result: the plan line gives the real figures. S2 allows one retry, described there.
The CPU aligner's speed has not been measured anywhere. A model placed on the CPU is now held in F32 (about 5 GB of host memory for the
aligner), so its Linears no longer widen BF16 weights at every call. The arithmetic still runs on the CPU, though, so it is not expected to
keep the 0.708 s clock; this setup suits a scripted run. S1b's third run times it first, and S2's recognition times come from `chunks.tsv`.
While the aligner runs, the 4090's slot is released.

**Working memory is not in the plan's margin.** The 0.47 GB left on the 4090 does not include what the recogniser needs while it decodes:
activations, the BF16 input casts, and a cuBLAS workspace the pool keeps. S2 therefore samples both cards every 2 s and records the 4090's
use after the first spoken turn.

## Rules (every job)

- **One job at a time.** Each launch command starts with the gate and runs nothing unless the gate prints `GPU free`.
  - The gate needs both cards under 1,500 MiB used.
  - A compute process is allowed only if it is the live Swarm (up to 1,500 MiB) or rustdesk (up to 1,024 MiB). Any other compute process
    blocks the launch.
  - The gate prints `df -h /` in the same command as the launch.
  - Everything after the gate is inside an `if ... fi`, so a busy GPU launches nothing and kills nothing.
- **Hard `timeout` per job.** Stop a run that passes it, and report how far its log got.
- **Measure and cap every run:**
  - wrap the command in `/usr/bin/time -v`;
  - run the memory sampler beside it;
  - cap host memory with `systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0`.
- **No downloads.** Every CLI run gets
  `--set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true`, so a missing file
  fails instead of being fetched. No installs.
- **Devices.** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0`:
  - the engine's device (`-b cuda`, which is `cuda:0` here, the 4090) runs the Realization, the Intent's first 36 layers and the recogniser;
  - `--intent-devices cuda:1` (the 3060) takes the other 28;
  - the forced aligner runs on the CPU.

  The gate prints `nvidia-smi -L`, and the CLI log names the cards. Report which physical card each ordinal was.

Set these once per shell. Do not build or convert `REL` or `Q4`. If S0's checks show either missing, stop and report it.

```
export W=/mnt/model-storage/scratch/duo-asr-fit WT=$REPO/.claude/worktrees/duo-asr-fit CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 \
  REL=/mnt/model-storage/scratch/duo-live/rel Q4=/mnt/model-storage/scratch/quant-io/cache/intent-q4_k.gguf \
  SPEECH=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base/speech STT=/mnt/model-storage/Models/audio/stt/openai--whisper-base
mkdir -p $W/logs $W/out $W/script
```

Write the gate and the memory sampler once, in S0; they are the S1 job's (`jobs/duo-speech-gpu-jobs.md` on `origin/manager/gpu-box-jobs`).
The gate prints `GPU free` or the reason it is busy. The sampler samples the newest `HartsyInference.Cli` or `testhost` process and both
cards every 5 s until it is killed.

```
cat > $W/gate.sh <<'EOF'
#!/bin/bash
df -h / /mnt/model-storage && free -g && nvidia-smi -L && nvidia-smi --query-gpu=index,name,memory.used --format=csv || exit 1
busy=0
while IFS=', ' read -r pid mem; do
  [ -z "$pid" ] && continue
  args=$(ps -o args= -p "$pid" 2>/dev/null)
  if echo "$args" | grep -qi rustdesk && [ "$mem" -le 1024 ]; then continue; fi
  if echo "$args" | grep -qiE 'swarm|comfy' && [ "$mem" -le 1500 ]; then continue; fi
  echo "busy: pid $pid ${mem} MiB: $args"; busy=1
done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
over=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=1500{b=1} END{print b+0}')
[ "$over" = 0 ] || { echo "busy: a card is at or over 1,500 MiB"; busy=1; }
[ "$busy" = 0 ] && echo "GPU free"
EOF
cat > $W/sampler.sh <<'EOF'
#!/bin/bash
while true; do
  P=$(pgrep -n -f 'HartsyInference.Cli.dll|testhost')
  if [ -n "$P" ] && [ -r /proc/$P/status ]; then
    echo "$(date +%T) pid=$P $(grep -E '^(VmRSS|VmHWM|RssAnon|RssFile)' /proc/$P/status | tr -s ' \t' ' ' | tr '\n' ' ') gpu: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
  fi
  sleep 5
done >> "$1"
EOF
chmod +x $W/gate.sh $W/sampler.sh
```

Use the gate as `if $W/gate.sh | tee -a $W/logs/gate.log | grep -q '^GPU free$'; then ...; else tail -3 $W/logs/gate.log; echo "GPU busy: not launched"; fi`.

## S0 Build, preflight, script and option checks (no GPU; budget 45 min)

```
cd $REPO && git fetch origin feat/duo-asr-fit && git worktree add $WT 3e0e356b592f4332a7504486af7ac9d419f8d166 && cd $WT && git rev-parse HEAD | tee $W/logs/s0-sha.log
timeout 1500 dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -c Release -f net10.0 > $W/logs/s0-build-cli.log 2>&1; echo "cli exit $?" >> $W/logs/s0-build-cli.log; tail -4 $W/logs/s0-build-cli.log
timeout 1500 dotnet build tests/HartsyInference.Engine.Tests/HartsyInference.Engine.Tests.csproj -c Release > $W/logs/s0-build-tests.log 2>&1; echo "tests exit $?" >> $W/logs/s0-build-tests.log; tail -4 $W/logs/s0-build-tests.log
ls -la $SPEECH $SPEECH/recognizer $SPEECH/forced-aligner $REL $Q4 > $W/logs/s0-ls.log 2>&1; cat $W/logs/s0-ls.log
for t in "-f $SPEECH/recognizer/config.json" "-f $SPEECH/forced-aligner/config.json" "-d $REL/intent" "-d $REL/intent_adapter" \
  "-d $REL/realization" "-d $REL/codec" "-f $Q4" "-f $STT/config.json"; do test $t && echo "ok $t" || echo "MISSING $t"; done
which ffmpeg && ffmpeg -version | head -1
cp $WT/tests/HartsyInference.Engine.Tests/Fixtures/Duo/user_speech_16k.wav $W/script/user.wav \
 && cp $WT/tests/HartsyInference.Diffusion.Tests/Fixtures/Duo/duo_l3_portrait_tall.png $W/script/portrait.png
cat > $W/script/script.json <<'EOF'
{ "description": "You are a friendly assistant in a live video call. Listen to the user and answer briefly when they ask you something.",
  "portrait": "portrait.png",
  "turns": [ { "at": 0.0, "wav": "user.wav" } ] }
EOF
```

The script is S1's first turn only. `--max-chunks 12` ends the run at about 8.5 s, so S1's typed turns at 9 s and 15 s would never fire.

Stop and report if any line says `MISSING`, if either build fails, or if `which ffmpeg` prints nothing. Download and install nothing.

**Option check (no GPU, nothing loads).** With `--ffmpeg no-such-ffmpeg`, a good option stops at the ffmpeg refusal and a bad one at its
own. Each must exit 1 and print the message shown:

```
D="dotnet $WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll duo $W/script -m duo-v1-2-causal --model-path $REL --ffmpeg no-such-ffmpeg --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models"
for args in "--speech-engine qwen3-asr --speech-model $SPEECH --speech-device 0,cpu" "--speech-engine qwen3-asr --speech-model $SPEECH --speech-device gpu1" \
  "--speech-model $STT --speech-device 1" "--speech-engine qwen3-asr --speech-model $SPEECH --speech-device 0,1,cpu"; do
  echo "== $args"; timeout 120 $D $args -o $W/out/option-check 2>&1 | tail -3; echo "exit ${PIPESTATUS[0]}"; done > $W/logs/s0-options.log 2>&1
cat $W/logs/s0-options.log
```

Expected, in order:

1. `ffmpeg ('no-such-ffmpeg') does not run ...`: the option resolved.
2. `Speech device 'gpu1' is not a device: give an ordinal of the engine's GPU kind (1), cuda:N, vulkan:N or cpu, ...`.
3. `A speech device places qwen3-asr only; whisper runs on the engine's device. Leave the speech device out.`
4. The case-2 message for `0,1,cpu`.

If case 1 prints anything else, stop and report it. Report the whole log.

If the 2026-12-05 run on `$REL` used another `-m` than `duo-v1-2-causal`, use that `-m` here and in S2, and say so. A wrong `-m` is refused
before the Intent loads.

## S1b The BF16 towers against F32 on the released weights (the 3060 alone; budget 20 min)

This is the real-weight check of the tower precision.

**Bounds (set before the run):**
- the text and the words of the BF16-tower run equal those of the F32-tower run;
- every word's start and end lies within one timestamp class (80 ms, compared in whole milliseconds) of the F32 run's;
- the same holds with the aligner on the CPU.

The test prints what each placement put on the device, and the decode times.

```
if $W/gate.sh | tee -a $W/logs/gate.log | grep -q '^GPU free$'; then \
 df -h / && ($W/sampler.sh $W/logs/s1b-mem.log & echo $! > $W/logs/sampler.pid) && \
 CUDA_VISIBLE_DEVICES=0 HARTSY_DUO_SPEECH_ROOT=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base \
 systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0 /usr/bin/time -v timeout 1200 \
  dotnet test $WT/tests/HartsyInference.Engine.Tests/HartsyInference.Engine.Tests.csproj -c Release --no-build \
   --filter "FullyQualifiedName~Qwen3AsrDuoUserSpeechRealWeightsTests.Cuda_Bf16Towers_KeepTheF32WordsWithinOneClass" \
   --logger "console;verbosity=detailed" > $W/logs/s1b.log 2>&1; echo "exit $?" >> $W/logs/s1b.log; kill $(cat $W/logs/sampler.pid); \
 grep -E "towers|placed|Passed|Failed|SKIPPED|Total" $W/logs/s1b.log; \
else tail -3 $W/logs/gate.log; echo "GPU busy: not launched"; fi
```

Under `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=0` is the 3060 (index 1 is the 4090, as in the S2 layout). Confirm it from the
gate's `nvidia-smi -L` and the test's `placed ... on cuda:0` line.

**Pass:** `Passed: 1`.

A `SKIPPED` line means nothing ran: report it as not run.

**Report:**
- the three runs' `placed` figures: F32 towers is expected near 6.87 GB, BF16 near 5.62 GB, and BF16 with the aligner on the CPU near 4.09 GB;
- their run times, cold and warm;
- each run's word list with times;
- the largest time difference against F32;
- the device peak from the sampler.

If the bound fails, report it and do not run S2 with BF16 towers; the manager decides.

## S2 Duo with Qwen3-ASR (320x384, window 51; budget 1 h)

**Preflight under the gate (a minute).** A device the machine lacks is refused at open, before anything loads. This needs real ffmpeg
and the engine:

```
if $W/gate.sh | tee -a $W/logs/gate.log | grep -q '^GPU free$'; then \
 df -h / && timeout 300 dotnet $WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll duo $W/script -m duo-v1-2-causal --model-path $REL -b cuda \
   --width 320 --height 384 --steps 2 --window-frames 51 --intent-quant q4_k --intent-quant-cache $Q4 --intent-devices cuda:1 --intent-split 36,28 \
   --speech-engine qwen3-asr --speech-model $SPEECH --speech-device cuda:7 --max-chunks 1 -o $W/out/s2-cuda7 \
   --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true > $W/logs/s2-cuda7.log 2>&1; \
 echo "exit $?" >> $W/logs/s2-cuda7.log; tail -4 $W/logs/s2-cuda7.log; \
else tail -3 $W/logs/gate.log; echo "GPU busy: not launched"; fi
```

Expected: exit 1, with
`Speech device 'cuda:7': Backend selector 'cuda:7' requests CUDA device 7, but this machine has 2 CUDA device(s) ...`, and no Intent or
Realization load lines.

**The run:**

```
if $W/gate.sh | tee -a $W/logs/gate.log | grep -q '^GPU free$'; then \
 df -h / && ($W/sampler.sh $W/logs/s2-mem.log & echo $! > $W/logs/sampler.pid) && \
 (nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -lms 2000 > $W/logs/s2-gpu2s.log & echo $! > $W/logs/smi.pid) && \
 systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0 /usr/bin/time -v timeout 3300 \
  dotnet $WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll duo $W/script -m duo-v1-2-causal --model-path $REL -b cuda \
   --width 320 --height 384 --steps 2 --window-frames 51 --seed 1 --intent-quant q4_k --intent-quant-cache $Q4 \
   --intent-devices cuda:1 --intent-split 36,28 --max-intent-tokens 4096 --max-chunks 12 \
   --speech-engine qwen3-asr --speech-model $SPEECH --speech-device 0,cpu -o $W/out/s2-qwen3asr \
   --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true \
  > $W/logs/s2.log 2>&1; echo "exit $?" >> $W/logs/s2.log; kill $(cat $W/logs/sampler.pid) $(cat $W/logs/smi.pid); \
 grep -E "Recogniser|Memory plan|Layer split|uploaded per use|Heard|does not fit|open |[Mm]emory|VRAM|OutOfVram|out of memory" $W/logs/s2.log | head -60; \
 tail -6 $W/logs/s2.log; cat $W/out/s2-qwen3asr/chunks.tsv; \
else tail -3 $W/logs/gate.log; echo "GPU busy: not launched"; fi
```

**One retry, only after a memory-plan refusal at open.** The refusal names a card:
- If it names the 4090 (`... does not fit ... RTX 4090`), rerun once with `--intent-split 35,29`.
- If it names the 3060 (`The Duo Intent does not fit ... RTX 3060`), rerun once with `--intent-split 37,27`.

Use `-o $W/out/s2b-qwen3asr` and logs named `s2b*`. Report both refusals' full text. A second refusal is the result; do not try further
splits.

**Pass:**
- exit 0, with `video.mp4` written;
- the log has the lines:
  - `[DuoConversation] Recogniser (qwen3-asr) placed: N GB on <4090 name> (cuda:0, the Realization's device).` with N near 4.09;
  - `... placed: 0.00 GB on <the CPU backend's name> (cpu).` (the CPU reports no device memory, so its share reads 0);
  - the plan line with `recogniser N GB`;
- a `[DuoConversation] Heard N words over M chunks: "..."` line with N > 0, whose words include "lights" and "kitchen";
- a non-zero recognition time in `chunks.tsv` for chunks 0 to 6;
- the run ends without hanging. The conversation releases the recogniser inside its device slots; a stall after the summary line is a
  deadlock, so report how long it hung and the last log lines.

A memory-plan refusal at open is a result, handled as above. A line saying a layer is `uploaded per use` means the split did not fit the
3060's preload: report it, together with the decode times.

**The 4090 after the first spoken turn.** From `s2-gpu2s.log`, report the 4090's `memory.used`:
- at open, the last sample before chunk 0;
- the peak while chunks 0 to 6 are heard;
- the peak over the whole run.

Report them beside the plan line's available figure and the log's device-memory lines. The difference is the recogniser's working memory,
which the plan does not count.

**An out-of-memory error mid-run** (`OutOfVram`, `out of memory`, `CUDA_ERROR_OUT_OF_MEMORY`) is a defect of this plan: the margin did not
cover the recogniser's working memory. Report all of these, and do not retry with another split; the manager decides:
- the chunk it happened in, from the last `chunk N` line;
- the stage it happened in (recognition, Intent, denoise or decode, from the stack trace);
- the last 40 log lines;
- the 4090's samples from `s2-gpu2s.log` for the 30 s before it;
- whether the process exited or hung.

## Report (S1b and S2)

- **Run:**
  - the head SHA;
  - the exact command lines;
  - the exit codes;
  - the wall time and max RSS from `time -v`.
- **Opening and placement:**
  - the CLI's `open N s; ...` line;
  - both `Recogniser (...) placed` lines;
  - both memory-plan lines;
  - the `[Qwen3-VL] Layer split` line and any `uploaded per use` line;
  - which physical card `cuda:0` and `cuda:1` were.
- **Recognition:**
  - the `Heard` line;
  - the recognition times of chunks 0 to 6 from `chunks.tsv`, with their mean and max, against the 708 ms clock (the aligner runs on the
    CPU);
  - S1b's word times.
- **Per chunk:**
  - the whole `chunks.tsv`;
  - the mean and max `end_to_end_ms`;
  - the mean `intent_ms`, `denoise_ms` and `decode_ms`;
  - the mean and worst `real_time_factor`.
- **Peaks:**
  - host `RssAnon` and `RssFile`;
  - both cards in the sampler log, especially around open and chunk 0;
  - any `OOM`, `OutOfVram` or `out of memory` line.
- **Output:** `video.mp4`, with its size and duration (from `ffprobe` if present, else the frame count over 24).

None of this is parity. The blocks use 2 steps, not the release's 50, and the Intent is Q4_K.
