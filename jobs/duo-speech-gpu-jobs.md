# Duo spoken turns through `hartsy duo`: GPU-box jobs (RTX 4090 + RTX 3060), written 2026-12-04

Nothing here has run. These jobs are for the GPU test session only, and the user types any approval in that session's own chat. No pods, no
downloads, no installs, no Python. Everything is written under `/mnt/model-storage/scratch/duo-speech` (`$W`). The only exception is the build:
a worktree inside the box's existing checkout (`$REPO`), as the earlier Duo jobs did. Nothing goes on `/` outside that worktree, and nothing is
deleted.

**Code.** Build PR #1641 (branch `fix/duo-speech-selection`) at head `1f6324d23d0afd67fe5b8e72032fd169cec17ede`, or at a later head only if the manager names one. Record
`git rev-parse HEAD` in every report.

**What it checks.** Job J2 of the conversation jobs failed both ways on 2026-12-04:

- `--speech-model whisper:base` was refused by the CLI ("not a local file or folder");
- the folder `/mnt/model-storage/Models/audio/stt/openai--whisper-base` passed the CLI, and then the engine refused it with "No transcription
  model ... is registered".

The PR resolves the recogniser in one place for the CLI, the engine and the HTTP and live opens:

- `--speech-engine whisper` (the default) takes an id, which is looked up only under the models root, or a Whisper folder. Both open from
  that folder and fetch nothing.
- `--speech-engine qwen3-asr` takes the release's `speech/` folder, which holds `recognizer/` and `forced-aligner/`.

S1 runs J2's 3-turn script with whisper-base, and S2 runs it with Qwen3-ASR.

**This is not parity.** The Intent sees a grey still, the Intent is Q4_K, and the blocks use 2 steps. Report every number as a measurement of this
setup only.

**Memory in S2 (computed, not measured).** The recogniser's weights are placed on the engine's device (`cuda:0`) right after it opens, before
the Intent loads, and the memory plan counts them:

- Qwen3-ASR is about 6.8 GB (F32 towers 2.5 GB, BF16 decoders 3.4 + 0.9 GB, JOB A1);
- whisper-base is about 0.3 GB.

The log prints `[DuoConversation] Recogniser (...) placed: N GB on the Realization's device.`, and the plan line carries `recogniser N GB`. If
Qwen3-ASR does not fit beside the Realization and the Intent's 40 layers, the run ends at open with a memory-plan refusal. The refusal reads
`The Duo ... does not fit ...` and names `the speech recogniser holding N GB`. That is a result: report the line and the sampler's per-card
figures, and do not retry with other settings. An out-of-memory error at the first spoken turn would be a defect: report it as one.

## Rules (every job)

- **One job at a time.** Each launch command starts with the gate and runs nothing unless the gate prints `GPU free`. The gate needs both
  cards under 1,500 MiB used. A compute process is allowed only if it is the live Swarm (up to 1,500 MiB) or rustdesk (up to 1,024 MiB); any
  other compute process blocks the launch. The gate prints `df -h /` in the same command as the launch. Everything after the gate is
  inside an `if ... fi`, so a busy GPU launches nothing and kills nothing.
- **Hard `timeout` per job.** Stop a run that passes it, and report how far its log got.
- **Measure and cap every run:**
  - wrap the command in `/usr/bin/time -v`;
  - run the memory sampler beside it;
  - cap host memory with `systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0`.
- **No downloads.** Every CLI run gets `--set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true`.
  A missing file then fails instead of being fetched. No installs.
- **Devices.** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0`, the J2 layout:
  - the engine's device (`-b cuda`, which is `cuda:0` here) runs the Realization and the Intent's first 40 layers;
  - `--intent-devices cuda:1` takes the other 24 layers (`--intent-split 40,24`).

  The gate prints `nvidia-smi -L`, and the CLI log names the cards. Report which physical card each ordinal was.

Set these once per shell. `REL` is the release folder (it must hold `realization/`, `codec/`, `intent/` and `intent_adapter/`). If J2's own
command line names another release folder, use that one and say so. `Q4` is the Q4_K Intent cache the box confirmed. Do not build or
convert either one. If S0's checks show either missing, stop and report it.

```
export W=/mnt/model-storage/scratch/duo-speech WT=$REPO/.claude/worktrees/duo-speech CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 \
  REL=/mnt/model-storage/scratch/duo-b1/rel-1.2-causal Q4=/mnt/model-storage/scratch/quant-io/cache/intent-q4_k.gguf \
  STT=/mnt/model-storage/Models/audio/stt/openai--whisper-base SPEECH=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base/speech
mkdir -p $W/logs $W/out $W/script
```

Write the gate, which prints `GPU free` or the reason it is busy, and the memory sampler once (S0). The sampler samples every 5 s the newest
`HartsyInference.Cli` process and both cards until it is killed:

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
  P=$(pgrep -n -f HartsyInference.Cli.dll)
  if [ -n "$P" ] && [ -r /proc/$P/status ]; then
    echo "$(date +%T) pid=$P $(grep -E '^(VmRSS|VmHWM|RssAnon|RssFile)' /proc/$P/status | tr -s ' \t' ' ' | tr '\n' ' ') gpu: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
  fi
  sleep 5
done >> "$1"
EOF
chmod +x $W/gate.sh $W/sampler.sh
```

Use the gate as `if $W/gate.sh | tee -a $W/logs/gate.log | grep -q '^GPU free$'; then ...; else tail -3 $W/logs/gate.log; echo "GPU busy: not launched"; fi`.

## S0 Build, preflight and the script (no GPU; budget 40 min)

```
cd $REPO && git fetch origin fix/duo-speech-selection && git worktree add $WT 1f6324d23d0afd67fe5b8e72032fd169cec17ede && cd $WT && git rev-parse HEAD | tee $W/logs/s0-sha.log
timeout 1500 dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -c Release -f net10.0 > $W/logs/s0-build.log 2>&1; echo "cli exit $?" >> $W/logs/s0-build.log; tail -4 $W/logs/s0-build.log
ls -la $STT $SPEECH $SPEECH/recognizer $SPEECH/forced-aligner $REL $Q4 > $W/logs/s0-ls.log 2>&1; cat $W/logs/s0-ls.log
for t in "-f $STT/model.safetensors" "-f $STT/vocab.json" "-f $STT/merges.txt" "-f $STT/config.json" "-f $SPEECH/recognizer/config.json" \
  "-f $SPEECH/forced-aligner/config.json" "-d $REL/intent" "-d $REL/intent_adapter" "-d $REL/realization" "-d $REL/codec" "-f $Q4"; do
  test $t && echo "ok $t" || echo "MISSING $t"; done
which ffmpeg && ffmpeg -version | head -1
cp $WT/tests/HartsyInference.Engine.Tests/Fixtures/Duo/user_speech_16k.wav $W/script/user.wav \
 && cp $WT/tests/HartsyInference.Diffusion.Tests/Fixtures/Duo/duo_l3_portrait_tall.png $W/script/portrait.png
cat > $W/script/script.json <<'EOF'
{ "description": "You are a friendly assistant in a live video call. Listen to the user and answer briefly when they ask you something.",
  "portrait": "portrait.png",
  "turns": [ { "at": 0.0, "wav": "user.wav" },
             { "at": 9.0, "text": "Thanks. Can you tell me one more thing about it?" },
             { "at": 15.0, "text": "Sorry, stop there, that is enough." } ] }
EOF
```

Stop and report if any line says `MISSING`, or if `which ffmpeg` prints nothing. Download and install nothing.

**Selection check (no GPU, nothing loads).** The CLI checks the recogniser before it builds an engine, and the ffmpeg check comes last. With
`--ffmpeg no-such-ffmpeg`, every run therefore stops before anything loads: a good selection stops at the ffmpeg refusal, and a bad one stops
at its own refusal. These runs need no gate. Each must exit 1 and print the message shown:

```
D="dotnet $WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll duo $W/script -m duo-v1-2-causal --model-path $REL --ffmpeg no-such-ffmpeg --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models"
for args in "--speech-model whisper:base" "--speech-model $STT" "--speech-engine qwen3-asr --speech-model $SPEECH" \
  "--speech-model whisper:tiny" "--speech-model whispr:base" "--speech-engine qwen3-asr --speech-model whisper:base" \
  "--speech-engine qwen3-asr --speech-model $STT" "--speech-model $SPEECH" "" "--speech-model whisper:junk" \
  "--speech-engine qwen3-asr --speech-model $SPEECH/recognizer"; do
  echo "== $args"; timeout 120 $D $args -o $W/out/selection-check 2>&1 | tail -3; echo "exit ${PIPESTATUS[0]}"; done > $W/logs/s0-selection.log 2>&1
cat $W/logs/s0-selection.log
```

Expected, in order:

1. to 3. `whisper:base`, the Whisper folder, and qwen3-asr with the speech folder: `ffmpeg ('no-such-ffmpeg') does not run ...`. This
   means the selection resolved. If any of the three prints something else, stop and report it; do not run S1 or S2.
4. `whisper:tiny`: `Whisper model 'whisper:tiny' is not on disk: ... expected in audio/stt/openai--whisper-tiny under the models root.`, or
   the ffmpeg line if whisper-tiny is on the box. Either is fine; say which.
5. `whispr:base`: `Speech model 'whispr:base' is neither a Whisper id ...`.
6. qwen3-asr with an id: `The qwen3-asr speech model must be an existing folder ...`.
7. qwen3-asr with the Whisper folder: `The speech folder has no recognizer/config.json, recognizer/tokenizer_config.json, ...`.
8. whisper with the speech folder: `The folder holds Qwen3-ASR, not Whisper: it holds recognizer/. ... set the speech engine to qwen3-asr.`
9. No speech model: `The script has spoken turns; name a recogniser with --speech-model ...`.
10. `whisper:junk`: `Speech model 'whisper:junk' names no whisper size; use one of tiny, ...`.
11. qwen3-asr with `recognizer/` itself: `The folder is the release's recognizer/ itself; give its parent, the speech folder ...`.

Cases 1 to 3 check every file the loaders read (shards and tokenizer included) and each config's `model_type`. If case 3 is refused for a file,
the speech folder is incomplete: report the message, and do not run S2.

Report the whole log.

## S1 J2 with whisper-base by id (320x384; budget 2 h 15 min)

```
if $W/gate.sh | tee -a $W/logs/gate.log | grep -q '^GPU free$'; then \
 df -h / && ($W/sampler.sh $W/logs/s1-mem.log & echo $! > $W/logs/sampler.pid) && \
 systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0 /usr/bin/time -v timeout 8100 \
  dotnet $WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll duo $W/script -m duo-v1-2-causal --model-path $REL -b cuda \
   --width 320 --height 384 --steps 2 --window-frames 51 --seed 1 --intent-quant q4_k --intent-quant-cache $Q4 \
   --intent-devices cuda:1 --intent-split 40,24 --max-intent-tokens 4096 --max-chunks 30 --speech-model whisper:base -o $W/out/s1-whisper \
   --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true \
  > $W/logs/s1.log 2>&1; echo "exit $?" >> $W/logs/s1.log; kill $(cat $W/logs/sampler.pid); \
 tail -8 $W/logs/s1.log; cat $W/out/s1-whisper/chunks.tsv; \
else tail -3 $W/logs/gate.log; echo "GPU busy: not launched"; fi
```

If J2 ran with other `--window-frames`, `--max-intent-tokens` or `--intent-split` values than these, use J2's values and say so.

**Pass:**

- exit 0, `video.mp4` written, and no `No transcription model` line;
- a `[DuoConversation] Heard N words over M chunks: "..."` line in the log with N > 0, whose words include "lights" and "kitchen" (the saved
  clip's words are in `user_speech_16k.words.txt`);
- a non-zero recognition time in `chunks.tsv` for chunks 0 to 6.

A memory-plan refusal (`The Duo conversation does not fit ...`) is a result: report it with the plan line, and do not retry.

## S2 J2 with Qwen3-ASR (320x384; budget 2 h 30 min)

Run the S1 command with these changes:

- `--speech-engine qwen3-asr --speech-model $SPEECH` in place of `--speech-model whisper:base`;
- `-o $W/out/s2-qwen3asr`, logs named `s2*`, and `timeout 9000`.

**Pass:** the same as S1, with these differences:

- the log has the `Recogniser (qwen3-asr) placed` line and the plan line's `recogniser` figure;
- the `Heard` line's words come from Qwen3-ASR, and the log has no `whisper` load line;
- the run exits without hanging. When it ends, the conversation releases the recogniser inside its device slots, so a stall after the summary line
  means a deadlock: report how long it hung and the last log lines.

A memory-plan refusal at open that names the recogniser is a result, as described at the top. An out-of-memory error during the run is a defect.

## Report (S1 and S2)

- **Run:** the head SHA, the exact command line, the exit code, and the wall time and max RSS from `time -v`.
- **Opening and placement:**
  - the CLI's `open N s; ...` line, which gives the open time and the memory plan, with its `recogniser` figure;
  - the `Recogniser (...) placed` line;
  - the `[Qwen3-VL] Layer split` line and any `uploaded per use` line;
  - which physical card `cuda:0` and `cuda:1` were.
- **Recognition:**
  - the `Heard` line;
  - the recognition times of chunks 0 to 6 from `chunks.tsv`, their mean and max;
  - S1's beside S2's.
- **Per chunk:** the whole `chunks.tsv`. From it:
  - mean and max `end_to_end_ms`;
  - mean `intent_ms`, `denoise_ms` and `decode_ms`;
  - mean and worst `real_time_factor`.
- **Behaviour:** which chunks spoke, and whether `Interrupted=True` appears at chunk 21.
- **Peaks:** host `RssAnon` and `RssFile` and both cards in the sampler log, especially around chunk 0 in S2, and any `OOM`, `OutOfVram` or
  `out of memory` line.
- **Output:** `video.mp4`, with its size and duration (from `ffprobe` if present, else the frame count over 24).

None of this is parity. The blocks use 2 steps, not the release's 50.
