# Duo v1 B7 conversation: GPU-box jobs (RTX 4090 + RTX 3060), written 2026-12-04

Nothing here has run. These jobs are for the GPU test session only, and the user types any approval in that session's own chat. No pods, no
downloads, no installs, no Python. Everything is written under `/mnt/model-storage/scratch/duo-live` (`$W`). The only exception is the build:
a worktree inside the box's existing checkout (`$REPO`), as the earlier Duo jobs did. Nothing goes on `/` outside that worktree, and nothing is
deleted.

**Code.** Build the API PR (branch `feat/duo-conversation-api`, stacked on #1628 and #1625, so it holds the CLI too) at head
`27f0cb0e8c2d129ac2d438eeae346addb21aa6c0`, or at a later head only if the manager names one. Record `git rev-parse HEAD` in every report.

**What it measures.** The jobs run a scripted conversation through `hartsy duo`:

- **Intent:** Qwen3-VL-32B with the Duo adapter. The decoder projections are at Q6_K, split over the 4090 and the 3060.
- **Realization:** the 1.2 causal release. The DiT streams from the merged repack on the 4090.
- **User speech:** the Whisper stand-in.

The CLI writes `chunks.tsv` with one line per 0.708 s chunk. Each line holds the decision, the user and assistant text, and these times:
recognition, Intent, denoise, decode, wall, end-to-end. The last column is the real-time factor, the end-to-end time over 708 ms; 1.0 is live.
These are the numbers that answer "how far from real time".

**This is not parity.** Upstream's Intent sees the user's camera; here it sees a grey still. The recognizer is Whisper, not Qwen3-ASR. The Intent
is Q6_K. Report every number as a measurement of this setup only.

**Variants.** J1 to J3 are the causal 1.2 release with the Intent at Q6_K. J4 is the distilled release (`duo-v1-distill`, its own 4 steps at
shift 5). J5 is the causal release with the Intent at Q4_K, which leaves the 4090 more room. Both variants run the J2 script at 320x384.

**Steps.** The causal jobs run **2 steps** per block; the release default is 50. The causal grid at shift 1 takes 1, 2, 5, 25 or 50. Two steps keeps the
time bounded on a host that cannot keep the merged DiT in its page cache (next paragraph). Say "2-step output" in the report.

**Host memory is the bottleneck on this box (computed, not measured).** The Intent at Q6_K holds about 20 GiB of host anonymous memory
(`DUO_V1_WEIGHTS.md`, Intent fit). The merged 1.2 DiT is 38 GB of file-backed shards. JOB B1c measured each denoise step at 11 to 15 s when
those shards are resident in the host page cache, and about 140 s cold. With the Intent loaded, the 62 GiB host has room for only about half the
shards, so expect cold or partly cold steps: a chunk of 3 forwards (2 denoise steps and the commit) could take minutes.

## Rules (every job)

- **One job at a time.** Each launch command starts with the GPU gate and runs nothing unless it prints `GPU free`. The gate needs both cards
  under 1,500 MiB used and no compute process, and it prints `df -h / /mnt/model-storage` first. Everything after the gate is inside an
  `if ... fi`, so a busy GPU launches nothing and kills nothing.
- **Hard `timeout` per job.** Stop a run that passes it and report how far its log got.
- **Measure and cap every run:**
  - wrap the command in `/usr/bin/time -v`;
  - run the memory sampler beside it;
  - cap host memory with `systemd-run --user --scope -p MemoryMax=56G -p MemorySwapMax=0`.
- **No downloads.** Every CLI run gets `--set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true`,
  so a missing file fails instead of being fetched.
- **Device order.** Under `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `cuda:0` must be the 4090 and `cuda:1` the 3060. The gate prints `nvidia-smi -L`. If
  the order is the other way round, stop and report.

Set these once per shell:

```
export W=/mnt/model-storage/scratch/duo-live B=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base \
  R12=/mnt/model-storage/scratch/duo-b1/rel-1.2-causal WT=$REPO/.claude/worktrees/duo-live CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p $W/logs $W/out $W/cache
```

The gate. Use it as `if <gate>; then ...; else echo "GPU busy: not launched"; fi`:

```
df -h / /mnt/model-storage && free -g && nvidia-smi -L && nvidia-smi --query-gpu=index,name,memory.used --format=csv \
 && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] \
 && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=1500{b=1} END{print b+0}')" = 0 ] && echo "GPU free"
```

The memory sampler is written once, in J0. Until it is killed, it samples every 5 s the newest `HartsyInference.Cli` process and both cards:

```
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
chmod +x $W/sampler.sh
```

## J0 Build, preflight, release folder and scripts (no GPU; budget 40 min)

The conversation reads one folder that holds `realization/`, `codec/`, `intent/` and `intent_adapter/`. Here that folder combines:

- the 1.2 release's realization (its LoRA);
- the 1.0 base's Intent, adapter and codecs. These are identical between 1.0 and 1.2 by sha256 (plan §2.2).

`realization/` is a real directory whose entries link to the 1.2 folder. That way the merged repack and the AdaLN tables can sit in it.

```
cd $REPO && git fetch origin feat/duo-conversation-api && git worktree add $WT 27f0cb0e8c2d129ac2d438eeae346addb21aa6c0 && cd $WT && git rev-parse HEAD | tee $W/logs/j0-sha.log
timeout 1500 dotnet build src/HartsyInference.Cli/HartsyInference.Cli.csproj -c Release -f net10.0 > $W/logs/j0-build.log 2>&1; echo "cli exit $?" >> $W/logs/j0-build.log
timeout 600 dotnet build tools/DuoRepack/DuoRepack.csproj -c Release -f net10.0 >> $W/logs/j0-build.log 2>&1; echo "repack exit $?" >> $W/logs/j0-build.log; tail -4 $W/logs/j0-build.log
ls -la $R12 $R12/realization $B/intent $B/intent_adapter $B/codec > $W/logs/j0-ls.log 2>&1; cat $W/logs/j0-ls.log
for t in "-d $R12/realization/backbone" "-d $R12/realization/dcp" "-d $B/codec/video_vae" "-d $B/codec/audio_vae" "-f $B/intent/config.json" \
  "-f $B/intent_adapter/adapter_model.safetensors" "-f $B/intent_adapter/protocol_manifest.json" "-f $B/intent_adapter/tokenizer.json"; do
  test $t && echo "ok $t" || echo "MISSING $t"; done; ls $B/intent/model-000*-of-00014.safetensors | wc -l
which ffmpeg && ffmpeg -version | head -1
find /mnt/model-storage/scratch -maxdepth 4 -type d \( -name 'merged*' -o -name 'adaln_tables*' \) 2>/dev/null
find /mnt/model-storage -maxdepth 5 -path '*realization/complete.json' 2>/dev/null | while read f; do echo "$f: $(head -c 200 $f | tr -d '\n')"; done
```

Stop and report if any line says `MISSING`, if the shard count is not 14, or if `which ffmpeg` prints nothing. Download and install nothing.
The `find` lists the merged repacks and AdaLN tables that earlier jobs left. JOB B1b merged the 1.2 causal LoRA with `--drop-adaln`.

Then build the release folder and the scripts:

```
mkdir -p $W/rel/realization $W/script $W/smoke \
 && ln -sfn $B/intent $W/rel/intent && ln -sfn $B/intent_adapter $W/rel/intent_adapter && ln -sfn $B/codec $W/rel/codec \
 && for f in $R12/realization/*; do case "$(basename $f)" in merged|adaln_tables) ;; *) ln -sfn $f $W/rel/realization/$(basename $f);; esac; done \
 && cp $WT/tests/HartsyInference.Engine.Tests/Fixtures/Duo/user_speech_16k.wav $W/script/user.wav \
 && cp $WT/tests/HartsyInference.Diffusion.Tests/Fixtures/Duo/duo_l3_portrait_tall.png $W/script/portrait.png && cp $W/script/portrait.png $W/smoke/ \
 && ls -la $W/rel $W/rel/realization
cat > $W/script/script.json <<'EOF'
{ "description": "You are a friendly assistant in a live video call. Listen to the user and answer briefly when they ask you something.",
  "portrait": "portrait.png",
  "turns": [ { "at": 0.0, "wav": "user.wav" },
             { "at": 9.0, "text": "Thanks. Can you tell me one more thing about it?" },
             { "at": 15.0, "text": "Sorry, stop there, that is enough." } ] }
EOF
cat > $W/smoke/script.json <<'EOF'
{ "description": "You are a friendly assistant in a live video call. Listen to the user and answer briefly when they ask you something.",
  "portrait": "portrait.png",
  "turns": [ { "at": 0.0, "text": "Hello, can you hear me?" } ] }
EOF
```

Then write `$W/sampler.sh` from the block above.

The script's turns line up on the 0.708 s chunk clock as follows:

- The spoken turn, 4.3 s, covers chunks 0 to 6.
- The second turn starts at 9 s (chunk 12). It has 9 words at 0.4 s each, so it covers chunks 12 to 17, and the reply starts at chunk 18.
- The third turn starts at 15 s (chunk 21). It interrupts that reply if the assistant is still speaking at chunk 21.

The second `find` lists every release folder with its `complete.json`; the distilled one says `"stage": "dmd"`. Set
`RD=<that release folder>` (the folder holding `realization/`) for J0c and J4.

Report: the SHA, the build tails, `j0-ls.log`, the `ok`/`MISSING` lines, the shard count, the ffmpeg version, both `find` outputs and the `RD` you
chose.

## J0b Merged repack and AdaLN tables of the 1.2 release (CPU; budget 90 min; about 41 GB of disk)

The merge-at-load route peaks at about 54 GiB of host memory. Next to the Intent's 20 GiB that does not fit the host, so the conversation needs
the merged repack (`--drop-adaln`) and the causal AdaLN tables.

**If J0's `find` showed the 1.2 causal merged repack and its tables** (the B1b output; the merged manifest's `sources.lora_sha256` must start
with `05332963`), link them and skip the rest of J0b:

```
ln -sfn <that merged folder> $W/rel/realization/merged && ln -sfn <that adaln_tables folder> $W/rel/realization/adaln_tables \
 && grep -o '"lora_sha256"[^,]*' $W/rel/realization/merged/*.json && ls -la $W/rel/realization/adaln_tables
```

**Otherwise, build them.** This needs about 41 GB free on `/mnt/model-storage`. JOB B1b measured 542.5 s and a 3.73 GiB peak for the merge, and
JOB B1 measured 125 s and 24.4 GiB for the tables:

```
df -h /mnt/model-storage && cd $WT \
 && systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 /usr/bin/time -v timeout 4200 \
    dotnet tools/DuoRepack/bin/Release/net10.0/DuoRepack.dll merge --backbone $R12/realization/backbone --lora $R12/realization/dcp \
      --out $W/rel/realization/merged --drop-adaln > $W/logs/j0b-merge.log 2>&1; echo "merge exit $?" >> $W/logs/j0b-merge.log
cd $WT && systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 /usr/bin/time -v timeout 1800 \
    dotnet tools/DuoRepack/bin/Release/net10.0/DuoRepack.dll tables --backbone $R12/realization/backbone \
      --out $W/rel/realization/adaln_tables --stage causal --precision bf16 > $W/logs/j0b-tables.log 2>&1; echo "tables exit $?" >> $W/logs/j0b-tables.log
tail -5 $W/logs/j0b-merge.log $W/logs/j0b-tables.log; ls -la $W/rel/realization/adaln_tables; du -sh $W/rel/realization/merged
```

The recipe reads `realization/adaln_tables/duo_adaln_tables.safetensors`. If the file has another name, report it and do not rename it.

## J1 Whisper check, then the 3-chunk smoke (320x384, typed turn; budget 45 min)

**Whisper check.** This decodes the user clip with the CLI. Downloads are off, so if whisper-base is not cached the command fails instead of
fetching it:

```
if <gate>; then cd $WT && CUDA_VISIBLE_DEVICES=1 timeout 600 dotnet src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll transcribe \
  $W/script/user.wav -m whisper:base -b cuda --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models \
  > $W/logs/j1-whisper.log 2>&1; echo "exit $?" >> $W/logs/j1-whisper.log; tail -6 $W/logs/j1-whisper.log; else echo "GPU busy: not launched"; fi
```

**If it fails because the model is missing,** whisper-base is not on the box. Replace the `wav` turn in `$W/script/script.json` with
`{ "at": 0.0, "text": "Hi there. Can you hear me? What colour is the square you can see?" }`, leave `--speech-model` off J2 and J3, and report
that the recognizer did not run.

**Smoke.** One typed turn and at most 3 chunks. Settings:

- **Intent:** Q6_K, 45 layers on the 4090 and 19 on the 3060 (the split `DUO_V1_WEIGHTS.md` plans), with the KV planned for 4,096 tokens.
- **Realization:** on the 4090.
- **Q6_K cache:** the first run writes it (23.8 GiB and a few minutes of CPU). If the B8 jobs left
  `/mnt/model-storage/scratch/duo-intent/cache/intent-q6_k.gguf`, the command uses that file instead.

```
if <gate>; then \
 ($W/sampler.sh $W/logs/j1-mem.log & echo $! > $W/logs/sampler.pid); \
 Q=$W/cache/intent-q6_k.gguf; [ -f /mnt/model-storage/scratch/duo-intent/cache/intent-q6_k.gguf ] && Q=/mnt/model-storage/scratch/duo-intent/cache/intent-q6_k.gguf; \
 echo "intent cache $Q"; test -d $W/rel/realization/merged && \
 systemd-run --user --scope -p MemoryMax=56G -p MemorySwapMax=0 /usr/bin/time -v timeout 2700 \
  dotnet $WT/src/HartsyInference.Cli/bin/Release/net10.0/HartsyInference.Cli.dll duo $W/smoke -m duo-v1-2-causal --model-path $W/rel -b cuda \
   --width 320 --height 384 --steps 2 --window-frames 51 --seed 1 --intent-quant q6_k --intent-quant-cache $Q \
   --intent-devices cuda:1 --intent-split 45,19 --max-intent-tokens 4096 --max-chunks 3 -o $W/out/j1-smoke \
   --set paths.allowDownloads=false --set paths.modelsRoot=/mnt/model-storage/Models --set vram.noAutopromote=true \
  > $W/logs/j1.log 2>&1; echo "exit $?" >> $W/logs/j1.log; kill $(cat $W/logs/sampler.pid); \
 tail -8 $W/logs/j1.log; cat $W/out/j1-smoke/chunks.tsv; \
else echo "GPU busy: not launched"; fi
```

**Pass:** exit 0, three lines in `chunks.tsv`, and `video.mp4` written.

**A memory-plan refusal is a result, not a failure.** The refusal line reads `The Duo conversation does not fit cuda:0 ...`. If it appears,
report the line and rerun once with `--window-frames 34 --max-intent-tokens 2048`. If that is refused too, rerun with `--intent-split 46,18`,
which moves one layer off the 4090 (the documented fallback).

From the log, the `[Qwen3-VL] Layer split` line and any `uploaded per use` warning show where the Intent landed.

## J2 The 3-turn conversation at 320x384 (budget 2 h 15 min)

Run the J1 smoke command with these changes:

- the script folder is `$W/script`, not `$W/smoke`;
- add `--speech-model whisper:base`, but leave it off if J1's Whisper check failed;
- `--max-chunks 30`, `-o $W/out/j2-320x384`, logs named `j2*`, and `timeout 8100`;
- use whichever `--window-frames`, `--max-intent-tokens` and `--intent-split` J1 passed with.

## J3 The same conversation at 448x640 (budget 2 h 45 min)

Run the J2 command with `--width 448 --height 640`, `-o $W/out/j3-448x640`, logs named `j3*`, and `timeout 9900`. A memory-plan refusal here is
also a result: report it, then rerun once with `--window-frames 34`.

## J0c Release folder of the distilled release (no GPU; budget 40 min; about 41 GB of disk unless JOB B1b's merge is found)

The same layout as `$W/rel`, with the distilled release's realization. Its LoRA keys are `models.generator.`; the recipe takes them as the
distilled family.

```
mkdir -p $W/rel-distill/realization && ln -sfn $B/intent $W/rel-distill/intent && ln -sfn $B/intent_adapter $W/rel-distill/intent_adapter \
 && ln -sfn $B/codec $W/rel-distill/codec \
 && for f in $RD/realization/*; do case "$(basename $f)" in merged|adaln_tables) ;; *) ln -sfn $f $W/rel-distill/realization/$(basename $f);; esac; done \
 && ls -la $W/rel-distill $W/rel-distill/realization
```

**If J0's `find` showed the distilled merged repack and its distill tables from JOB B1b** (merged manifest `lora_sha256` starting `27b0188a`; tables
from `--stage distill`), link them into `$W/rel-distill/realization` as in J0b and write nothing. **Otherwise** run J0b's two commands with
`$RD/realization/backbone`, `$RD/realization/dcp`, `--out $W/rel-distill/realization/merged` and `--out $W/rel-distill/realization/adaln_tables`,
and `--stage distill` for the tables. JOB B1b measured 394.2 s and 3.72 GiB for the distilled merge, and JOB B1 12.9 s and 24.4 GiB for its tables.

## J4 Distilled release, the 3-turn conversation at 320x384 (budget 1 h 30 min)

Run the J2 command with these changes:

- `-m duo-v1-distill --model-path $W/rel-distill`;
- `--steps 4` (the release's own; shift 5 comes from the release);
- `-o $W/out/j4-distill-320x384`, logs named `j4*`, and `timeout 5400`.

JOB B1c measured a distilled denoise step at about 11 s with the shards cached. The causal and distilled merged shards together exceed the host
cache, so this job starts cold after J2 or J3.

## J5 Intent at Q4_K, causal, the 3-turn conversation at 320x384 (budget 2 h 15 min)

Run the J2 command with these changes:

- `--intent-quant q4_k --intent-quant-cache $W/cache/intent-q4_k.gguf`, or the B8 jobs' `/mnt/model-storage/scratch/duo-intent/cache/intent-q4_k.gguf`
  if it exists. The first run writes 16.3 GiB.
- `--intent-split 36,28`. That puts 28 layers (about 7.3 GiB), the BF16 head (1.45 GiB) and their KV share (about 0.45 GiB) on the 3060, about
  9.2 GiB against about 9.5 GiB of room. That is computed from `DUO_V1_WEIGHTS.md` (Intent fit), not measured. It leaves the 4090 about 9 GiB of
  Intent instead of about 19.
- `-o $W/out/j5-q4k-320x384`, logs named `j5*`, and `timeout 8100`.

If the 3060 stage logs `uploaded per use`, rerun once with `--intent-split 38,26`.

Q4_K can flip close `<speak>`/`<wait>` calls (the Haru lesson in the plan). Report its decisions beside J2's chunk by chunk, but do not treat a
difference as a verdict.

## Report (each of J1 to J5)

- **Run:** the head SHA, the exact command line, the exit code, and the wall time and max RSS from `time -v`.
- **Opening and placement:**
  - the CLI's `open N s; Realization on ...` line, which gives the open time and the memory plan;
  - the `[Qwen3-VL] Layer split` line and any `uploaded per use` line.
- **Per chunk:** the whole `chunks.tsv`. From it:
  - mean and max `end_to_end_ms`;
  - mean `intent_ms`, `denoise_ms` and `decode_ms`;
  - mean and worst `real_time_factor`;
  - the recognition times of the spoken turn's chunks.
- **Behaviour:** which chunks spoke, and whether `Interrupted=True` appears at chunk 21.
- **Summary:** the CLI's summary line (chunks, frames, real-time factor, `ended:`).
- **Peaks:** host `RssAnon` and `RssFile` and both cards in the sampler log, and any `OOM`, `OutOfVram` or `preload did not fit` line.
- **Output:** `video.mp4`, with its size and duration (from `ffprobe` if present, else the frame count over 24).

None of this is parity. The blocks use 2 steps, not the release's 50.
