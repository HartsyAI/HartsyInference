# Duo v1 B9 live route: GPU-box soak jobs (RTX 4090 + RTX 3060), written 2026-12-04

Nothing here has run. These jobs are for the GPU test session only. The user types any approval in that session's own chat. No pods, no
downloads, no installs, no Python, and nothing is deleted. Everything is written under `/mnt/model-storage/scratch/duo-live` (`$W`), the folder
the B7 conversation jobs use. The only exception is the build: a worktree inside the box's existing checkout (`$REPO`). Nothing goes on `/`
outside that worktree.

**Code.** Build the B9 PR (branch `feat/duo-live-route`) (PR #1635) at head `47edc3dfcdb5662289e5eefbdaa074037a794a73`, or at a later head only if
the manager names one. Record `git rev-parse HEAD` in every report.

**What it measures (an L7-style soak; not parity).** The API server runs `GET /v1/native/duo/ws`. A scripted client (`tools/DuoLiveClient`, C#,
standard library only) streams 60 s of microphone audio at real time:

- The audio is the saved 4.3 s clip "Hello there. Please turn the lights on in the kitchen." It is looped with 6 s of silence after each
  repetition, so there are 6 turns.
- The server's VAD ends each turn after 1.2 s of quiet, so the clip's 0.9 s pause does not split it.

For every chunk the client records:

- its arrival time;
- its pacing: ready, slot and due times, late or rebased;
- its A/V clock: frame start and count at 24 fps, audio start sample and count at 32 kHz;
- the server's stage times: recognition, Intent, denoise, decode, pull and end to end.

The client also keeps the server's statistics: the realised cadence (chunks/s against the 1.41 real time needs), the real-time factor, the
per-stage latency histograms and the real-time flag.

It checks A/V sync on every chunk:

- frames and audio start within one sample of each other;
- each chunk follows the previous one with no gap or overlap.

It writes every frame and the soundtrack, so ffmpeg can mux them for a look at audio against the mouth.

**Expectation.** These cards are far below real time. JOB B1e measured a denoise step at 4.6 to 6.9 s on the merge-at-load route (320x384 to 640x1024); B1c measured 11 to 15 s warm and about 140 s cold on the merged route. So a chunk takes tens of
seconds against 0.708 s. That gives these expectations:

- the output is never paced: every chunk is late and goes out when it is ready;
- most turns queue behind the conversation and interrupt the reply before them; with the default cap of 4 waiting turns (and 120 s of
  speech), a turn past it is dropped with a `warning` event, which is a result to report, not a failure;
- the real-time flag must stay `false`.

A run that reports otherwise is a finding to report, not a pass. Report every number as a measurement of this setup: Intent Q6_K, the
Whisper stand-in or typed turns, a grey still for the camera, and 2 or 4 steps.

**Variants.**

- **L2:** the distilled release, `duo-v1-distill`, 4 steps (its own; shift 5 from the release).
- **L3:** the 1.2 causal release, `duo-v1-2-causal`, 2 steps.

Both run at 320x384, and both put the Intent at Q6_K split 45/19 over the 4090 and the 3060. L1 is a short dry run of L2.

## Rules (every job)

- **One job at a time.** Each launch command starts with the gate and runs nothing unless it prints `GPU free`. The gate prints
  `df -h / /mnt/model-storage` and `nvidia-smi`. It needs both cards under 1,500 MiB used and no compute process. Everything after the gate is
  inside an `if ... fi`, so a busy GPU launches nothing and kills nothing.
- **Hard timeouts:**
  - `timeout` on the server, and a shorter one on the client;
  - the client's own `--timeout-seconds`;
  - a stop of the server at the end of every command, whatever the client did.
- **Measure and cap the server:**
  - `/usr/bin/time -v -o <log>`;
  - the memory sampler beside it;
  - `systemd-run --user --scope --unit=duo-live-lN -p MemoryMax=52G -p MemorySwapMax=0`. The server is stopped through that unit (`systemctl --user kill --signal=INT`, then `stop`), never with `pkill -f`, which could match the shell running the command.
- **No downloads.** The server reads its settings from `$W/home/.config/hartsyinference/settings.json` (via `HOME=$W/home`), which sets
  `paths.allowDownloads=false`. A missing file then fails instead of being fetched.
- **Device order.** Under `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `cuda:0` must be the 4090 and `cuda:1` the 3060. If `nvidia-smi -L` shows the
  other order, stop and report.

Set these once per shell:

```
export W=/mnt/model-storage/scratch/duo-live WT=$REPO/.claude/worktrees/duo-live-b9 CUDA_DEVICE_ORDER=PCI_BUS_ID
mkdir -p $W/logs $W/out $W/live $W/home/.config/hartsyinference
```

The gate. Use it as `if <gate>; then ...; else echo "GPU busy: not launched"; fi`:

```
df -h / /mnt/model-storage && free -g && nvidia-smi -L && nvidia-smi --query-gpu=index,name,memory.used --format=csv \
 && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] \
 && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=1500{b=1} END{print b+0}')" = 0 ] && echo "GPU free"
```

## L0 Build, preflight, settings and open messages (no GPU; budget 40 min)

**Prerequisites from the B7 jobs (`duo-conversation-gpu-jobs.md`).** This job needs what those jobs leave:

- J0: `$W/rel`, the 1.2 causal release folder with `realization/merged` and `realization/adaln_tables`, plus `$W/script/portrait.png` and
  `$W/script/user.wav`;
- J0c: `$W/rel-distill`, the distilled release folder, with its merged repack and tables;
- J1: a Q6_K Intent cache.

If any is missing, run those B7 jobs first (J0, J0b and J0c need no GPU) and report that. This job builds no release folder.

```
cd $REPO && git fetch origin feat/duo-live-route && git worktree add $WT 47edc3dfcdb5662289e5eefbdaa074037a794a73 && cd $WT && git rev-parse HEAD | tee $W/logs/l0-sha.log
timeout 1500 dotnet build src/HartsyInference.API/HartsyInference.API.csproj -c Release -f net10.0 > $W/logs/l0-build.log 2>&1; echo "api exit $?" >> $W/logs/l0-build.log
timeout 600 dotnet build tools/DuoLiveClient/DuoLiveClient.csproj -c Release > $W/logs/l0-build-client.log 2>&1; echo "client exit $?" >> $W/logs/l0-build-client.log
tail -3 $W/logs/l0-build.log $W/logs/l0-build-client.log
for t in "-d $W/rel/realization/merged" "-d $W/rel/realization/adaln_tables" "-d $W/rel-distill/realization/merged" \
  "-d $W/rel-distill/realization/adaln_tables" "-f $W/script/portrait.png" "-f $W/script/user.wav"; do test $t && echo "ok $t" || echo "MISSING $t"; done
ls -la /mnt/model-storage/scratch/duo-intent/cache/intent-q6_k.gguf $W/cache/intent-q6_k.gguf 2>&1
which curl ffmpeg
find /mnt/model-storage/Models -maxdepth 6 -iname '*whisper*' 2>/dev/null | head -20
```

**Q6_K cache.** Set `Q` to the existing cache, written relative to `/mnt/model-storage` (the server's models root here; every path in the open
message must lie under it):

- `scratch/duo-intent/cache/intent-q6_k.gguf` if that file exists;
- else `scratch/duo-live/cache/intent-q6_k.gguf` if B7 J1 wrote it;
- else either path. The first open then writes the file: 23.8 GiB and several minutes of CPU, inside the budget.

**Recogniser.** Over HTTP the recogniser is a path under the models root, not an id. If B7 J1's Whisper check passed, set `S` to the file or
folder it loaded (its log names it, and the `find` above lists the candidates), written relative to `/mnt/model-storage`. If whisper-base
is not on the box, set `S=` (empty). The open messages then leave `speechModel` out, and the client runs with
`--typed "Hello there. Please turn the lights on in the kitchen."`. That sends the clip's words as a typed turn after each repetition; the
microphone audio is counted and dropped. Report which of the two ran.

Write the settings file and the two open messages. Replace `<Q>` and `<S>` by hand, and delete the `speechModel` line when `S` is empty:

```
cat > $W/home/.config/hartsyinference/settings.json <<'EOF'
{ "settings": { "paths.modelsRoot": "/mnt/model-storage", "paths.allowDownloads": false, "vram.noAutopromote": true } }
EOF
cat > $W/live/open-distill.json <<'EOF'
{ "session": { "model": "duo-v1-distill", "modelPath": "scratch/duo-live/rel-distill", "portrait": "",
    "description": "You are a friendly assistant in a live video call. Listen to the user and answer briefly when they ask you something.",
    "width": 320, "height": 384, "steps": 4, "windowFrames": 51, "seed": 1, "maxIntentTokens": 4096,
    "intentQuant": "q6_k", "intentQuantCache": "<Q>", "intentDevices": ["cuda:1"], "intentStageLayers": [45, 19],
    "speechModel": "<S>" },
  "leadChunks": 1, "maxAheadChunks": 2, "turns": "vad", "vadSilenceMs": 1200, "format": "pcm16", "imageFormat": "png" }
EOF
sed -e 's/"duo-v1-distill"/"duo-v1-2-causal"/' -e 's#scratch/duo-live/rel-distill#scratch/duo-live/rel#' -e 's/"steps": 4/"steps": 2/' \
  $W/live/open-distill.json > $W/live/open-causal.json
cat $W/live/open-distill.json $W/live/open-causal.json
cat > $W/sampler-api.sh <<'EOF'
#!/bin/bash
while true; do
  P=$(pgrep -n -f HartsyInference.API.dll)
  if [ -n "$P" ] && [ -r /proc/$P/status ]; then
    echo "$(date +%T) pid=$P $(grep -E '^(VmRSS|VmHWM|RssAnon|RssFile)' /proc/$P/status | tr -s ' \t' ' ' | tr '\n' ' ') gpu: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
  fi
  sleep 5
done >> "$1"
EOF
chmod +x $W/sampler-api.sh
```

Stop and report if any line says `MISSING`, if a build failed, or if `which curl ffmpeg` prints nothing for curl. Without ffmpeg, skip the mux
in the report. Download and install nothing.

## L1 Dry run: distilled, 10 s of audio, at most 3 chunks (budget 50 min)

This checks the open (Intent load and split, memory plan), the handshake, one VAD turn and the stop path before the long runs. The command
below is the template for L2 and L3. `<TYPED>` is empty, or `--typed "Hello there. Please turn the lights on in the kitchen."` when `S` is
empty.

```
if <gate>; then \
 cd $WT && ($W/sampler-api.sh $W/logs/l1-mem.log & echo $! > $W/logs/sampler.pid); \
 HOME=$W/home HartsyInference__Backend=cuda systemd-run --user --scope --unit=duo-live-l1 -p MemoryMax=52G -p MemorySwapMax=0 \
   /usr/bin/time -v -o $W/logs/l1-time.log timeout 3000 \
   dotnet $WT/src/HartsyInference.API/bin/Release/net10.0/HartsyInference.API.dll --urls http://127.0.0.1:5056 > $W/logs/l1-server.log 2>&1 & \
 for i in $(seq 1 90); do curl -sf http://127.0.0.1:5056/health > /dev/null && break; sleep 2; done; echo "health after $i tries"; \
 curl -s http://127.0.0.1:5056/settings/engine/paths.allowDownloads | tee $W/logs/l1-settings.log; echo; \
 curl -s http://127.0.0.1:5056/settings/engine/paths.modelsRoot | tee -a $W/logs/l1-settings.log; echo; \
 grep -q '"value":false' $W/logs/l1-settings.log && grep -q '"value":"/mnt/model-storage"' $W/logs/l1-settings.log && echo "settings ok" && \
 timeout 2700 dotnet $WT/tools/DuoLiveClient/bin/Release/net10.0/DuoLiveClient.dll --url ws://127.0.0.1:5056/v1/native/duo/ws \
   --open $W/live/open-distill.json --portrait $W/script/portrait.png --wav $W/script/user.wav --seconds 10 --gap 6 --turns vad \
   --out $W/out/l1-dry --max-chunks 3 --idle-seconds 900 --timeout-seconds 2600 <TYPED> > $W/logs/l1-client.log 2>&1; \
 echo "client exit $?" >> $W/logs/l1-client.log; \
 systemctl --user kill --signal=INT duo-live-l1.scope; sleep 30; systemctl --user stop duo-live-l1.scope; kill $(cat $W/logs/sampler.pid); \
 tail -30 $W/logs/l1-client.log; grep -E "DuoConversation|DuoLive|Layer split|uploaded per use|does not fit" $W/logs/l1-server.log | tail -20; \
 grep -E "Maximum resident|Elapsed \(wall" $W/logs/l1-time.log; \
else echo "GPU busy: not launched"; fi
```

The client runs only after the server reports `paths.allowDownloads` false and `paths.modelsRoot` `/mnt/model-storage` (`settings ok` in the output). If that line is missing, the settings file was not read: report the two `curl` answers and stop; the scope is stopped either way.

**Pass:**

- client exit 0;
- `ready` in the client log;
- at least 3 chunks and a final one;
- `A/V clock problems: 0`;
- `real-time flag: false`.

**Results, not failures.** A refusal in the client log (`{"type":"error",...}`) is a result. For `duo.memory.does_not_fit`, report the
figures and rerun once with `"windowFrames": 34, "maxIntentTokens": 2048` in the open message. If that is refused too, rerun with
`"intentStageLayers": [46, 18]`.

## L2 Soak: distilled, 60 s of audio (budget 1 h 30 min)

Run the L1 command with these changes:

- `--seconds 60 --max-chunks 60 --idle-seconds 900 --timeout-seconds 4800 --out $W/out/l2-distill`, client `timeout 5000`, server
  `timeout 5400`;
- logs named `l2-*` and the scope unit `duo-live-l2` (in `--unit`, `systemctl` and the settings log name);
- the open message from whatever L1 passed with.

The run ends when 60 chunks have arrived, when the conversation has been quiet for 900 s after the microphone ended and after its first chunk (the idle timer starts only once a chunk has arrived, and a cold step was about 140 s in JOB B1c, so four cold steps could pass 300 s), when its Intent context is
full (`ended: context_limit` is a result), or at the timeout.

Then mux, if ffmpeg is present:

```
cd $W/out/l2-distill && timeout 600 ffmpeg -nostdin -y -framerate 24 -start_number 0 -i frames/frame_%06d.png -i audio.wav \
  -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest l2.mp4 > $W/logs/l2-mux.log 2>&1; echo "mux exit $?"; ls -la l2.mp4
```

## L3 Soak: 1.2 causal, 2 steps, 60 s of audio (budget 1 h 15 min)

Run the L2 command with these changes:

- `--open $W/live/open-causal.json --out $W/out/l3-causal`;
- logs named `l3-*` and the scope unit `duo-live-l3`;
- server `timeout 4500`, client `timeout 4200`, `--timeout-seconds 4000`.

The causal and distilled merged shards together exceed the host page cache, so this job starts cold after L2. Mux as in L2 into `l3.mp4`.

## Report (each of L1 to L3)

- **Run:**
  - the head SHA and the exact commands;
  - client and server exit codes;
  - wall time and max RSS from `time -v`;
  - whether the recogniser or `--typed` ran.
- **Open:** from the server log:
  - the open time and the memory plan (also in `ready.json`);
  - the `[Qwen3-VL] Layer split` line and any `uploaded per use` line.
- **Cadence and honesty:** `summary.txt` whole. It holds:
  - chunks received and the end reason;
  - the first-chunk latency after the microphone started;
  - inter-arrival mean, p50 and max against 708 ms;
  - the server's `chunksPerSecond` against `realTimeChunksPerSecond`;
  - `realTimeFactor`, busy and idle seconds, late and rebases;
  - turns (skipped, refused);
  - the real-time flag and its basis.
- **Latency histogram:** the per-stage table from `summary.txt`, and `stats.json`'s `stages` buckets for `endToEnd`, `denoise` and `send`.
- **Per chunk:** the whole `chunks.tsv`. From it:
  - which chunks spoke;
  - where `interrupted` is true;
  - mean and max `end_to_end_ms`;
  - mean `intent_ms`, `denoise_ms` and `decode_ms`.
- **A/V sync:**
  - the `A/V clock problems` count and lines;
  - the frame count against `audio.wav`'s duration (frames / 24 against samples / 32,000);
  - the muxed mp4's size and duration (`ffprobe` if present);
  - one sentence on whether the audio sits with the mouth when watched. Say "not watched" if nobody watched it.
- **Input caps:** `droppedTurns`, `pendingTurns`, `micSamplesDropped` and `rejectedTurns` from `stats.json`, and every `event:` line (warnings)
  in the client log.
- **Peaks:**
  - host `RssAnon` and `RssFile` and both cards from the sampler log;
  - any `OOM`, `OutOfVram`, `preload did not fit` or `does not fit` line.

None of this is parity: the blocks use 2 or 4 steps, the Intent is Q6_K, and the camera is a grey still.
