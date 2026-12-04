# Duo v1 B8 Intent fit: GPU-box jobs, written 2026-12-04

Nothing here has run. Send through the manager to the GPU test session; the user types any approval in that session's own chat. No pods, no
downloads, no installs, nothing deleted. Every output, build and log goes under `/mnt/model-storage/scratch/duo-intent/` (`$W` below); nothing on
`/` outside the repo worktree. Engine code: PR #1618 head `1e581ff0a3d0cf72be0cbf1953f018f0251157b9` (record `git rev-parse HEAD` in every report; a later head
supersedes this one only if the manager says so).

What the jobs measure: whether the released Intent (Qwen3-VL-32B + Duo adapter, `Duo-1.0-causal-base@345945e9`) loads through the fit route
(projections re-quantized at load into a GGUF cache, LoRA as adjuncts, layers split over the 4090 and the 3060), its host and device memory,
load time, and its `<speak>`/`<wait>` decisions and speed on a fixed synthetic chat. **No BF16 reference can run on this box** (66.7 GB fits
neither the cards nor the host), so every quality statement is relative between block types, never against BF16 or upstream.

## Rules for every job

- Every job sets `DUO_INTENT_MAX_TOKENS=4096` (also the test's default since this head): the split plans the KV cache for it and the
  session never doubles its cache (a doubling holds old and new at once, 2 + 4 GiB).

- One job at a time. In the **same command** as the launch: `df -h / /mnt/model-storage`, and the GPU gate (both cards under 1,500 MiB used and no
  compute process; stop and report if not). The gate is in the prelude below.
- Hard time budget per job with `timeout` (given per job). Stop past it and report how far the log got.
- `/usr/bin/time -v` around the test run, the memory sampler below on the test host PID, and a cgroup cap `MemoryMax=40G` (the mechanism JOB B1
  used for its 40 GB cap; below written as `systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0`; use the session's usual form if that
  one is refused).
- No download, no install: a missing file is reported, not fetched.
- Ordinals: run `CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi -L` in the prelude; the jobs assume `cuda:0` = RTX 4090 and `cuda:1` = RTX 3060 under
  `CUDA_DEVICE_ORDER=PCI_BUS_ID`. If not, swap the two in `DUO_INTENT_DEVICES` and the split.
- Disk: the converted-weight caches go to `$W/cache` (Q6_K 23.8 GiB, Q4_K 16.3 GiB, Q8_0 30.9 GiB). J1 needs about 25 GiB free on
  `/mnt/model-storage`; J3 another 17; J4 another 31. Keep the caches until the manager says otherwise (later jobs reuse them; a rebuild costs the
  conversion again).

Prelude (paste at the start of every job command; it exits non-zero when the gate fails):

```
export W=/mnt/model-storage/scratch/duo-intent R=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base CUDA_DEVICE_ORDER=PCI_BUS_ID \
 && mkdir -p $W/cache $W/out $W/logs && df -h / /mnt/model-storage && free -g && nvidia-smi -L \
 && nvidia-smi --query-gpu=index,name,memory.used --format=csv \
 && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] \
 && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=1500{b=1} END{print b+0}')" = 0 ] \
 && echo "GPU free"
```

`<prelude> && ...` below means these lines, then ` && ` and the job's own lines, as one command.

Memory sampler (written once in J0; started in the background by each GPU job, stopped after it): samples the test host's
`VmRSS`/`VmHWM`/`RssAnon`/`RssFile` and both cards' memory every 5 s.

```
cat > $W/sampler.sh <<'EOF'
#!/bin/bash
# usage: sampler.sh <log>; samples the newest testhost process every 5 s until killed
while true; do
  P=$(pgrep -n -f testhost.dll)
  if [ -n "$P" ] && [ -r /proc/$P/status ]; then
    echo "$(date +%T) pid=$P $(grep -E '^(VmRSS|VmHWM|RssAnon|RssFile)' /proc/$P/status | tr -s ' \t' ' ' | tr '\n' ' ') gpu: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
  fi
  sleep 5
done >> "$1"
EOF
chmod +x $W/sampler.sh
```

## J0 Preflight and build (no GPU work; budget 30 min)

```
<prelude> && cd <repo worktree on the box> && git fetch origin && git checkout 1e581ff0a3d0cf72be0cbf1953f018f0251157b9 && git rev-parse HEAD | tee $W/logs/j0-sha.log \
 && ls -la $R/intent $R/intent_adapter 2>&1 | tee $W/logs/j0-ls.log \
 && test -f $R/intent/config.json && test -f $R/intent/preprocessor_config.json && test -f $R/intent/video_preprocessor_config.json \
 && [ "$(ls $R/intent/model-000*-of-00014.safetensors | wc -l)" = 14 ] \
 && test -f $R/intent_adapter/adapter_model.safetensors && test -f $R/intent_adapter/protocol_manifest.json && test -f $R/intent_adapter/tokenizer.json \
 && timeout 1500 dotnet build tests/HartsyInference.Engine.Tests -c Release -f net10.0 -o $W/build-engine 2>&1 | tail -3 \
 && timeout 900 dotnet build tests/HartsyInference.LLM.Tests -c Release -f net10.0 -o $W/build-llm 2>&1 | tail -3
```

Then write `$W/sampler.sh` (block above). If `intent/` lacks `config.json` or any shard, or the adapter files are missing, stop and report `j0-ls.log`
(no download). The shards' sha256 were listed in the B5 job file (J0 there); re-hash only if the B5 preflight did not run.

Report: `j0-sha.log`, `j0-ls.log`, both build tails, `df -h` and `free -g`.

## J0b Packed GEMM with LoRA adjuncts against the CPU, tiny model (mandatory before J1; budget 10 min)

Runs on the 3060 alone (`CUDA_VISIBLE_DEVICES=1` under `PCI_BUS_ID`); the Windows PC's 3060 under its GPU lock would do as well. Tiny random
model, no weights read: Q8_0 and Q4_K with a LoRA on q, k, v, o and the head, each with weight casts cached and transient (J1 to J4 run with
casts transient: since this head the packed Intent route turns `CacheWeightCasts` off on its own device stages unless
`DUO_INTENT_CACHE_CASTS=1` asks to keep them), CUDA against the CPU load of the same cache, then a two-backend split on one device against one
backend. It checks in minutes the path J1 needs an hour to reach: a packed weight plus its adjunct on CUDA. **If it fails, stop and report; do
not start J1.**

```
<prelude> && CUDA_VISIBLE_DEVICES=1 timeout 600 dotnet test $W/build-llm/HartsyInference.LLM.Tests.dll \
  --filter "FullyQualifiedName~Qwen3VlQuantizedLoadTests.Cuda_PackedBaseWithAdapter_TracksTheCpuLoad" --logger "console;verbosity=detailed" \
  2>&1 | tee $W/logs/j0b.log
```

Report: every relRMS line (`CUDA Q8_0 casts cached+adapter ...` and so on, 24 lines) and pass/fail. The 1e-2 bound against the CPU is a sanity bound set
before any GPU run; the figures are what count. The two-stage-vs-one bound is 1e-5.

## J1 Load only, Q6_K, split 4090 + 3060 (writes the Q6_K cache on first run; budget 60 min)

The first run converts the 64 layers' projections to Q6_K one tensor at a time into `$W/cache/intent-q6_k.gguf` (about 3 to 11 minutes of CPU
measured on an 8-thread PC, plus reading 66.7 GB and writing 23.8 GiB), maps it, splits 45 layers on the 4090 and 19 on the 3060 (the head, BF16,
on the 3060), preloads, and runs one 30-token text forward and one decode step through the whole stack (packed GEMM with the LoRA adjuncts on CUDA).

```
<prelude> && ($W/sampler.sh $W/logs/j1-mem.log & echo $! > $W/logs/sampler.pid) \
 && DUO_INTENT_DIR=$R/intent DUO_INTENT_ADAPTER_DIR=$R/intent_adapter DUO_INTENT_DEVICES="cuda:0+cuda:1" DUO_INTENT_QUANT=q6_k DUO_INTENT_HEAD=native \
    DUO_INTENT_CACHE=$W/cache/intent-q6_k.gguf DUO_INTENT_SPLIT="45,19" DUO_INTENT_MAX_TOKENS=4096 \
    systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 3600 dotnet test $W/build-engine/HartsyInference.Engine.Tests.dll \
      --filter "FullyQualifiedName~DuoIntentFitRealWeightsTests.Load_ReportsPlacementMemoryAndTime" --logger "console;verbosity=detailed" \
    2>&1 | tee $W/logs/j1.log; kill $(cat $W/logs/sampler.pid); ls -la $W/cache; nvidia-smi --query-gpu=index,memory.used --format=csv
```

(`systemd-run --scope` runs the command as a child of the calling shell, so the `DUO_INTENT_*` assignments before it reach the test host; if the
session's cap mechanism does not pass the environment, export the variables first.)

Report: from `j1.log` the `[DuoIntentFit]` lines (open seconds, split, per-device used MiB and weight MiB, host `VmHWM`/`RssAnon`/`RssFile` after load
and after the forward, prefill and decode-step ms, first token), the `[Qwen3-VL]` cache lines (convert count, `Re-quantization:` error, cache MB),
the `[preload]` lines (kept per stage), pass/fail; from `time -v` the wall time and maximum resident set size; the peak of `RssAnon` and of each
card in `j1-mem.log`; cache file size. Expected from the budget (computed, not measured): about 20 GiB host anonymous memory, 4090 about 19 to 21
GiB, 3060 about 9 to 11 GiB. The 3060 stage at 45 + 19 is the tight one (computed about 9.1 GiB against about 9.5 GiB of room).
If a card runs out of memory, or the log shows a `[Qwen3-VL] Stage N ... needs about` warning, report it and rerun once with
`DUO_INTENT_SPLIT="46,18"` (if the 3060 was short; not 44,20, which loads the 3060 further) or `"43,21"` (if the 4090 was).

A second run of J1 (cache present) measures the load without conversion; run it only if the manager wants the cached-load time (budget 20 min).

## J2 One Intent generation, Q6_K split (after J1 passes; budget 45 min)

The fixed synthetic chat of `DuoIntentFitRealWeightsTests.Generate_PrintsDecisionsAndSpeed` (there is no released-input fixture for the Intent:
the B5 protocol trace uses a char tokenizer and a scripted model): description "You are a friendly assistant in a live video call. ...", the
English utterance "Hi there. Can you hear me? What colour is the square you can see?" aligned over the first 60% of 10 chunks (0.708 s each, so
the speech gate forces `<wait>` until about chunk 6), and 17 frames per chunk of a red square moving over a grey gradient (96x72, resized by
the Intent's video bounds). Prints per chunk: decision (`<speak>`/`<wait>`), decision source, gate, the `<speak>` minus `<wait>` logit at the
chunk's first forward, committed tokens and text, ms; then one-token steps and tok/s, prefill tokens and seconds; writes
`$W/out/decisions-q6_k-head-native-cuda_0+cuda_1.tsv`.

```
<prelude> && ($W/sampler.sh $W/logs/j2-mem.log & echo $! > $W/logs/sampler.pid) \
 && DUO_INTENT_DIR=$R/intent DUO_INTENT_ADAPTER_DIR=$R/intent_adapter DUO_INTENT_DEVICES="cuda:0+cuda:1" DUO_INTENT_QUANT=q6_k DUO_INTENT_HEAD=native \
    DUO_INTENT_CACHE=$W/cache/intent-q6_k.gguf DUO_INTENT_SPLIT="45,19" DUO_INTENT_MAX_TOKENS=4096 DUO_INTENT_CHUNKS=10 DUO_INTENT_OUT=$W/out \
    systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 2700 dotnet test $W/build-engine/HartsyInference.Engine.Tests.dll \
      --filter "FullyQualifiedName~DuoIntentFitRealWeightsTests.Generate_PrintsDecisionsAndSpeed" --logger "console;verbosity=detailed" \
    2>&1 | tee $W/logs/j2.log; kill $(cat $W/logs/sampler.pid); cat $W/out/decisions-*.tsv
```

Report: the per-chunk lines and the TSV (and any `stream ended (...)` line: a context-limit stop shortens the chat and the J3 comparison), tok/s, the `after the chat` memory lines, `time -v` wall and max RSS, peaks from `j2-mem.log`. Say
plainly that the chat is synthetic and the decisions are not compared with upstream.

## J3 Quant comparison, separate: Q4_K against Q6_K on the same chat (after J2; budget 60 min, writes the Q4_K cache)

Metric (stated before the run): over the 10 chunks of the same chat, **decision agreement** = chunks whose decision (`<speak>`/`<wait>`) is the
same at Q4_K and Q6_K, the first chunk where they differ, and the change in the first-forward `<speak>` minus `<wait>` margin per chunk. Q6_K is
the reference only because BF16 cannot run here; agreement says nothing about either against BF16. Chunks under the speech gate are forced
`<wait>`, so the informative chunks are the ones after the utterance (source not `forced_wait_*`).

```
<prelude> && ($W/sampler.sh $W/logs/j3-mem.log & echo $! > $W/logs/sampler.pid) \
 && DUO_INTENT_DIR=$R/intent DUO_INTENT_ADAPTER_DIR=$R/intent_adapter DUO_INTENT_DEVICES="cuda:0+cuda:1" DUO_INTENT_QUANT=q4_k DUO_INTENT_HEAD=native \
    DUO_INTENT_CACHE=$W/cache/intent-q4_k.gguf DUO_INTENT_SPLIT="48,16" DUO_INTENT_MAX_TOKENS=4096 DUO_INTENT_CHUNKS=10 DUO_INTENT_OUT=$W/out \
    systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 3600 dotnet test $W/build-engine/HartsyInference.Engine.Tests.dll \
      --filter "FullyQualifiedName~DuoIntentFitRealWeightsTests.Generate_PrintsDecisionsAndSpeed" --logger "console;verbosity=detailed" \
    2>&1 | tee $W/logs/j3.log; kill $(cat $W/logs/sampler.pid) \
 && paste $W/out/decisions-q6_k-head-native-cuda_0+cuda_1.tsv $W/out/decisions-q4_k-head-native-cuda_0+cuda_1.tsv \
    | awk -F'\t' 'NR>1{n++; same+=($2==$9); if($2!=$9 && !first) first=$1; printf "chunk %s q6k %s %s margin %.3f | q4k %s %s margin %.3f | delta %.3f\n",$1,$2,$3,$4,$9,$10,$11,$11-$4}
                  END{printf "agreement %d/%d, first difference %s\n", same, n, first?first:"none"}' | tee $W/logs/j3-compare.log
```

Report: `j3-compare.log`, any `stream ended (...)` line in either run, Q4_K tok/s and memory, cache size.

## J4 (optional, after J3; budget 90 min) Q8_0 split, partly uploaded per use

Q8_0 does not fit the two cards resident (about 31 GiB of layers); with `vram.noAutopromote=true` the layers that do not fit are uploaded on each
use, so expect it much slower than J2. Same chat; adds a third point to the J3 comparison (Q8_0 as the closest-to-BF16 reference available here).

```
<prelude> && ($W/sampler.sh $W/logs/j4-mem.log & echo $! > $W/logs/sampler.pid) \
 && HARTSY_GPU_TEST_KNOBS="vram.noAutopromote=true" DUO_INTENT_DIR=$R/intent DUO_INTENT_ADAPTER_DIR=$R/intent_adapter \
    DUO_INTENT_DEVICES="cuda:0+cuda:1" DUO_INTENT_QUANT=q8_0 DUO_INTENT_HEAD=native DUO_INTENT_CACHE=$W/cache/intent-q8_0.gguf \
    DUO_INTENT_SPLIT="42,22" DUO_INTENT_MAX_TOKENS=4096 DUO_INTENT_CHUNKS=10 DUO_INTENT_OUT=$W/out \
    systemd-run --user --scope -p MemoryMax=40G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 5400 dotnet test $W/build-engine/HartsyInference.Engine.Tests.dll \
      --filter "FullyQualifiedName~DuoIntentFitRealWeightsTests.Generate_PrintsDecisionsAndSpeed" --logger "console;verbosity=detailed" \
    2>&1 | tee $W/logs/j4.log; kill $(cat $W/logs/sampler.pid)
```

Then the J3 `paste | awk` with the Q8_0 TSV against each of the other two. Report the `[preload] stage ... kept=` lines (how much stayed
resident), tok/s and the agreement lines.

## Not in these jobs

- BF16 reference or upstream parity (needs an 80 GB card; plan decision 4).
- Vulkan.
- The Intent inside the Duo recipe or service (B7).
