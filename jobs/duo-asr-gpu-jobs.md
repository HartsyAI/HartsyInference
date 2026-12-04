# Duo v1 B6b (Qwen3-ASR + Qwen3-ForcedAligner): GPU-box jobs, written 2026-12-04

Nothing here has run. Send these through the manager to the GPU test session. The user types any approval in that session's own chat.

- No pods, downloads or installs, and nothing is deleted.
- Every build, output and log goes under `/mnt/model-storage/scratch/duo-asr/` (`$W` below). Nothing goes on `/` outside the repo worktree.
- Engine code: PR #1627 (`feat/duo-b6b-qwen3-asr`), head `ce4d04237815716f0b2462f49f92bcb82d925709`. Record `git rev-parse HEAD` in every report.
- A later head supersedes this one only if the manager says so.

**What the jobs show.** Qwen3-ASR-1.7B and Qwen3-ForcedAligner-0.6B run through the engine on their released weights. Duo's bundle ships
these weights, byte-identical by LFS sha256 to `Qwen/Qwen3-ASR-1.7B@7278e1e7` and `Qwen/Qwen3-ForcedAligner-0.6B@c7cbfc20`. They run on the
saved user-speech clip `tests/HartsyInference.Engine.Tests/Duo/user_speech_16k.wav`, one sentence of 4.3 s: "Hello there. Please turn the
lights on in the kitchen."

The test prints two things:

- the whole-clip call Duo makes, word by word, beside `user_speech_16k.words.txt`;
- the clip streamed through the 0.708 s chunk transcriber.

Read the comparison with care:

- `user_speech_16k.words.txt` holds **Whisper-base's** words and times, not ground truth.
- The asserted check is the words and their order, compared on letters only.
- The time differences are printed as a sanity read, not a pass bar.
- **No upstream reference runs here**: the box has no Python env, and nothing is installed. So this is a real-weight smoke test, not parity.

## Rules for every job

- One job at a time.
- In the **same command** as the launch, run `df -h / /mnt/model-storage` and the GPU gate. The gate passes when both cards are under
  1,500 MiB used and no compute process is running. If it fails, stop and report. The gate is in the prelude below.
- Each job has a hard time budget, enforced with `timeout` (given per job). Stop past it and report how far the log got.
- Wrap the test run in `/usr/bin/time -v` and the cgroup cap `systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0`. If the session
  refuses that form, use its usual form.
- No download and no install: a missing file is reported, not fetched.
- Ordinals: `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set; the jobs assume `cuda:0` is the RTX 4090 and `cuda:1` the RTX 3060. If not, swap the
  `CUDA_VISIBLE_DEVICES` value.
- A `SKIPPED:` line, or `Passed: 0`, means nothing ran; report it as not run.

Prelude (paste it at the start of every job command; it exits non-zero when the gate fails):

```
export W=/mnt/model-storage/scratch/duo-asr R=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base CUDA_DEVICE_ORDER=PCI_BUS_ID \
 && mkdir -p $W/logs && df -h / /mnt/model-storage && free -g && nvidia-smi -L \
 && nvidia-smi --query-gpu=index,name,memory.used --format=csv \
 && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] \
 && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=1500{b=1} END{print b+0}')" = 0 ] \
 && echo "GPU free"
```

`<prelude> && ...` below means these lines, then ` && `, then the job's own lines, run as one command.

## J0 Preflight and build (no GPU work; budget 20 min)

```
<prelude> && cd <repo worktree on the box> && git fetch origin && git checkout ce4d04237815716f0b2462f49f92bcb82d925709 && git rev-parse HEAD | tee $W/logs/j0-sha.log \
 && ls -la $R/speech $R/speech/recognizer $R/speech/forced-aligner 2>&1 | tee $W/logs/j0-ls.log \
 && test -f $R/speech/recognizer/config.json && test -f $R/speech/recognizer/vocab.json && test -f $R/speech/recognizer/merges.txt \
 && test -f $R/speech/recognizer/tokenizer_config.json && test -f $R/speech/recognizer/model-00001-of-00002.safetensors \
 && test -f $R/speech/recognizer/model-00002-of-00002.safetensors \
 && test -f $R/speech/forced-aligner/config.json && test -f $R/speech/forced-aligner/tokenizer_config.json \
 && test -f $R/speech/forced-aligner/model.safetensors && echo "speech files present" \
 && (cd $R/speech && timeout 600 sha256sum recognizer/model-0000*-of-00002.safetensors forced-aligner/model.safetensors) | tee $W/logs/j0-sha256.log \
 && timeout 1200 dotnet build tests/HartsyInference.Engine.Tests -c Release -f net10.0 -o $W/build-engine 2>&1 | tail -3
```

Expected sha256 (HF LFS oids, `inclusionAI/Duo-1.0-causal-base@345945e90f7a4645b0b8234f38d786ff7a7ca8f6`, read 2026-12-04):

```
a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6  recognizer/model-00001-of-00002.safetensors   (4,220,320,824 B)
6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc  recognizer/model-00002-of-00002.safetensors   (478,200,688 B)
47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7  forced-aligner/model.safetensors             (1,835,544,544 B)
```

If `speech/` or any listed file is missing, stop and report `j0-ls.log`. Do not download; the plan records the box copy of `speech/` as
unknown. Also run `find /mnt/model-storage/Models -maxdepth 5 -type d \( -name recognizer -o -name forced-aligner -o -iname 'Qwen3-ASR*' -o -iname 'Qwen3-ForcedAligner*' \)`
and report its output, in case the files are staged elsewhere. If they are, set `R` so that `$R/speech/recognizer` and
`$R/speech/forced-aligner` point at them; a folder of symlinks under `$W` is fine. A sha256 mismatch is reported, never repaired.

Report: `j0-sha.log`, `j0-ls.log`, `j0-sha256.log`, the build tail, `df -h` and `free -g`.

## J1 Real weights on the RTX 3060: whole clip and stream (budget 30 min)

```
<prelude> && cd <repo worktree on the box> \
 && export HARTSY_DUO_SPEECH_ROOT=$R CUDA_VISIBLE_DEVICES=1 \
 && (nvidia-smi --query-gpu=index,memory.used --format=csv,noheader -l 5 > $W/logs/j1-gpu.log & echo $! > $W/logs/j1-gpu.pid) \
 && systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 1800 dotnet test $W/build-engine/HartsyInference.Engine.Tests.dll \
      --filter "FullyQualifiedName~Qwen3AsrDuoUserSpeechRealWeightsTests.Cuda_WholeClip_AndStream|FullyQualifiedName~Qwen3AsrDuoUserSpeechRealWeightsTests.Released_RecognizerHead_EqualsItsEmbedding" \
      --logger "console;verbosity=detailed" \
    2>&1 | tee $W/logs/j1.log; kill $(cat $W/logs/j1-gpu.pid); \
    for c in 0 1; do echo "card $c peak MiB: $(awk -F', ' -v c=$c '$1==c{v=$2+0; if(v>m)m=v} END{print m}' $W/logs/j1-gpu.log)"; done
```

If `systemd-run --scope` drops the exported variables in this session's form, put `env HARTSY_DUO_SPEECH_ROOT=$R CUDA_VISIBLE_DEVICES=1` in
front of `/usr/bin/time` instead.

Report from `j1.log` (two tests: the head check and the CUDA run):

- the `lm_head equals embed_tokens byte for byte` line (the recogniser config ties the two; the engine reads the stored head, so it must equal the embedding; 6 sampled rows did on 2026-12-04, never the whole table);

- `load ... s`, and both `whole clip run` lines (ms, tokens, hit limit; run 1 is warm);
- the `language` and `text` line;
- the word table: Qwen3 start-end, Whisper-base start-end and the deltas;
- every `chunk NN` line, the per-chunk median and max ms, and the `streamed final text`;
- pass or fail for both tests (expected Passed 2, Failed 0, Skipped 0), with the assertion message on a failure. Each live step's decode is capped at 130 tokens since this head.

From `time -v`, report the wall time and the maximum resident set size. Report both `card N peak MiB` lines; card 1 is the one used.

If J1 fails with an out-of-memory error on the 3060 (both towers run in F32 beside the BF16 decoders), run J1 again as **J1b on the 4090**.
Use `CUDA_VISIBLE_DEVICES=0`, the same command otherwise, and budget 30 min. Report it the same way.

## J2 (optional, after J1; CPU only, budget 60 min)

The same clip on the CPU lane. It is slow: the 1.7B decoder runs on host BLAS. Its purpose is to give a second device's text and word times for
the same weights.

```
<prelude> && cd <repo worktree on the box> \
 && export HARTSY_DUO_SPEECH_ROOT=$R CUDA_VISIBLE_DEVICES=-1 \
 && systemd-run --user --scope -p MemoryMax=24G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 3600 dotnet test $W/build-engine/HartsyInference.Engine.Tests.dll \
      --filter "FullyQualifiedName~Qwen3AsrDuoUserSpeechRealWeightsTests.Cpu_WholeClip_AndStream" \
      --logger "console;verbosity=detailed" 2>&1 | tee $W/logs/j2.log
```

Report it as for J1. Also say whether the text and the word times equal J1's; the times are multiples of 80 ms, so equal or not is a clean read.

## Not sendable (needs a decision)

- **Upstream parity on the released weights** (transcript identical, word times within one 80 ms class) needs upstream `qwen-asr` (transformers
  4.57.6, torch) on the clip. That is an install on the box, or a Python env on the PC that the user has ruled out. The engine side is ready:
  the J1 command prints everything a comparison needs.
