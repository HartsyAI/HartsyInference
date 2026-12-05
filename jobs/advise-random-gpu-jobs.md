# AdviseRandom opt-in: GPU-box jobs, written 2026-12-04

Nothing here has run. Send through the manager to the GPU test session; the user types any approval in that session's own chat. No pods, no
downloads, no installs, nothing deleted. Every output, build and log goes under `/mnt/model-storage/scratch/advise-random/` (`$W` below); nothing on
`/` outside the repo worktree. Engine code: the PR head `e77f456dccda161085efc94da592c32ccf51856c` (record `git rev-parse HEAD` in every report; a later head supersedes
this one only if the manager says so).

What the jobs measure: how fast the released LongCat-Video INT8 DiT widens to BF16 on the host (what a CPU shard needs) from a **cold** page
cache on the box's spinning RAID (md0), by three routes of `LongCatInt8WideningLoadTimeTests` (Diffusion.Tests, `Category=Integration`, CPU only):

- `policy`: the load path at this head, `LongCatCheckpoint.Open` then `QuantizedWeightPolicy`, which reads each INT8 weight into owned memory in
  16 MiB positional reads (`ShardedSafeTensorSet.ReadOwnedCopy`) before widening it. The time includes `Open`.
- `mapped-random`: the load path before this PR: widen straight from a mapping advised `MADV_RANDOM`. Stops after `HARTSY_LONGCAT_WIDEN_SECONDS`.
- `mapped-readahead`: the same with readahead left on (what the new default gives a caller that still walks the mapping). Same stop.

The routes widen to the same bytes (CPU unit test `ShardAdviceTests`); these jobs measure disk reads only. Expected (not measured): `mapped-random`
a few MB/s, the other two near the RAID's sequential rate (about 290 MB/s by `dd bs=16M` in an earlier job).

## Rules for every job

- One job at a time. In the **same command** as the launch: `df -h / /mnt/model-storage`, and the GPU gate (both cards under 1,500 MiB used and
  no compute process; stop and report if not). The jobs use no GPU; the gate is so they never overlap a GPU job's disk reads.
- Hard time budget per job with `timeout` (given per job). Stop past it and report how far the log got.
- `/usr/bin/time -v` around the test run, the md0 sampler below, and a cgroup cap `MemoryMax=52G`
  (`systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0`; use the session's usual form if that one is refused).
- No download, no install: a missing file is reported, not fetched.
- **Cold cache** before each measured run: drop every shard of the release from the page cache with
  `dd if=<shard> iflag=nocache count=0`, then measure residency with the session's mincore helper; report the resident percentage per shard
  before the run (expect about 0%). If a shard stays resident, report it and do not compare that run.

Prelude (paste at the start of every job command; it exits non-zero when the gate fails):

```
export W=/mnt/model-storage/scratch/advise-random CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=-1 \
 && mkdir -p $W/logs && df -h / /mnt/model-storage && free -g && nvidia-smi -L \
 && nvidia-smi --query-gpu=index,name,memory.used --format=csv \
 && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] \
 && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=1500{b=1} END{print b+0}')" = 0 ] \
 && echo "GPU free"
```

`<prelude> && ...` below means these lines, then ` && ` and the job's own lines, as one command.

md0 read sampler (written once in A0; started in the background by each measured job, stopped after it): md0's read MB/s every 5 s from
`/proc/diskstats` (field 6 is sectors read, 512 bytes each).

```
cat > $W/md0.sh <<'EOF'
#!/bin/bash
# usage: md0.sh <log>; prints md0 read MB/s every 5 s until killed
prev=$(awk '$3=="md0"{print $6}' /proc/diskstats)
while true; do
  sleep 5
  now=$(awk '$3=="md0"{print $6}' /proc/diskstats)
  echo "$(date +%T) md0_read_MBps=$(( (now - prev) * 512 / 5 / 1000000 ))"
  prev=$now
done >> "$1"
EOF
chmod +x $W/md0.sh
```

Cold-cache step (`<cold>` below; `$D` is the release folder found in A0):

```
for f in $D/*.safetensors; do dd if=$f iflag=nocache count=0 status=none; done && <mincore helper> $D/*.safetensors | tee -a $W/logs/residency.log
```

## A0 Preflight and build (no measurement; budget 30 min)

Finds the INT8 release (a folder holding `quantized_model.safetensors.index.json` beside its shards). Also lists whether the real weights of
the other loaders this PR touches are on the box; report absent ones, fetch nothing.

```
<prelude> && cd <repo worktree on the box> && git fetch origin && git checkout e77f456dccda161085efc94da592c32ccf51856c && git rev-parse HEAD | tee $W/logs/a0-sha.log \
 && find /mnt/model-storage -maxdepth 6 -name quantized_model.safetensors.index.json 2>/dev/null | tee $W/logs/a0-longcat.log \
 && (find /mnt/model-storage -maxdepth 4 -type d \( -iname '*minimax*m3*' -o -iname '*kimi*' -o -iname '*ergo*' -o -iname '*deepseek*v4*' \
      -o -iname '*hy4*' -o -iname '*ernie*5*' -o -iname '*maxwell*' \) 2>/dev/null; true) | tee $W/logs/a0-other.log \
 && timeout 1500 dotnet build tests/HartsyInference.Diffusion.Tests -c Release -f net10.0 -o $W/build-diffusion 2>&1 | tail -3
```

Then write `$W/md0.sh` (block above). Pick `D` as the folder of the first line of `a0-longcat.log` whose shards are complete (`ls -la $D`; the
release is about 15 GB). If none is found, stop and report `a0-longcat.log` (no download).

Report: `a0-sha.log`, `a0-longcat.log`, `ls -la $D`, `a0-other.log`, the build tail, `df -h` and `free -g`.

## A1 Old route, cold: `mapped-random` (budget 20 min)

```
<prelude> && export D=<release folder> && <cold> && ($W/md0.sh $W/logs/a1-md0.log & echo $! > $W/logs/md0.pid) \
 && HARTSY_LONGCAT_INT8_INDEX=$D/quantized_model.safetensors.index.json HARTSY_LONGCAT_WIDEN_MODE=mapped-random HARTSY_LONGCAT_WIDEN_SECONDS=600 \
    systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 1200 dotnet test $W/build-diffusion/HartsyInference.Diffusion.Tests.dll \
      --filter "FullyQualifiedName~LongCatInt8WideningLoadTimeTests" --logger "console;verbosity=detailed" \
    2>&1 | tee $W/logs/a1.log; kill $(cat $W/logs/md0.pid)
```

Report: the `[LongCatWiden]` line (weights, INT8 MiB, seconds, MB/s, `complete`), `time -v` wall time and maximum resident set size, the
median and peak of `a1-md0.log`, the residency before the run.

## A2 New route, cold: `policy` (budget 30 min)

Memory: `policy` holds every widened weight until the end, about twice the INT8 bytes (some 32 GB of BF16 for the 15.9 GB release), plus the
runtime. The box has 62 GiB, so run it under `MemoryMax=52G` and nothing else. The test refuses to start when the memory .NET sees as
available (the cgroup cap) is under twice the INT8 bytes plus 4 GiB; report that message if it appears, and do not raise the cap past 52G.

```
<prelude> && export D=<release folder> && <cold> && ($W/md0.sh $W/logs/a2-md0.log & echo $! > $W/logs/md0.pid) \
 && HARTSY_LONGCAT_INT8_INDEX=$D/quantized_model.safetensors.index.json HARTSY_LONGCAT_WIDEN_MODE=policy \
    systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 1800 dotnet test $W/build-diffusion/HartsyInference.Diffusion.Tests.dll \
      --filter "FullyQualifiedName~LongCatInt8WideningLoadTimeTests" --logger "console;verbosity=detailed" \
    2>&1 | tee $W/logs/a2.log; kill $(cat $W/logs/md0.pid)
```

Report: as A1, plus whether the run passed. Pass rule (stated before the run): `complete=True` and the `[LongCatWiden]` MB/s at least 100.

## A3 Default advice, cold: `mapped-readahead` (budget 20 min)

Same as A1 with `HARTSY_LONGCAT_WIDEN_MODE=mapped-readahead` and logs `a3.log` / `a3-md0.log`. It shows what the new default gives code that
still walks a mapping.

## Not in these jobs

- Any GPU work, and the LongCat recipe end to end (the CUDA route keeps INT8 packed and does not widen on the host).
- The other loaders' cold-load times: run only if A0 finds their real weights; the manager writes those jobs then.
- Windows: `MADV_RANDOM` does not exist there, so the old route's slowness cannot be reproduced on a PC.
