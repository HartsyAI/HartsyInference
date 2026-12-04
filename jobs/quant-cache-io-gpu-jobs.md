# Quant cache source reads: GPU-box jobs, written 2026-12-04

Nothing here has run. Send through the manager to the GPU test session; the user types any approval in that session's own chat. No pods, no
downloads, no installs, nothing deleted outside `$W`. Engine code: the quant-cache read-order PR, head `52cea43cf59e38a94bd5e6ce676009aaa54b0b7d`
(record `git rev-parse HEAD` in every report; a later head supersedes this one only if the manager says so).

What the jobs measure: whether the Intent's Q6_K conversion now reads `md0` at disk speed. Before the change it wrote 2.36 GB of cache in 20 minutes
(7.2 GB/h), reading md0 at 4.8 MB/s with the test host at 10% of one core. Cause, from the code: `ShardedSafeTensorSet` advises every mapped shard
`MADV_RANDOM`, so each page fault of the conversion read one page. The PR registers and converts weights in shard file order; one reader copies
each weight and its scale companions into owned memory with 16 MiB `pread`s, at most `ParallelProduceAhead` (4 on 16 threads) weights ahead of
the write, and the cache is written front to back. Measured by the manager on this box: one cold 4.88 GB shard read by `dd bs=16M` at 288 MB/s;
two parallel streams 262 MB/s total.

**Merge condition for the PR:** the Intent Q6_K conversion on the box (J2) grows the cache at least 80 GB/h (expect 150 to 250 MB/s of source
reading) with page-cache pressure under `MemoryMax=52G`.

## Rules for every job

- Everything under `/mnt/model-storage/scratch/quant-io` (`$W`): builds, caches, logs. Nothing on `/` outside the repo worktree.
- One job at a time. `df -h / /mnt/model-storage` in the same command as the launch; for a job that uses a GPU, also the GPU gate in the prelude
  (both cards under 1,500 MiB used and no compute process; it prints `GPU free` or exits non-zero).
- No install, no download: a missing file is reported, not fetched.
- Hard time budget per job with `timeout` (given per job). Stop past it and report how far the logs got.
- GPU jobs: `/usr/bin/time -v` around the test run, cgroup cap `MemoryMax=52G` (`systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0`;
  use the session's usual form if that one is refused), and the sampler below every 10 s.
- Ordinals: under `CUDA_DEVICE_ORDER=PCI_BUS_ID` the 4090 is `cuda:1` and the 3060 is `cuda:0`. The prelude prints `nvidia-smi -L`; if that
  is not so, swap the two in `DUO_INTENT_DEVICES`.

Prelude (paste at the start of every job command; `<prelude> && ...` below means these lines, then ` && ` and the job's lines, as one command):

```
export W=/mnt/model-storage/scratch/quant-io R=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base CUDA_DEVICE_ORDER=PCI_BUS_ID \
 && mkdir -p $W/cache $W/logs && df -h / /mnt/model-storage && free -g && nvidia-smi -L \
 && nvidia-smi --query-gpu=index,name,memory.used --format=csv \
 && [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] \
 && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>=1500{b=1} END{print b+0}')" = 0 ] \
 && echo "GPU free"
```

Job 1 uses no GPU; its command keeps the `df -h` but not the gate.

Sampler (write once in J0): every 10 s, the cache folder's allocated bytes (`du`; the cache is written front to back, so this is the bytes
written so far, still counted while the file has its temporary name), md0 read and write MB/s from `/sys/block/md0/stat`,
the test host's CPU (% of one core) and `VmRSS`/`RssAnon`/`RssFile`, I/O pressure `some avg10`, and both cards' memory.

```
cat > $W/sampler.sh <<'EOF'
#!/bin/bash
# usage: sampler.sh <log> <cache dir>; samples every 10 s until killed
LOG=$1; CDIR=$2; HZ=$(getconf CLK_TCK); pr=0; pw=0; pc=0; pt=0
while true; do
  t=$(date +%s.%N); read -r rs ws < <(awk '{print $3, $7}' /sys/block/md0/stat)
  P=$(pgrep -n -f testhost.dll); cpu=0; mem=""
  if [ -n "$P" ] && [ -r /proc/$P/stat ]; then
    cpu=$(awk '{print $14+$15}' /proc/$P/stat)
    mem=$(grep -E '^(VmRSS|RssAnon|RssFile)' /proc/$P/status | tr -s ' \t' ' ' | tr '\n' ' ')
  fi
  if [ "$pt" != 0 ]; then
    rates=$(awk -v t=$t -v pt=$pt -v rs=$rs -v pr=$pr -v ws=$ws -v pw=$pw -v c=$cpu -v pc=$pc -v hz=$HZ \
      'BEGIN{dt=t-pt; printf "md0_read_MBps=%.1f md0_write_MBps=%.1f host_cpu_pct=%.0f", (rs-pr)*512/1e6/dt, (ws-pw)*512/1e6/dt, (c-pc)*100/hz/dt}')
    echo "$(date +%T) cache_alloc=$(du -sB1 $CDIR | cut -f1) $rates io_some_avg10=$(awk '/^some/{print $2}' /proc/pressure/io)" \
         "pid=$P $mem gpu: $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ')"
  fi
  pr=$rs; pw=$ws; pc=$cpu; pt=$t; sleep 10
done >> "$LOG"
EOF
chmod +x $W/sampler.sh
```

(`host_cpu_pct` is wrong for the first sample after the test host starts, since the previous sample had no process; ignore that one line.)

Watchdog for J2's 20-minute progress rule (write once in J0): kills the test host when the cache grows slower than 80 GB/h, meaning less than
6.67 GB of allocated cache in any trailing 5 minutes from minute 5 on, or when the partial cache is still being written at minute 20 (at
80 GB/h the 23.8 GiB cache takes about 19 minutes). It exits once the finished cache file is in place.

```
cat > $W/watchdog.sh <<'EOF'
#!/bin/bash
# usage: watchdog.sh <cache dir>
CDIR=$1; start=$(date +%s); hist=()
while true; do
  sleep 60; el=$(( $(date +%s) - start ))
  tmp=$(ls $CDIR/*.tmp 2>/dev/null | head -1)
  if [ -z "$tmp" ] && ls $CDIR/*.gguf >/dev/null 2>&1; then echo "$(date +%T) cache finished by ${el}s"; exit 0; fi
  size=$(du -sB1 $CDIR | cut -f1); hist+=($size); n=${#hist[@]}
  echo "$(date +%T) ${el}s cache_alloc=$size"
  if [ $n -gt 5 ] && [ $(( size - hist[n-6] )) -lt 6670000000 ]; then
    echo "$(date +%T) KILL: cache grew $(( size - hist[n-6] )) bytes in the last 5 min (under 80 GB/h)"; pkill -f "testhost.dll.*$W/build-engine"; exit 1
  fi
  if [ $el -ge 1200 ] && [ -n "$tmp" ]; then echo "$(date +%T) KILL: partial cache still being written at 20 min"; pkill -f "testhost.dll.*$W/build-engine"; exit 1; fi
done
EOF
chmod +x $W/watchdog.sh
```

## J0 Build at the PR head (no GPU work; budget 30 min)

```
export W=/mnt/model-storage/scratch/quant-io && mkdir -p $W/cache $W/logs && df -h / /mnt/model-storage \
 && cd <repo worktree on the box> && git fetch origin && git checkout 52cea43cf59e38a94bd5e6ce676009aaa54b0b7d && git rev-parse HEAD | tee $W/logs/j0-sha.log \
 && for c in awk du pgrep pkill fincore systemd-run /usr/bin/time; do command -v $c >/dev/null && echo "have $c" || echo "MISSING $c"; done \
 && timeout 1500 dotnet build tests/HartsyInference.Engine.Tests -c Release -f net10.0 -o $W/build-engine 2>&1 | tail -3
```

Then write `$W/sampler.sh` and `$W/watchdog.sh` (blocks above). If `awk`, `du`, `pgrep`, `pkill` or `/usr/bin/time` is missing, stop and
report (no install); a missing `fincore` only loses the cold-cache evidence (say so in J1 and J2). The watchdog kills only a test host whose
command line names `$W/build-engine` (`W` is exported by the prelude, which the watchdog inherits); during J2, check once with
`pgrep -af "testhost.dll.*$W/build-engine"` that the pattern finds the test host, and if it does not, report that and watch the 20-minute rule
by hand from `j2-watchdog.log`. Report: `j0-sha.log`, the tool lines, the build tail, `df -h`.

## J1 Raw sequential read of one cold shard (no GPU; budget 5 min)

Drops the shard's clean pages first without root (`dd iflag=nocache count=0` asks the kernel to drop the file's cache) and shows the shard's
resident pages before and after with `fincore` (util-linux; if it is not on the box, say so and report the drop step's exit code instead), so
the read is cold by measurement, not by assumption.

```
export W=/mnt/model-storage/scratch/quant-io R=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base S=$R/intent/model-00002-of-00014.safetensors \
 && df -h / /mnt/model-storage && ls -la $S \
 && dd if=$S iflag=nocache count=0 status=none && (fincore $S || echo "no fincore") \
 && timeout 120 dd if=$S of=/dev/null bs=16M status=progress 2>&1 | tee $W/logs/j1-dd.log \
 && (fincore $S || true)
```

Report: the `fincore` lines before (expect RES 0) and after, and the `dd` summary line (bytes, seconds, MB/s). Expect about 288 MB/s, as the
manager measured.

## J2 Intent load writing a Q6_K cache with the new converter, split 4090 + 3060 (budget 60 min, 20-minute progress rule)

Same shape as J1 of `duo-intent-fit-gpu-jobs.md`, with the cache in `$W/cache` (which must not hold an Intent cache yet: the conversion is what is
measured), the 4090 as `cuda:1`, `MemoryMax=52G`, every Intent shard dropped from the page cache first, and the watchdog. The first part converts
the 64 layers' projections to Q6_K (the head stays BF16), then the test maps the cache, splits 45 layers on the 4090 and 19 on the 3060, preloads,
and runs one forward and one decode step.

```
<prelude> && test ! -e $W/cache/intent-q6_k.gguf \
 && for f in $R/intent/model-*-of-00014.safetensors; do dd if=$f iflag=nocache count=0 status=none; done && (fincore $R/intent/model-*-of-00014.safetensors || true) \
 && ($W/sampler.sh $W/logs/j2-sample.log $W/cache & echo $! > $W/logs/sampler.pid) \
 && ($W/watchdog.sh $W/cache > $W/logs/j2-watchdog.log 2>&1 & echo $! > $W/logs/watchdog.pid) \
 && DUO_INTENT_DIR=$R/intent DUO_INTENT_ADAPTER_DIR=$R/intent_adapter DUO_INTENT_DEVICES="cuda:1+cuda:0" DUO_INTENT_QUANT=q6_k DUO_INTENT_HEAD=native \
    DUO_INTENT_CACHE=$W/cache/intent-q6_k.gguf DUO_INTENT_SPLIT="45,19" DUO_INTENT_MAX_TOKENS=4096 \
    systemd-run --user --scope -p MemoryMax=52G -p MemorySwapMax=0 \
    /usr/bin/time -v timeout 3600 dotnet test $W/build-engine/HartsyInference.Engine.Tests.dll \
      --filter "FullyQualifiedName~DuoIntentFitRealWeightsTests.Load_ReportsPlacementMemoryAndTime" --logger "console;verbosity=detailed" \
    2>&1 | tee $W/logs/j2.log; kill $(cat $W/logs/sampler.pid) $(cat $W/logs/watchdog.pid) 2>/dev/null; cat $W/logs/j2-watchdog.log; ls -la $W/cache; du -sh $W/cache
```

(`systemd-run --scope` runs the command as a child of the calling shell, so the `DUO_INTENT_*` assignments reach the test host; if the session's
cap mechanism does not pass the environment, export them first.)

Acceptance (set before the run): the cache's allocated size grows at least 80 GB/h (the watchdog's floor; about 22 MB/s of cache). Expected from
the change, not measured: md0 reads near 150 to 250 MB/s while converting, so the 66.7 GB of shards in about 5 to 8 minutes, and the cache written
in about the same time, unless conversion CPU is the limit (then `host_cpu_pct` sits near 1,600).

Report:
- From `j2.log`: the `[Qwen3-VL]` lines (`... weights convert`, `Writing the quant cache`, `Wrote the quant cache (N MB)`, `Re-quantization:`),
  the `[DuoIntentFit]` lines (open seconds, split, per-device MiB, host memory), pass/fail.
- From `j2-sample.log`, over the conversion (from the first sample with a test host until the cache's final `.gguf` appears): its duration, md0
  read MB/s mean and max, md0 write MB/s mean, `host_cpu_pct` mean and max, `io_some_avg10` max, the peak `RssAnon`. Paste the first 10 and the
  last 5 lines of that stretch.
- `j2-watchdog.log` (each minute's size, and whether it finished or killed), the `fincore` lines before the run, `time -v` wall time and maximum
  resident set size, and the cache size.

Memory bound to compare with the peak `RssAnon` (computed from the code and the Intent's `config.json`, hidden 5120, intermediate 25600; not
measured): at most 4 tensors in flight (`ParallelProduceAhead` on 16 threads). The largest converted tensor with the head native is an MLP
projection, 25600 x 5120 = 131,072,000 values: a 250 MiB owned BF16 copy, a 500 MiB F32 intermediate and the 103 MiB Q6_K result. So the
conversion holds at most about 4 x 0.85 = 3.3 GiB of anonymous memory, of which the owned copies are at most 1 GiB. It does not rely on the page
cache keeping anything: under `MemoryMax=52G` the kernel may drop the shards' cached pages at any time without slowing the conversion. (With
`DUO_INTENT_HEAD=q6_k` the head, 151936 x 5120, would also convert: 1.45 GiB BF16 copy, 2.9 GiB F32.)

## Not in these jobs

- The Intent's generation and the quant comparison (J2 to J4 of `duo-intent-fit-gpu-jobs.md`); they reuse the cache this J2 writes if the
  manager points them at `$W/cache`.
- Loads of weights that are not converted (borrowed as stored, such as the Intent's BF16 embedding and head). `MappedUploadStaging` reads a
  registered mapped tensor by `pread` before its upload; whether every device upload goes through it was not checked, so if J2's
  `[DuoIntentFit]` open time stays long after the cache is written, the borrowed uploads are the next suspect.
