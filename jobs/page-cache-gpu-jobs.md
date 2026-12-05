# Page-cache jobs: the Intent's quant-cache pages against the streamed int8 DiT (PR #1647)

Read with `git fetch origin page-cache-jobs && git show origin/page-cache-jobs:jobs/page-cache-gpu-jobs.md`.

## Question

The Duo conversation with the Q4_K Intent (40 + 24 layers, packed) and the int8 Realization DiT streaming from the host re-reads the DiT from
`md0` on every forward (about 238 s per chunk). The Intent's GGUF cache (16.7 GB) stays 100% resident and mapped after its layers are on the
cards. PR #1647 advises those pages away once each stage is resident (`madvise(MADV_DONTNEED)` on the process's view, then
`posix_fadvise(POSIX_FADV_DONTNEED)` on the file; Linux only; the mapping stays valid). It covers the resident weights, the split q/k/v and
gate/up originals that fused copies replace, and the BF16 head that the Intent borrows from its safetensors shards. It is behind `vram.dropResidentFilePages` (unset = on for this route). Two arms of the same build and the same command:

- **OFF**: `vram.dropResidentFilePages=false`, which is the old behaviour.
- **ON**: the setting left unset, so the default applies (on).

**Expectation, fixed before the run.** In ON, the Intent cache's mincore residency falls from about 100% toward 0 within a minute after the
`[preload] stage N: advised away ...` lines. The int8 DiT shards' residency then rises toward 100% across chunks, `md0` reads during the denoise of
chunks 2 to 4 fall well below OFF's (about 22.8 GB per forward), and the per-chunk denoise time falls. OFF repeats the failing run: Intent
residency stays near 100%, DiT residency stays near 40%, and `md0` reads stay about 22.8 GB per forward. Agreement on the chunks' decisions or
pictures is **not** a criterion here. Report them if they differ; the change is not meant to move numerics.

## Build (once)

- Engine: PR #1647 head `a9138b786581d74e912e98c0f7020dd0eba5023a`.
- Check it out by that SHA in the box's engine worktree: `git fetch origin fix/intent-resident-file-pages`, then
  `git checkout --detach a9138b786581d74e912e98c0f7020dd0eba5023a`. Do not build any other head. Record `git rev-parse HEAD` in the results.
- Build the CLI into `/mnt/model-storage/scratch/page-cache/cli`:
  `dotnet publish src/HartsyInference.Cli -c Release -f net10.0 -o /mnt/model-storage/scratch/page-cache/cli`. PTX is not touched by this PR.
- No installs, no downloads. Every input below is already on the box.
- **Step 0, CPU preflight on the box (the first Linux run of the new advice).** Run these in the checkout with
  `CUDA_VISIBLE_DEVICES=-1 TMPDIR=/mnt/model-storage/scratch/page-cache/tmp` (create the folder first). This keeps nothing on `/`. It also
  matters because `/tmp` may be tmpfs, where fadvise does nothing and the tests would pass without a real drop.
  - `dotnet test tests/HartsyInference.Core.Tests --filter FullyQualifiedName~MappedFilePagesTests`
  - `dotnet test tests/HartsyInference.LLM.Tests --filter "FullyQualifiedName~StagedPreload_|FullyQualifiedName~Logits_AreUnchangedAfter"`

  All six tests must pass (3 + 3). Before running, confirm that `/mnt/model-storage/scratch/page-cache/tmp` is not tmpfs (`df -T`). On Linux, `Drop_KeepsTheMappingReadable` checks the real `madvise` and `posix_fadvise` and the re-fault. If any
  test fails, or a restore needs the network, stop and report; run no GPU arm.
- Before the first run, confirm both of these exist and name their sizes: `/mnt/model-storage/scratch/quant-io/cache/intent-q4_k.gguf` and
  `whisper:base` under the models root (`audio/stt/openai--whisper-base`). If either is missing, stop and report it. The CLI fetches
  missing weights, so it must not run without them.

## Inputs

- **Release:** `/mnt/model-storage/scratch/duo-live/rel-int8`. `-m` must be the same release id the failing run used (`duo-v1-2-causal`
  if that run used the default). Record it.
- **Script folder and command: default to the failing run's own.** Use the script folder and exact command line of the failing int8 run (j6).
  Change only `-o` and add `--max-chunks 4` if it differs. Record both.
- **Fallback, only if that run's folder is gone:** build `/mnt/model-storage/scratch/page-cache/script/`.
  - Copy `tests/HartsyInference.Engine.Tests/Fixtures/Duo/user_speech_16k.wav` from the checkout into it.
  - Copy into it the portrait PNG or JPEG the failing run used. The CLI refuses a run without a portrait.
  - Write `script.json` as `{"description": "A friendly assistant.", "portrait": "<portrait file name>", "turns": [{"at": 0.5, "wav": "user_speech_16k.wav"}]}`.
- **Devices:** `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0`. As the failing run had it, that makes ordinal 0 the 4090 and
  ordinal 1 the 3060. Confirm the order with `nvidia-smi -L` and the CLI's device lines.
- **Command (one arm), the fallback form.** `--gpu 0`, `--intent-devices cuda:1` and `-m` are this file's reading of the failing run.
  That run's own values win.

```
/mnt/model-storage/scratch/page-cache/cli/HartsyInference.Cli duo /mnt/model-storage/scratch/page-cache/script \
  -m <release id> --model-path /mnt/model-storage/scratch/duo-live/rel-int8 -b cuda --gpu 0 \
  --width 320 --height 384 --window-frames 51 \
  --intent-quant q4_k --intent-quant-cache /mnt/model-storage/scratch/quant-io/cache/intent-q4_k.gguf \
  --intent-devices cuda:1 --intent-split 40,24 --speech-model whisper:base --max-chunks 4 \
  -o /mnt/model-storage/scratch/page-cache/out-<arm>
```

(If the failing run passed other flags, add them to both arms and record them.)

## Setting the arm (the `duo` command has no `--set`)

The engine reads settings only from `$HOME/.config/hartsyinference/settings.json`. Give each arm its own HOME, so the shared settings file and
Swarm are untouched:

- `mkdir -p /mnt/model-storage/scratch/page-cache/home-<arm>/.config/hartsyinference`
- Copy the real `~/.config/hartsyinference/settings.json` into it. It carries `paths.modelsRoot`, which `whisper:base` needs. If there is
  no such file, write `{"settings": {"paths.modelsRoot": "<the models root the failing run used>"}}`.
- **OFF:** add `"vram.dropResidentFilePages": false` to its `settings` object.
- **ON:** leave the key out.
- Check with `HOME=/mnt/model-storage/scratch/page-cache/home-<arm> /mnt/model-storage/scratch/page-cache/cli/HartsyInference.Cli settings get vram.dropResidentFilePages`.
  OFF must print `false`. ON must print `-`, which is how an unset setting prints.
- Set HOME only for the CLI, inside the scope (see Launch).
- **The arm is valid only if the log agrees.**
  - **Both arms:** the log shows `Mapped the quant cache` and **no** `Writing the quant cache` or `rebuilding it`. A rebuild leaves dirty pages
    that cannot be advised away, while the log would still report the full MiB. If an arm rebuilt the cache, discard it, let the cache settle
    (`sync`), and rerun the arm.
  - **OFF:** no `[preload] stage N: advised away` line.
  - **ON:** one `advised away` line for each stage whose `kept=` is above 0. A stage whose free memory is at or below its reserve prints
    `kept=0` and no advice line. Each line must show non-zero MiB.
  - **ON, the totals:** sum the `of Y MiB mapped` figures over the stages. With every layer resident, the sum should be about the cache file's
    size (all projections: resident ones plus the split originals) plus the BF16 head from the safetensors shards (151,681 x 5,120 x 2 B =
    1,481 MiB). That is 16,740 + 1,481 MiB, about 18,200 MiB, slightly less for the GGUF header. Report the sum, and the `advised away` sum
    beside it. A sum well below that means some weights stayed mapped: name the stages and their `kept=` counts.
  - **ON, abort rule:** if ON's lines are missing or read `advised away 0.0 MiB`, stop ON at once (`systemctl --user stop pc-on.scope`) and
    report the lines, together with any `[mmap] madvise` or `[mmap] posix_fadvise` warning (it names the call and its errno). The kernel
    refused the advice, and the rest of the arm would not test the fix.

## Box rules

- **Gate (a), in the same command as the launch.** Run `nvidia-smi --query-gpu=index,memory.used --format=csv` and
  `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`. Launch only when both are true:
  - Each card's memory used is under 1,500 MiB, where a live Swarm process may hold up to 1,500 MiB and rustdesk up to 1,024 MiB.
  - No other compute process holds memory on either card.

  Wait for an explicit "GPU free" from the box owner before the first arm.
- **Disk:** `df -h /` in the same command as the launch. Every output, log and sample goes under `/mnt/model-storage/scratch/page-cache`,
  and nothing goes on `/`.
- **Launch:**
  `systemd-run --user --scope --unit=pc-<arm> -p MemoryMax=60G timeout 2700 /usr/bin/time -v env HOME=/mnt/model-storage/scratch/page-cache/home-<arm> DOTNET_NOLOGO=1 DOTNET_CLI_TELEMETRY_OPTOUT=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,0 <command> > <log> 2>&1`.
  - MemoryMax is 60G for both arms. The cap is not the variable here: the failing run's reclaim was global (kswapd) with the host full.
  - The hard timeout is 45 min per arm.
- **Stop:** `systemctl --user stop pc-<arm>.scope`. Never kill the shell.
- **Between arms:** confirm the previous scope is gone (`systemctl --user is-active pc-<arm>.scope` prints inactive) and that no process
  still maps the Intent cache (`grep -l intent-q4_k /proc/[0-9]*/maps`). A leftover mapping keeps the pages resident.
- **Order:** run OFF first, then ON. Then repeat both (OFF2, ON2) if the first pair finished within its time budget.
- **Start each arm from the same cache state.** Before each arm, advise every file's pages away and record its residency (no root needed;
  a page another process maps stays). Use the `fadvise` helper below on three sets of files:
  - the Intent cache;
  - the Intent's safetensors shards, `rel-int8/intent/*.safetensors` (the BF16 head, the embedding source and the vision tower);
  - every int8 DiT shard under `rel-int8/realization/merged/*.safetensors`.
- **Watchdog:** if no new log line appears for 15 min, stop the scope and report.

## Sampling (every 5 s, from the launch until the scope exits)

Write one CSV per arm (`samples-<arm>.csv`):

- `t_s`.
- `/proc/meminfo`: `MemFree`, `Cached`, `Mapped`, `Active(file)`, `Inactive(file)`.
- The scope's `memory.stat`: `anon`, `file`, `file_mapped`, `active_file`, `inactive_file`, `workingset_refault_file`, `pgsteal_kswapd`,
  `pgsteal_direct`. Find the cgroup with `systemctl --user show -p ControlGroup pc-<arm>.scope`, under `/sys/fs/cgroup`.
- `md0` sectors read, field 3 of `/sys/block/md0/stat`; report it as bytes ×512.
- mincore residency, in percent and MiB:
  - of the Intent cache `intent-q4_k.gguf`;
  - of the Intent's safetensors shards, summed;
  - of the int8 DiT shards, summed and per shard.

For residency, use `fincore --bytes --noheadings <files>` if `command -v fincore` finds it. If not, use the python3 helper below (ctypes
`mmap` + `mincore`, standard library only). If neither exists, report that and record `/proc/meminfo` only. Do not install anything.

```python
# /mnt/model-storage/scratch/page-cache/resid.py  usage: python3 -I resid.py FILE...   (prints path, resident_bytes, size)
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
        pages = (size + page - 1) // page
        vec = ctypes.create_string_buffer(pages)
        libc.mincore(addr, size, vec)
        resident = sum(b & 1 for b in vec.raw) * page
        libc.munmap(addr, size)
    finally:
        os.close(fd)
    print(f"{path},{min(resident, size)},{size}")
```

```python
# /mnt/model-storage/scratch/page-cache/fadvise.py  usage: python3 -I fadvise.py FILE...   (drops unmapped cached pages; no root)
import os, sys
for path in sys.argv[1:]:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)
```

## Report, per arm

- The engine SHA, the `-m` id, the exact command and the HOME settings file.
- From `/usr/bin/time -v`: wall time, max RSS and exit status.
- **Log lines:**
  - every `[preload] stage N ... kept=` and `[preload] stage N: advised away X MiB ...` line;
  - the `Mapped the quant cache` line, and any `[mmap]` warning;
  - the Intent open time;
  - the plan or memory lines;
  - the per-chunk lines, with each chunk's denoise time and its decision or text.
- **Per chunk:** the denoise time, the Intent's time (its decision step), and the `md0` bytes read between the chunk's start and end lines.
  Compare the Intent's per-chunk time between ON and OFF. A slower Intent in ON is the sign of re-faults.
- **Residency:**
  - The Intent cache residency (MiB and %) at four points: before launch, after the Intent open, after the first chunk, and at the end.
  - The Intent shards' residency at the same points.
  - The DiT residency at each chunk boundary.
  - **Re-fault check:** whether the Intent cache residency rises again during the denoise, in MiB per chunk. A rise means a host path still
    reads weights advised away.
  - The minimum, median and maximum of each over the denoise.
- **Memory:** `/proc/meminfo` `Mapped` and `Cached` at the same points, and the scope's `file`, `file_mapped`, `anon`,
  `workingset_refault_file` and `pgsteal_kswapd` deltas over the denoise.
- **Plots, optional:** residency and `md0` read rate against time, written under the same folder.
- **Verdict:** whether the expectation above held, compared ON against OFF. Name any arm that did not run, and why.

**Not in scope:** any change to the Realization's streamed reads, other releases, and the BF16 DiT. If the box has time after the int8
pair, the same pair on the BF16 merged release is optional. Record it separately.
