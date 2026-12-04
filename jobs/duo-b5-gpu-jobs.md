# Duo v1 B5 (Intent protocol): GPU-box jobs, written 2026-12-04

Nothing here has run. Sent only through the manager to the GPU test session; the user types any approval in that session's own chat. No pods,
no downloads, no installs, nothing written outside `/mnt/model-storage/scratch/duo-b5/`. Nothing on the box is deleted.

**Why there is no Intent model job yet.** The Intent base is 66.7 GB of BF16 (14 shards). The engine's Qwen3-VL decoder
(`Qwen3VlTextDecoder`, B4) loads every tensor resident: F32 on the CPU backend (about 133 GB of heap) and BF16 on CUDA (66.7 GB of VRAM). That
fits neither the 4090 (24 GB) nor the box's 62 GiB of host RAM, so any real-weight Intent run would be killed by the OOM killer or refused. A
real-weight Intent run needs one of: (a) phase B8's quantized Intent (Q8_0 about 35 GB, split GPU and host) or a layer-streamed decoder, or
(b) an 80 GB reference pod (the plan's L5 exit, decision 4). Until then the only box job is the read-only preflight below, which tells the next
phase whether `intent/` and `intent_adapter/` are staged and intact.

Rules (every job):
- Workdir and logs under `/mnt/model-storage/scratch/duo-b5/`; nothing on `/` outside the repo; `df -h /` in the same command as the launch.
- `nvidia-smi` in the same command as the launch; start only when the cards show no other compute process and under 1,500 MiB used. J0 uses no
  GPU, but the gate still keeps it from running beside a GPU job that needs the host's disk and RAM.
- Hard time budget per job (below, enforced with `timeout`); stop past it. Progress lines go to the logs as each step finishes.
- No download of any kind: a missing file is reported, not fetched.

## J0 Preflight: is the Intent staged, and intact? (read-only, budget 40 min; sha256 of 66.8 GB dominates)

```
mkdir -p /mnt/model-storage/scratch/duo-b5 && cd /mnt/model-storage/scratch/duo-b5 && df -h / /mnt/model-storage \
 && nvidia-smi --query-gpu=index,name,memory.used --format=csv && free -g \
 && R=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base && ls -la $R $R/intent $R/intent_adapter 2>&1 | tee j0-ls.log \
 && (cd $R/intent && timeout 2400 sha256sum model-000*-of-00014.safetensors) 2>&1 | tee j0-intent-sha.log \
 && (cd $R/intent_adapter && sha256sum adapter_model.safetensors adapter_config.json tokenizer.json chat_template.jinja protocol_manifest.json) 2>&1 | tee j0-adapter-sha.log
```

If `$R/intent` or `$R/intent_adapter` is missing, stop there and report the `ls` output (no download). Also run
`find /mnt/model-storage/Models -maxdepth 4 -iname 'intent*' -path '*Duo*'` in case it is staged elsewhere, and report.

Expected sha256 (HF LFS oids at `inclusionAI/Duo-1.0-causal-base@345945e90f7a4645b0b8234f38d786ff7a7ca8f6`, read 2026-12-04):

```
6b9dfbc930e505402ae9d7e5091a9d7d656cda5f34614f01cfe70bfb0cca27cb  model-00001-of-00014.safetensors
d8bb44b4ff303fe76fe9e894022fb3dc71b15a2e716592790fe0e3c3e60478fa  model-00002-of-00014.safetensors
54f22e8b3168f8dc962fac0d313607ebf52a12b433d4cf3098a0d82d9f042940  model-00003-of-00014.safetensors
ad09c74d3c13ee29b5d0d84548fd8a3424a651564eaccd519946c296e59c557f  model-00004-of-00014.safetensors
fc993c8a0e2a5b0570f383e1a95dc3a1281d1b224b6f3ee908f4827941e1dfc2  model-00005-of-00014.safetensors
82f05620d1f718a90c362b221d6a184ff1a0f53301d706882d3df49695fa1974  model-00006-of-00014.safetensors
fb91da8cb01ff4de3eef0eab1c3e769a734b3a1aafc61734068638a0d6c86934  model-00007-of-00014.safetensors
431ca56535c8781944ce3801f5eb61c45531e853ecc5846d936ebaf4761b764f  model-00008-of-00014.safetensors
3825e3f4302f4d2f7d76aa7430d2ce0864fde6b9e540a5806bf0d8e38e4d9f47  model-00009-of-00014.safetensors
aded5a4d1d5e22dbd8b6f79266b6eb88c840411b09527c53917a1419ace22e2f  model-00010-of-00014.safetensors
3820ffe8d8d6477f6fe8d614ef3c87abb264ee39accebf43a1507b970d80946f  model-00011-of-00014.safetensors
05ad2d08ce71963121c9b03f1d9ec5d7641052f4b23c6c12b80d71065eb8e98e  model-00012-of-00014.safetensors
b64f2289871261fdd1abbd3b78bcd66011b341de3dc8eeb2ed1a473ee7c8d95c  model-00013-of-00014.safetensors
e45b6c9998c77ee5a6577f9f47bc76416c1d4d387169e50c4c9d3134ea51b13b  model-00014-of-00014.safetensors
2f7de1b18f515398f3c56c35b7472c9a15033ddd7f544822c6786bf91853d021  adapter_model.safetensors
6d1515258df08d3979739a9572ee1afd08e713286b03778b52b1d14de0b27751  adapter_config.json
08a5d3b401f178931d3c3a2e937ab8847095e407625d18806f8704f30ed474fe  tokenizer.json
3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4  chat_template.jinja
bb650b4233bb62781208bb3e59665111455a6f6ebdcc4f0390b4ebe8729c48db  protocol_manifest.json
```

Report: the three logs, `free -g`, wall time. A mismatch is reported, never repaired.

## J1 (optional, after J0 passes; CPU only, budget 20 min): the guarded adapter tests on the staged copy

Build from the B5 PR head (record the SHA), then the guarded class with the staged adapter. This repeats what ran on the Windows PC against
the PC's own copy, so it shows only that the box copy reads the same:

```
cd <repo worktree on the box> && git rev-parse HEAD && df -h / && nvidia-smi --query-gpu=index,memory.used --format=csv \
 && export DUO_INTENT_ADAPTER_DIR=/mnt/model-storage/Models/Duo/Duo-1.0-causal-base/intent_adapter CUDA_VISIBLE_DEVICES=-1 \
 && dotnet build tests/HartsyInference.ModelAssets.Tests -c Release -f net10.0 -o /mnt/model-storage/scratch/duo-b5/build-ma 2>&1 | tail -3 \
 && timeout 1200 dotnet test /mnt/model-storage/scratch/duo-b5/build-ma/HartsyInference.ModelAssets.Tests.dll \
      --filter "FullyQualifiedName~DuoIntentAdapterTests" 2>&1 | tee /mnt/model-storage/scratch/duo-b5/j1.log
```

Expected: Passed 12, Failed 0, Skipped 0. The `-o` folder keeps the build off `/`.

## Not sendable (needs a decision)

- **J2 Intent on released weights** (greedy tokens and layer-50 rows for 3 to 5 chunks of a fixed clip): blocked on B8 (quantized or
  streamed Intent) or a reference pod. The upstream side (L5) needs 1x80 GB in any case; a 4090-only engine run would be a smoke test, not
  parity.
