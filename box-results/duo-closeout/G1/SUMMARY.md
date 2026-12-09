# G1 OFF arm (page cache off, `--set vram.dropResidentFilePages=false`): FAILED with out-of-memory

Command: G1's exact command, build 29eed06c7, 2 steps, window 51, both cards (CUDA_VISIBLE_DEVICES=1,0), Intent Q4_K split 40,24, max 6 chunks. Gate: gate.sh both + ComfyUI queue empty (the technical gate; no typed "GPU free").

## Result
- exit 1 after 8:30.48 wall; max RSS 37,182,280 kB (about 35 GiB).
- Completed: chunk 0 (denoise 19,434 ms), chunk 1 (17,911 ms), chunk 2 (191,829 ms). "chunks done 3" at +513 s.
- Failure: "[ERR] video generation failed: OutOfVramException: Out of VRAM: the driver refused a 500 MB allocation; 508 MB of 24082 MB was free." The OOM is at the Intent's Qwen3-VL forward (Qwen3VlDuoIntentForward.Forward, from DuoIntentStream.Next). The log shows OOM on async first attempt (requested 500 MB, free 28.4 MB) and after the sync and pool-trim retry (free 508.4 MB). It happened after chunk 2 finished, so during chunk 3.
- Not a measurement: the page-cache A/B is incomplete for this arm.

## Memory plan lines (all of them, in log order)
- "Recogniser (whisper) placed: 0.29 GB on CUDA (NVIDIA GeForce RTX 4090, SM 8.9) (cuda:0, the Realization's device)."
- "Layer split: CUDA (RTX 4090)[0,40) + CUDA (RTX 3060)[40,64), about 293 MiB per layer with its KV."
- "[preload] stage 0 [0,40) kept=400 on its device." and "[preload] stage 1 [40,64) kept=242 on its device."
- "Intent open in 94.0 s."
- "Memory plan with the Intent's weights loaded: Realization on CUDA (RTX 4090): needs 8.36 GB (history 6.10 GB), 10.63 GB available; recogniser 0.29 GB; Intent CUDA (RTX 4090) 14.89 GB, CUDA (RTX 3060) ..."
- "Memory plan: Realization on CUDA (RTX 4090): needs 8.36 GB (history 6.10 GB), 9.22 GB available; recogniser 0.29 GB; Intent CUDA (RTX 4090) 14.89 GB, ..."
- "Realization memory plan: history 6.10 GB, denoise peak 8.36 GB, decode peak 16.92 GB with the decoder weights placed (9.69 GB) or 7.36 GB uploading them per operation (decode scratch 0.86 GB, headroom 0.27 GB)."
- "Realization 320x384, 2 steps, 2127 history rows."

## Intent placement
- The Intent (Qwen3-VL, Q4_K, 16,740 MB cache mapped) is split 40,24: 4090 layers [0,40), 3060 layers [40,64). Its forward is the site of the OOM.

## Residency and memory (bounds.sh, g1-off-bounds.txt)
- chunks done 1 at +226 s: md0 45,873 MiB since the last boundary; DiT resident 0.0%; Intent cache resident 0.0%; MemFree 0.42 GiB; Cached 42.36 GiB.
- chunks done 2 at +292 s: md0 10,192 MiB; DiT 0.0%; Intent 0.0%; MemFree 0.50 GiB; Cached 42.22 GiB.
- chunks done 3 at +513 s: md0 43,240 MiB; DiT 0.0%; Intent 0.0%; MemFree 17.01 GiB; Cached 41.80 GiB.
- Per-card GPU memory per chunk: NOT captured. The sampler's gpu_mib column is empty for this arm, and no nvidia-smi CSV was run for G1 OFF. The 4090 memory is not known per chunk from this run. The G1 window-34 pair (queued) records it with an nvidia-smi CSV.

## Chunk timings (chunks.tsv, g1-off-chunks.tsv)
- chunk 0: wait 20,494 ms; intent 804; denoise 19,434; decode 7.
- chunk 1: wait 65,483 ms; intent 765; denoise 17,911; decode 46,752.
- chunk 2: wait 217,302 ms; intent 768; denoise 191,829; decode 24,597.
- The large denoise at chunk 2 coincides with the page-cache thrash (md0 reads of 43 GB and 45 GB between boundaries, DiT 0% resident).

## Caveats
- The OOM happened in the Intent forward, after the Realization's three chunks, while the page cache was in its OFF state. I have not decided whether the Intent or the Realization pushed the 4090 over.
- Recommended next step (manager's instruction, see the window-34 pair): rerun the OFF and ON arms at --window-frames 34 with the per-card nvidia-smi CSV.
