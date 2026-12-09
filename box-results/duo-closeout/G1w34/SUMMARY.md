# G1 window-34 pair (page cache OFF then ON) and G4 at window 34

Command: G1's command with `--window-frames 34` (one block less history), build 29eed06c7, 2 steps, 320x384, both cards (CUDA_VISIBLE_DEVICES=1,0), Intent Q4_K split 40,24, max 6 chunks. Gate: gate.sh both + ComfyUI queue empty. The window-51 G1 arms (OFF and ON) both ran out of memory (see ../G1/SUMMARY.md); the window-34 pair is the manager's fallback.

## Results
- **G1 window 34, OFF** (`--set vram.dropResidentFilePages=false`): exit 0, wall 18:42 (03:19:44 to 03:38:26).
- **G1 window 34, ON** (default): exit 0, wall 11:36 (03:38:26 to 03:50:02).
- **G4 at window 34**: FAILED. Killed by the systemd cgroup OOM killer (`duo-g4.scope: killed by the OOM killer`, MemoryMax=58G, at 04:12:38). It was 5 min into the run, during the Intent load and Realization. The log has `exit 143` (SIGTERM from the kill) and no chunk lines. Per the manager's rule, the Duo both-card jobs stop here; G4 is not retried.

## Calibration (4090 used memory, nvidia-smi 1 s, from the ON run)
The OFF run was started before the timestamp logging change, so its log has no timestamps and its CSV is at a coarser interval. The table below is the ON run only. It gives 4090 memory at each chunk's log line, which is the END of each chunk (after decode and speak), not the end of its Realization phase. The Intent forward is not logged per call, so no per-forward numbers are given.

| chunk | log line (local) | 4090 used at line | 4090 peak in the chunk's ~50 s | denoise ms |
|---|---|---|---|---|
| 0 | 03:45:27 | 19,289 MiB | 19,289 | 20,460 |
| 1 | 03:46:30 | 21,447 | 21,880 | 18,975 |
| 2 | 03:47:14 | 22,012 | 22,055 | 19,677 |
| 3 | 03:47:58 | 21,532 | 22,268 | 18,974 |
| 4 | 03:48:41 | 21,788 | 22,204 | 18,965 |
| 5 | 03:49:25 | 21,925 | 22,044 | 19,012 |

- 4090 peak over the whole ON run: 22,268 MiB (03:47:15). 3060 peak: 9,964 MiB.
- Total 4090 capacity: 24,564 MiB.

## Plan and placement lines (all of them, ON run)
[INF] [DuoConversation] Recogniser (whisper) placed: 0.29 GB on CUDA (NVIDIA GeForce RTX 4090, SM 8.9) (cuda:0, the Realization's device).
[INF] [Qwen3-VL] Layer split: CUDA (NVIDIA GeForce RTX 4090, SM 8.9)[0,40) + CUDA (NVIDIA GeForce RTX 3060, SM 8.6)[40,64), about 293 MiB per layer with its KV.
[INF] [preload] stage 0 [0,40) kept=400 on its device.
[INF] [preload] stage 0: advised away 10462.5 MiB of host file pages (of 10462.5 MiB mapped) under weights resident on the device and split originals of fused layers.
[INF] [preload] stage 1 [40,64) kept=242 on its device.
[INF] [preload] stage 1: advised away 7758.8 MiB of host file pages (of 7758.8 MiB mapped) under weights resident on the device and split originals of fused layers.
[INF] [DuoConversation] Intent open in 96.1 s.
[INF] [DuoConversation] Memory plan with the Intent's weights loaded: Realization on CUDA (NVIDIA GeForce RTX 4090, SM 8.9): needs 6.40 GB (history 4.21 GB), 10.64 GB available; recogniser 0.29 GB; Intent CUDA (NVIDIA GeForce RTX 4090, SM 8.9) 12.68 GB, CUDA (
[INF] [DuoConversation] Memory plan: Realization on CUDA (NVIDIA GeForce RTX 4090, SM 8.9): needs 6.40 GB (history 4.21 GB), 9.23 GB available; recogniser 0.29 GB; Intent CUDA (NVIDIA GeForce RTX 4090, SM 8.9) 14.89 GB, CUDA (NVIDIA GeForce RTX 3060, SM 8.6) 9
[INF] [DuoConversation] Realization 320x384, 2 steps, 1469 history rows.

## Plan lines (OFF run)
[INF] [DuoConversation] Recogniser (whisper) placed: 0.29 GB on CUDA (NVIDIA GeForce RTX 4090, SM 8.9) (cuda:0, the Realization's device).
[INF] [Qwen3-VL] Layer split: CUDA (NVIDIA GeForce RTX 4090, SM 8.9)[0,40) + CUDA (NVIDIA GeForce RTX 3060, SM 8.6)[40,64), about 293 MiB per layer with its KV.
[INF] [preload] stage 0 [0,40) kept=400 on its device.
[INF] [preload] stage 1 [40,64) kept=242 on its device.
[INF] [DuoConversation] Intent open in 84.6 s.
[INF] [DuoConversation] Memory plan with the Intent's weights loaded: Realization on CUDA (NVIDIA GeForce RTX 4090, SM 8.9): needs 6.40 GB (history 4.21 GB), 10.65 GB available; recogniser 0.29 GB; Intent CUDA (NVIDIA GeForce RTX 4090, SM 8.9) 12.68 GB, CUDA (
[INF] [DuoConversation] Memory plan: Realization on CUDA (NVIDIA GeForce RTX 4090, SM 8.9): needs 6.40 GB (history 4.21 GB), 9.24 GB available; recogniser 0.29 GB; Intent CUDA (NVIDIA GeForce RTX 4090, SM 8.9) 14.89 GB, CUDA (NVIDIA GeForce RTX 3060, SM 8.6) 9

## Chunk timings (ON)
chunk 0: wait     21425 ms (30.2x) intent 791 denoise 20460 decode 8 | <wait>
chunk 1: wait     63054 ms (89.0x) intent 763 denoise 18975 decode 43263 | 
chunk 2: wait     44092 ms (62.2x) intent 772 denoise 19677 decode 23547 | 
chunk 3: wait     43614 ms (61.6x) intent 764 denoise 18974 decode 23784 | 
chunk 4: speak    43682 ms (61.7x) intent 868 denoise 18965 decode 23739 | 
chunk 5: speak    43823 ms (61.9x) intent 1011 denoise 19012 decode 23705 | 

## Chunk timings (OFF)
chunk 0: wait     70736 ms (99.9x) intent 808 denoise 69761 decode 8 | <wait>
chunk 1: wait     85492 ms (120.7x) intent 770 denoise 18867 decode 65795 | 
chunk 2: wait    145536 ms (205.5x) intent 778 denoise 120355 decode 24310 | 
chunk 3: wait    145845 ms (205.9x) intent 769 denoise 119587 decode 25395 | 
chunk 4: speak   136487 ms (192.7x) intent 866 denoise 111990 decode 23513 | 
chunk 5: speak   149741 ms (211.4x) intent 1009 denoise 89989 decode 58623 | 

## Not claimed
- The 4090 memory at the end of each chunk's Realization phase and at each Intent forward is not measured here. Only chunk-line times are given, and the OFF run has no timestamps to align.
- G4 at window 34 produced no chunk output; no G4 clip exists.
