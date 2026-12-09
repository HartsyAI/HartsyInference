# G3: causal release (duo-v1-2-causal), 2 steps, 20 blocks, 320x384, window 51, stand-in face (branch B, e05092b3b, 4090 only)

Run folder run-g3c (20 blocks causal). Release rel-1.2-causal. Built at e05092b3b (branch B). Options and build checks: g3-options.log.

## Result
- exit 0; 340 video frames; audio.wav and video.mp4 written.
- Wall 21:16.88; max RSS 56,607,080 kB (about 54 GiB, at the 54G MemoryMax cap; no OOM).
- GPU peak: not sampled for this run (no nvidia-smi CSV was captured; the sampler gpu column is empty). From the logged free-memory points, at least 18,582 MB used on the 4090 (minimum free 5,500 MB of 24,082). Treat as a lower bound.
- Log: merged 317 LoRA modules into 213 weights; AdaLN tables: 51 times.
- Memory plan: "history 6.19 GB, denoise peak 8.41 GB, decode peak 17.01 GB with the decoder weights placed (9.69 GB) or 7.45 GB uploading them per operation"; "20 blocks, 2 steps each, 2158 history rows"; "DiT 42.04 GB with reserve + run peak 17.01 GB vs 23.21 GB free: streaming".

## Denoise timing (39 logged steps; log steps 1..40, one line missing from the buffered output, as in G2)
- 21 normal steps: mean 5.03 s.
- 18 slow steps at log steps 5, 7, 9, ..., 39: 45.3-46.2 s each, mean 45.8 s. These are the first step of every block from block 3 on. Total about 824 s, about 13.7 min of the 21.3 min run.

## Frames (g3-mosaic.png: top row chunks 2, 7, 12; bottom row chunks 14, 17, 19)
- Chunk 2: clean.
- Chunk 7: clean.
- Chunk 12: hair-edge smear on the right side and face distortion begin.
- Chunks 14, 17, 19: severe face and hair smear, mouth distorted, colour and hatching across the face.
- Compared with G3b (pre-fix control at e5be475, distilled 4-step release, run folder run-g2): G3b is clean at all six chunks. The smear appears in G3 (causal release, 2 steps, run folder run-g3c). The two runs differ in release, step count and run folder, so these frames alone do not separate the step-count explanation from a build difference.

## Seam check
- Not run. No tile-seam verdict in this summary.

## Caveats
- Stand-in face; Intent rows are the run folder's random draws; numbers measure this setup only.
- The 2-step causal release is the configuration under test; G3b uses the distilled 4-step release, so the two are not a like-for-like step-count comparison.
