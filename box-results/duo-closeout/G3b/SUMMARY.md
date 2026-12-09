# G3b: distilled release (duo-v1-distill), 4 steps, 20 blocks, 320x384, window 51, stand-in face (pre-fix control at e5be475, 4090 only)

Run folder run-g2 (random Intent rows, Random(1234)/Random(5678)). Release rel-d-mal (BF16 merge-at-load route). Build at e5be475 (pre-fix control). Build log: logs/g3b-build.log (cli, api, client exit 0).

## Result
- exit 0; 340 video frames; audio.wav and video.mp4 written.
- Wall 24:26.88; max RSS 56,645,160 kB (about 54 GiB, at the 54G MemoryMax cap; no OOM).
- GPU peak: not sampled for this run (no nvidia-smi CSV; the sampler gpu column is empty). From the logged free-memory points, at least 16,602 MB used on the 4090 (minimum free 7,480 MB of 24,082). Treat as a lower bound.
- Log: merged 317 LoRA modules into 213 weights; AdaLN tables: 5 times.
- Memory plan: "history 4.30 GB, denoise peak 6.52 GB, decode peak 15.12 GB with the decoder weights placed (9.69 GB) or 5.56 GB uploading them per operation"; "20 blocks, 4 steps each, 1500 history rows"; "DiT 42.04 GB with reserve + run peak 15.12 GB vs 23.21 GB free: streaming".

## Denoise timing (79 logged steps; log steps 1..80, one line missing from the buffered output)
- 61 normal steps: mean 4.86 s.
- 18 slow steps at log steps 9, 13, 17, ..., 77: 45.0-46.0 s each, mean 45.7 s. These are the first step of every block from block 3 on. Total about 823 s, about 13.5 min of the 24.4 min run.
- Same pattern as G2 (18 slow steps, same timing). Block-start slowness is present in both builds, so it is not from the eviction fix.

## Frames (g3b-mosaic.png: top row chunks 2, 7, 12; bottom row chunks 14, 17, 19)
- All six chunks clean: sharp face, no hatching, no colour smear, no hair smear.
- The eye defect seen in G2 chunk 14 (g2-chunk14-eyes-zoom.png) is not visible in G3b chunk 14 at mosaic scale. Not zoomed.

## Seam check
- Not run.

## Caveats
- Stand-in face; Intent rows are the run folder's random draws; numbers measure this setup only.
- G3b is the pre-fix control (e5be475) on the distilled 4-step release. G3 is branch B (e05092b3b) on the causal 2-step release. Release, step count and build all differ between the two, so their frame difference is not attributed to any one of them here.
