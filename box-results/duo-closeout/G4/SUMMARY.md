# G4 demo: distilled merged-on-disk route, window 34, 20 chunks, split 40,24, whisper:base

Build: duo-g2r-29eed06 CLI (main 29eed06c7). Command: merged distilled realization (rel4-dm, realization/merged), 4 steps, window 34, page-cache on, stand-in portrait, both cards, 1 s nvidia-smi, 58G scope cap.

## Result
- Exit 0; 20 chunks; wall 1:33:39 (5,619 s); clip video.mp4 340 frames at 24 fps (14.2 s), with audio.
- Heard: "Hello there. Please turn the lights on in the kitchen."
- Max RSS 32,846,788 kB (32.8 GB).
- Peaks (1 s nvidia-smi): 4090 22,365 MiB, 3060 9,964 MiB.

## Timing
- Mean seconds per chunk: wall 266.8 s (chunks.tsv wall_ms over 20 chunks; total 5,335.7 s of chunk wall).
- Mean denoise per chunk: 212.6 s.
- Per-chunk values are in chunks.tsv.

## Mosaic
- mosaic-g4-middle-frames.png: the middle frame of chunks 2, 7, 12, 14, 17, 19, labelled.
- Frame mapping: 340 frames over 20 chunks = 17 frames per chunk, so the middle of chunk k is 1-based frame 17k+9 (43, 128, 213, 247, 298, 332). This is an assumption from the frame count, not a logged boundary.

## Refusals (same build, recorded here for the record)
- Window-51 refusal check (main 296a53e42): refused at the first Intent forward, not at open. Needs about 1.60 GB for the forward; 10.63 GB available.
- G4q (296a53e42, split 36,28, qwen3-asr, max-intent 2048, 8 chunks): refused at the same check, 7.99 GB available with the recogniser holding 4.09 GB. Not retried.

## Not checked
- Quality of the clip beyond the mosaic and the word check; no parity claim.
