# G2r: G2's exact command on main 29eed06c7 (PR #1672), distilled 4 steps, run-g2, 320x384, window 51, stand-in face, 4090 only

Build: CLI at 29eed06c7 (worktree duo-g2r-29eed06), build exit 0. Command as G2 (rel-d-mal, out/g2r), --set KN as before.

## Result
- exit 0; 340 frames written; wall 13:46.84 (G2 was 24:15.56). About 43% less wall time.
- Max RSS 56,639,456 kB (about 54 GiB, at the 54G cap; no OOM).
- GPU peak on the 4090 (index 1): 18,937 MiB from the nvidia-smi CSV at 2 s sampling (g2r-gpu.csv).
- Plan line: "Memory plan at 320x384: history 6.19 GB, denoise peak 8.41 GB, decode peak 17.01 GB with the decoder weights placed (9.69 GB) or 7.45 GB uploading them per operation".
- Decoder placements: 1 placed (34,053 ms, the first decode), then 19 "weights kept resident" decodes. So the decoder stays resident after the first placement, as PR #1672 intends.
- Timing lines (new): "Block N: 4 denoise steps in X ms, commit Y ms". Block 0: 18,764 ms, commit 4,693 ms; block 2: 19,091 ms, commit 4,763 ms; block 18: 19,053 ms, commit 4,776 ms. 20 block lines.
- Denoise lines: 79 logged. Only one is slow: [9/80] at 45,379 ms (G2 had 18 slow block-start steps of about 45 s). But the Block 2 line, which covers the same steps, reports 19,091 ms. The denoise-line timing is buffered and does not agree with the Block lines, so I can't say which is right here. Use the Block lines for per-block timing.

## Frames against G2
- Byte compare: all 340 frames differ at the byte level (340 of 340). So the byte test does not show "only at tile seams".
- PSNR (average, G2 vs G2r): chunk 2 (frame 43) 74.6 dB; chunk 7 (frame 128) 71.1 dB; chunk 12 (frame 213) 71.9 dB; chunk 14 (frame 247) 74.2 dB; chunk 17 (frame 298) 71.3 dB; chunk 19 (frame 332) 72.9 dB.
- Reading: these are near-identical pictures (about 71-75 dB), not visible changes. This does not measure where the differences are, so the tile-seam claim is not tested here.

## Caveats
- The byte differences are everywhere, including frame 1, so they are not limited to chunk seams. Whether that comes from PR #1667 or from the new decoder path is not settled by this run.
- Stand-in face; Intent rows are the run folder's random draws.
