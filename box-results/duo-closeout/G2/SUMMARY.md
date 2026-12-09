# G2: distilled, 4 steps, 20 blocks, 320x384, window 51, stand-in face, no Intent, no interruption (4090 only)

PIN adfb3a57d (#1666). Run folder run-g2 (random Intent rows, Random(1234)/Random(5678)). Release from rel-d-mal (BF16 merge-at-load route).

## Result
- exit 0; 340 video frames; video.mp4 14.17 s; audio.wav written.
- Wall 24:15.56; max RSS 57,332,232 kB (about 54.7 GiB, at the 54G MemoryMax cap; no OOM); GPU peak 18,935 MiB on the 4090.
- Log: merged 317 LoRA modules into 213 weights; AdaLN tables: 5 times; reference 768x1024 fitted to 320x384, 120 rows, 2932 ms; "20 blocks, 4 steps each, 2158 history rows".
- Memory plan: history 6.19 GB, denoise peak 8.41 GB, decode peak 17.01 GB (decoder weights placed 9.69 GB, or 7.45 GB uploading per operation); DiT 42.04 GB with reserve, streaming.

## Denoise timing (79 logged steps; log steps 1..80, one line missing from the buffered output)
- 61 normal steps: mean 4.77 s.
- 18 slow steps at log steps 9, 13, 17, ..., 77: 44.7-45.7 s each. These are the first step of every block from block 3 on. Total 815 s, about 13.6 min of the 24.3 min run.
- Full per-step list: g2-steps.txt. Block-2-to-block-3 excerpt with sampler timeline: g2-log-excerpt-block2-block3.txt and g2-samples.csv (the CLI log is not timestamped).

## Frames (side-by-sides G2 left, J2 right; chunks 2, 7, 12, 14, 17, 19)
- Chunks 2, 7, 12, 17, 19: G2 clean (sharp face, no hatching, no colour smear). J2 is hatched rainbow at 12 and 19.
- Chunk 14: G2 face is clean except the eye on the viewer's right, which is cloudy/smeared on zoom (g2-chunk14-eyes-zoom.png). Localised, not hatching or colour smear. Noted as a defect.

## Audio
- Near-silent: mean -69.8 dB, max -43.5 dB (volumedetect). Generated from random audio-noise rows, no speech input. Not meaningful output.

## Caveats
- Intent rows are random draws; J2 had a real Intent, the rainbow test portrait, the causal release and 2 steps, so differences from J2 are not attributed to any one setting.
- Stand-in face; numbers measure this setup only.
