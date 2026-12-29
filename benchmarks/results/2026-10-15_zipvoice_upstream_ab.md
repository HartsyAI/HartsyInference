# ZipVoice against upstream, 2026-10-15

Upstream is k2-fsa/ZipVoice at 2f7326f (`infer_zipvoice.generate_sentence`, the default non-raw path) with
piper_phonemize 1.5.0, torch 2.9.1, lhotse 1.33.0, the engine's repacked checkpoint (k2-fsa/ZipVoice@4ed45fb6) and its
vocoder (`lucasnewman/vocos-mel-24khz`). Sampler: 16 steps, guidance 1.0, speed 1.0, t_shift 0.5, `fix_random_seed(seed)`
before each row, run under `torch.inference_mode()` on the 3060. The engine ran through the live SwarmUI
(`ProcessAudio`, provider `zipvoice_tts`, model `base`) on a local build of PR #426 merged with main, with the sweep's
reference clip and transcript. Both sides were transcribed through `ProcessSTT` with Whisper `medium`.

## Results

Mean WER over Whisper-normalized tokens (`ok` and `okay` equal), n = takes. "Engine before" is the build the audit
measured (seeds 0-3). Upstream ran seeds 0-11; the engine ran seeds 0-7 on the short rows and fewer on the long ones,
since it takes minutes per row (see Open).

| row | text | engine before | engine after | upstream | mean duration, engine after / upstream |
|---|---|---|---|---|---|
| 01 | `Yes.` | 0.500 (n=4) | 1.000 (n=8) | 0.917 (n=12) | 0.19 s / 0.20 s |
| 02 | `Okay, see you.` | 0.000 (n=4) | 0.000 (n=8) | 0.000 (n=12) | 0.83 s / 0.84 s |
| 03 | eight words | 0.000 (n=4) | 0.000 (n=8) | 0.000 (n=12) | 2.71 s / 2.71 s |
| 04 | twenty words | 0.067 (n=4) | 0.000 (n=4) | 0.000 (n=12) | 7.81 s / 7.82 s |
| 05 | paragraph | 0.091 (n=4) | 0.000 (n=3) | 0.000 (n=12) | 21.75 s / 21.78 s |
| 06 | numbers and dates (diagnostic) | not run | 0.442 (n=4) | 0.436 (n=12) | 7.38 s / 7.64 s |
| 07 | punctuation (diagnostic) | not run | 0.429 (n=4) | 0.310 (n=12) | 2.88 s / 3.05 s |

Both sides commonly transcribed row 01 as “Yeah”. Paired median absolute duration difference was 3.5%, max 19%.
Rows 02–05 were exact after #426. Numbers, PM and “ok” still exposed pronunciation differences.

## Front-end differences

| layer | before | upstream |
|---|---|---|
| espeak voice | British `en` (`əʊ`, non-rhotic) | `en-us` |
| clauses and marks | regex over the engine's punctuation-preserving output | piper_phonemize: per clause, bare `. ? !`, `, ; :` plus a space, ellipsis and spaced dash rules |
| symbols | grapheme clusters (`n̩`, `ɑ̃` dropped) | code points after NFD |
| text normalization | none (espeak read digits itself) | `EnglishTextNormalizer` |
| reference | RMS-lift, then a windowed-RMS trim | pydub `remove_silence`, RMS-lift, frames cut to lhotse's count, log floor 1e-7 |
| target length | double arithmetic | float32 (differs on 0.75% of lengths) |
| long text | one sample | chunks that fill 25 s with the reference, own seed each, 0.1 s cross-fade, edge trim |

[Detailed controls](https://github.com/HartsyAI/HartsyInference/blob/9ba64c308a17b8f0d1a5b3143074dfe28283d119/benchmarks/results/2026-10-15_zipvoice_upstream_ab.md#L51-L73) include the text frontend and timing limitations.
The paragraph took 180 s on the 4090 versus 10.9 s upstream on the 3060, a cross-device observation only.
