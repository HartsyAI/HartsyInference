# SANA-WM streaming

NVlabs/Sana `b3bad956`, `inference_sana_wm_streaming.py` and `Efficient-Large-Model/SANA-WM_streaming`.
Use the distilled chunk-causal weights, separate from the bidirectional clip model.
See [world status](../Checklists/MODEL_STATUS_WORLD.md#sana-wm-streaming) and [live controls](WORLD_LIVE_VIEWER.md).

## Checkpoint conversion

`sana_dit/model.pt` is a pickle. Upstream's loader (`_build_model`) takes `state["generator"]` when that key exists, then
`["state_dict"]` when present, otherwise strips a leading `model.` from every key, and drops `pos_embed`. Save the
resulting state dict to safetensors with the keys unchanged (F32 or BF16; the engine's converter rounds to its own dtype
policy). The expected layout is the stage-1 layout exactly (`SanaWmCheckpointConverter.ExpectedTensors`), with `pos_embed`
optional. `SanaWmCheckpointConverter.ValidateKeys` lists every mismatch, so run it on the header first.

File layout the resolver expects (override any path with `--model-path`, `--vae-path`,
`--text-encoder-path`). Like stage 1, every companion is named relative to the DiT file:

```
World/SanaWm/streaming/sana_dit/model.safetensors                  --model-path (the converted DiT)
World/SanaWm/streaming/ltx2_causal_vae/diffusion_pytorch_model.safetensors   --vae-path
World/SanaWm/text_encoder/gemma-2-2b-it/{gemma-2-2b-it.safetensors, tokenizer.model}   --text-encoder-path (shared with stage 1)
```

A streaming release that sits beside the stage-1 release (`World/SanaWmStreaming/…`) works the same way: the shared
Gemma-2 is looked for at `../../SanaWm/text_encoder/…` and `../../text_encoder/…`, whichever exists.

**The DiT is a pickle upstream.** Passing `sana_dit/model.pt` resolves to the converted `model.safetensors` beside it when
that exists; otherwise the resolver refuses with the conversion rule above. There is no automatic repack: the pickle is
32 GB with optimizer and critic state in it, and the conversion is a one-off.

**The causal VAE decoder is retrained, not shared.** The release's decoder differs from stage 1's in 90 tensors (the
encoder is bit-identical after BF16 rounding), so `OpenStreamingDecoder` loads the decoder from the streaming file
(`_files.Vae`) and never from the stage-1 VAE; the file is F32 on disk and is cast to the engine's VAE dtype at load.
`OpenImageEncoder` reads the encoder from the same file, which is equivalent.

## Chunk order

Start with the seed and three future latent frames. Subsequent chunks contain three latent frames.
Run `1000,960,889,727,0` with guidance 1. Stage the final save pass before advancing the cache.
Update each guidance branch separately. A failed chunk must leave committed history unchanged.

## Carried state

Per DiT block and guidance branch (`SanaWmBlockStream`), at 720p (`S = 22·40 = 880` tokens per frame, `C = 2240`,
`H = 20`, `D = 112`):

| State | Blocks | Shape | Upstream slot | Notes |
|---|---|---|---|---|
| numerator scan state | GDN (15) | F32 `[H, D, D]` | 0 `S_kv` | key-major `[Dk, Dv]`: the transpose of upstream's `(B, H, D, D)` |
| denominator scan state | GDN | F32 `[H, D, 1]` | 1 `S_z` | from the unrotated q and k |
| camera scan state | GDN | F32 `[H, D, D]` | 2 `cam_S_kv` | key-major, equal to upstream's layout (no transpose) |
| key conv tail | GDN | F32 or BF16 `[3·S, C]` | 4 | raw key projection of the newest 3 frames |
| camera key conv tail | GDN | F32 or BF16 `[3·S, C]` | 3 | raw camera key projection |
| main K, V window | softmax (5) | F32 or BF16 `[1, H, n·S, D]` ×2 | 0, 1 | K after RoPE at its own absolute frames, V raw |
| camera K, V window | softmax | F32 or BF16 `[1, H, n·S, D]` ×2 | 2, 3 | after the ray transform and camera RoPE |
| FFN tail | all (20) | FFN dtype `[S, C]` | 9 | point-conv output of the newest frame |

Softmax blocks are 3, 7, 11, 15 and 19 (`softmax_every_n = 4`). The default window is
`TokenWindowPolicy.RecentChunks(2, sink: true)`: chunk `c` attends to chunk 0 (4 frames, permanent) and chunk `c − 1`
(3 frames), matching `num_cached_blocks = 2` with `sink_token`. RoPE for a chunk is built at its absolute frame positions
(`casual_wan_rope` over `[start_f, end_f)`), and cached keys keep the positions they were rotated at.

The VAE decoder's state (`CausalStreamCache`) is one `FrameTailCache` of 2 frames per causal conv, in traversal order,
plus one first-use flag per temporal upsampler (the first call drops the leading shuffle frame, later calls keep it).

## Numerics

- Sigmas are `timestep / 1000` in float32 and timesteps `sigma · 1000` in float32, as diffusers computes them; the DiT then
  truncates timesteps to integers. `1000, 960, 889, 727` survive that round trip exactly.
- The Euler step is `x + (σ − σ_next)·(−v)` in float32 on BF16-rounded `x` and `v`, rounded to BF16: the stage-1 sampler's
  arithmetic. Clean frames are skipped, which equals upstream's restore from `init_latents`.
- Softmax K and V are held between chunks as computed (F32) or, with `vram.sanaWmStreamState` BF16 or `auto` on a small card, in BF16 as upstream's cache holds them
  (`SanaWmBlockStream.StorageDType`). The rest of this bullet and the next describe the BF16 mode. A
  chunk's own keys and values are used in F32 for its passes and rounded to nearest even only when they are staged. Each
  pass widens the window's parts and joins them with the chunk, so the attention call (`AttentionNumerics.Bf16Storage`,
  which narrows its F32 operands to BF16 inside) receives exactly the operands it did when the window was F32: the window's
  values are BF16 numbers either way, and narrowing a BF16 number is the identity. The first chunk has no window and runs
  as before.
- The two key tails are held in BF16 too (upstream's slots are `[S, 3, C]` BF16) and widened where the convolution reads
  them; only the 3 frames kept are rounded. Scan states stay F32 (they are small and recur through the whole stream), the
  FFN tail keeps its own dtype. The engine's stage-1 layers keep q, k and v in F32 between ops and are at parity that way.
- CPU runs differ in one respect: `IBackend.CastToBf16`'s default narrows by truncation. The streaming state avoids it
  (`StreamingTensors.CastTo` rounds to nearest even on the CPU backend), so CPU and CUDA hold the same stored values.
- Text cross-attention uses the additive `(1 − mask)·−10000` bias, which is upstream's own non-xformers path (the streaming
  script sets `DISABLE_XFORMERS=1`).
- Streaming pixels are `clamp(127.5·x + 127.5, 0, 255)` truncated, in float32 (`SanaWmStream.ToRgb24`); upstream calls
  `.float()` first. The batch pipeline's BF16-product conversion is not used here.

## Real-weight stage 1 comparison

2026-11-09, RTX 4090, demo_0, seed 42, guidance 1.0, chunks of 4, 3 and 3 latent frames,
upstream noise and first latent injected.

| Check | Result |
|---|---|
| all 15 upstream DiT calls replayed through one `SanaWmStreamCache`, committing after each save pass | worst cosine 0.99961, relative L2 1.8 to 2.8 %, chunks 1 and 2 as close as chunk 0 |
| CUDA `FrameDeltaScan` with carried state against the host reference | relative L2 1.8e-4 (112-wide heads), 1.5e-5 for the denominator |
| CLI path end to end (planner, `WorldService.Open`, `ChunkedWorldSession`, streaming decode), 73 frames | PSNR min 44.9 / mean 47.7 dB, SSIM min 0.9973 / mean 0.9981 against upstream's `decode_chunk` pixels |
| time | chunk 0 at 12.9 s including model loads, then 2.11 s and 1.74 s per 24-frame chunk (0.86× real time); upstream 2.13 s |
| device memory | 10.98 GiB in use, about 1 GiB of it other processes |

The `w-24,d-24,s-24` script with the same upstream noise scored 49 dB forward, 46–47 dB turning
and 34–42 dB reversing (minimum SSIM 0.986). Texture generated on the return path differed most.
These results predate the Windows upload fix.

## Optional refiner

Upstream's refiner is the LTX-2.0 (19B) audio-video transformer run video-only, block by block
(`diffusion/refiner/diffusers_ltx2_refiner.py`, `RefinerChunkRunner`). It is optional here (`--refiner`,
`WorldRequest.Refiner`) and off by default.

| Step | When | What |
|---|---|---|
| Sink capture | once, when the stream opens | the seed frame's latent alone at σ = 0, frame position 0; every block stages its raw key and value projections |
| Re-noise | per block | `x = (1 − σ₀)·clean + σ₀·ε` with σ₀ = 0.909375 |
| 3 distilled steps | per block | σ = 0.909375, 0.725, 0.421875 → 0; each forward attends the block's queries to `[sink ⊕ history ⊕ block]` |
| History capture | per block | one forward over the refined block at σ = 0 under the same prefix; its rotated keys and values join the history |

A block is the stage-1 chunk without the stream's first frame: frames `[1 + 3b, 4 + 3b)`. The seed frame's latent is the
refiner's sink and is decoded unrefined; the DiT's own carried state keeps the unrefined latents. With the refiner a
chunk costs 5 DiT forwards, 4 refiner forwards and the decode.

### Carried state of the refiner

Per transformer block (48), at 720p (880 tokens per frame, inner width 4096), in the block stream's activation dtype
(F16 on CUDA with `numerics.ditF16`, the default; F32 otherwise):

| State | Shape | Kept | F16 size |
|---|---|---|---|
| sink key, raw `to_k` projection | `[880, 4096]` | whole stream | 6.9 MiB |
| sink value | `[880, 4096]` | whole stream | 6.9 MiB |
| history keys, rotated at their own frames | up to `[10·880, 4096]` | newest `window − 1` frames | 68.8 MiB |
| history values | up to `[10·880, 4096]` | newest `window − 1` frames | 68.8 MiB |

Over 48 blocks: 0.64 GiB for the sink and 0.645 GiB per history frame, 7.1 GiB at the default window of 11 frames.
Per chunk the scope also holds F32 rotation tables (`[tokens, 2048]` cos and sin: 43 MiB for a 3-frame block, 14 MiB
per sink placement), and the stream holds the projected caption (`[1024, 4096]`).

The window is `RollingTokenWindow` with `TokenWindowPolicy.RecentUnits(window − 1)`: a block that only partly fits is
cut to its newest frames, which is upstream's token-level trim. `LtxVideo2ChunkWindow.HistoryLayerStride` keeps the
history on every N-th block only (and the last); the others read the sink at `block_start − 1`.

### Numerics of the refiner

- The block stream runs in the engine's LTX-2 activation dtype (F16); upstream runs BF16. `numerics.ditF16=false` runs
  F32 for parity work.
- The sampler is float32 with the sigma ratio taken in double from the float32 sigmas, as upstream's Python floats are.
  With `RoundToBf16` (the default) the noise, each velocity, each clean estimate and each stepped latent are rounded to
  BF16, where upstream casts back to its BF16 dtype.
- The model timestep is `σ·1000` in float32; capture passes run at 0.
- Rotation phases are computed in double (`LtxVideo2Rope`, as for LTX-2.3); upstream computes them in float32, which is
  up to about 1e-3 rad off in the highest-frequency lanes.
- The text packing statistics (mean, min, max per hidden state) are computed in float32 and double; upstream computes
  them on BF16 tensors.
- CPU parity against upstream's own `RefinerChunkRunner`, `_forward_video_only_with_rope`, `_pack_text_embeds` and
  diffusers 0.37.0 modules, on a tiny random model in float32 without BF16 rounding (2 heads of 16, 3 blocks, 2×3
  latent grid, 4 blocks of 3 frames): refined latents differ by at most 3.0e-4 on values up to 11.6 for windows of 1, 5
  and 11 frames; the text connector by 7.3e-5 on values up to 2.5; a plain forward by 2.5e-4 on values up to 9.5.

### Files and options

Release layout beside the DiT folder; each path can be overridden:

```
World/SanaWm/streaming/refiner_diffusers/transformer/diffusion_pytorch_model.safetensors   --refiner-path
World/SanaWm/streaming/refiner_diffusers/connectors/diffusion_pytorch_model.safetensors    --refiner-connectors-path
text_encoders/gemma_3_12B_it_fp8_scaled.safetensors   (SideModels.GemmaLtx2, found by the catalog's side-model path)
                                                                                           --refiner-text-encoder-path (file or shard folder)
text_encoders/tokenizer.model   (beside a single-file encoder; inside a shard folder)       --refiner-tokenizer-path
```

The files are named when the model resolves and checked only when a run asks for the refiner, so a stage-1 install
needs none of them. Settings: `vram.sanaWmRefinerWindowFrames` (11), `vram.sanaWmRefinerLayerStride` (1),
`vram.sanaWmRefinerHeadroomMb` (4096). Run: `hartsy world -m sana-wm-streaming … --refiner`.

## Refiner checks still needed

The streaming header has the same 3510 keys and shapes as the bidirectional release but all 194 modulation
tables are BF16. The Gemma-3-12B release shards are BF16. Treat the scaled FP8 substitute separately.

For a released-weight comparison, save prompt embeddings, per-block noise, each velocity,
`_sink_kv_pre`, `_history_kv_post` and each `refine_block` result. Diffusers 0.37.0 lacks
`LTX2Attention.to_gate_logits`, which the fixture sets to `None`. Measure resident blocks, block time and
peak DiT and decoder transients before tuning headroom.
