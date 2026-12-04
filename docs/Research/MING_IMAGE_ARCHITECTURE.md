# Ming-Image-0.2-Design: architecture

Target: `inclusionAI/Ming-Image-0.2-Design` (MIT, ungated, 6B DiT). Comfy-Org repack: `Comfy-Org/Ming-Image`
(pinned at `93804ff374` in [COMFY_ORG_ROLLOUT](../Checklists/COMFY_ORG_ROLLOUT.md)). Upstream code:
`inclusionAI/Ming-Image` (`main`). Ming-Image-0.1-Design and the Design-Layer variants exist; this document covers
0.2-Design only.

Status of each claim: **verified** = read from a checkpoint header, a config file or engine code; **upstream** = read
from upstream Python source, not yet run; **open** = unresolved, listed at the end.

## Components

| Part | Checkpoint (Comfy-Org repack unless noted) | Upstream source | Engine status |
|---|---|---|---|
| Text LLM, Ling-mini-2.0 (BailingMoeV2) | `text_encoders/ming_image_0.2_ling_mini_2.0_{layer_bf16, layer_w4a8, w4a8, int8_convrot}.safetensors` | `modeling_bailing_moe_v2.py` | New config factory and key mapper. Group-limited routing and w4a8 decoding already ship. |
| Connector (Qwen2-style, 28 layers, hidden 1536) | Inside the text-encoder file (`connector.layers.*`) | `modeling_bailingmm2.py` | New wiring around `GenericTransformer`. |
| Projectors and learned queries | `proj_in`, `proj_out`, `proj_directvlm`, `query_tokens` inside the text-encoder file; the inclusionAI repo also ships `mlp/model.safetensors` | `diffusion/generator.py` | New, small. |
| DiT (Z-Image S3-DiT shape) | `diffusion_models/ming_image_0.2_design_{bf16, int8_convrot}.safetensors` | `diffusion/transformer.py` | Candidate reuse of `ZImageTransformer`; differences below. |
| VAE (Qwen-Image family) | `vae/ming_image_vae_bf16.safetensors` (254 MB) | `diffusion/autoencoder_kl_qwenimage.py` | Candidate reuse of `QwenImageVae*`; 3-channel today. |
| Scheduler | FlowMatchEuler, checkpoint `shift` 6.0 | `diffusion/pipeline.py` | Dynamic shift from sequence length (see Sampling). |

Comfy-Org text-encoder files: bf16 layer 36.7 GB, int8 ConvRot 19.5 GB, w4a8 12.8 GB, layer-w4a8 12.8 GB. The DiT has
bf16 12.3 GB and int8 ConvRot 6.2 GB.

## Capability contract (verified)

Upstream `inference_profile.py` accepts two pairs only:

| Padding | Multi-frame | Family | Layer count |
|---|---|---|---|
| `zero_masked` | false | generation (Design) | 1 |
| `learned` | true | layer decomposition (Design-Layer) | per request |

Both require a 4-channel `AutoencoderKLQwenImage` with `argmax` sampling. New packages declare the pair in
`transformer/config.json` and the VAE in `vae/config.json`; legacy packages carry a root `inference_profile.json`.
The inclusionAI `transformer/config.json` declares `alignment_padding_mode: zero_masked` and
`multi_frame_output: false` (verified). The Comfy-Org single files carry no such metadata. Upstream explicitly
refuses to infer the capability from missing state-dict keys.

Verified header facts that bear on this: the Design DiT (bf16 and int8) has no `cap_pad_token` or `x_pad_token`; the
Design-Layer DiT has both. 0.1 and 0.2 DiT and text-encoder files have identical keys, shapes and metadata; only
their weights differ.

## Text path

- **Chat template** (upstream, `processing_bailingmm2.py`): a fixed Chinese system line, `HUMAN` and `ASSISTANT` role
  tags, `detailed thinking off`. Upstream: the prompt is the raw user text.
- **Tokenizer** (verified): the int8 and w4a8 text-encoder files each carry `tokenizer_json` as a U8 tensor of about
  12 MB. Vocabulary 157184; EOS id 156895; pad id 156892 (from `config.json`, verified). BOS insertion: **open**.
- **Query block** (upstream): 256 image-patch positions are inserted after the valid tokens and filled with the learned
  `query_tokens` (256 × 2048, verified key `query_tokens`).
- **Hidden states** (upstream): hidden state `k` is the input to layer `k`; index 20 is the normed final state. Layers
  5, 12 and 20 feed `proj_directvlm`.
- **Routers** (verified in the inclusionAI index): each MoE layer has `gate`, `image_gate` and `audio_gate`, each with
  its own `expert_bias`. The Comfy-Org text encoder has `gate` and `image_gate` only (38 `audio_gate` keys exist only
  upstream). Upstream routes each row through `image_gate` when its id is `image_patch_token`, and through `gate`
  otherwise (upstream `modeling_bailing_moe_v2.py`).

### Connector and projection (upstream)

- Connector: `proj_in` (2048 → 1536), the Qwen2-style body run bidirectionally with positions 0..255, then `proj_out`
  (1536 → 2560). The DiT caption input is 2560 wide and comes from `proj_out`.
- `connector_norm` false and `text_encoder_norm` false (verified in `mlp/config.json`): no L2 normalisation.
- `use_identity_mlp` true (verified): the upstream 2048 → 2560 `ToClipMLP` is skipped and has no weights.
- Directvlm (upstream `modeling_bailingmm2.py`): concatenate the hidden states of layers 5, 12 and 20 (6144), apply
  `proj_directvlm` (RMSNorm, then Linear 6144 → 3840). Rows are selected by a label mask. The exact label rule and
  padding handling are part of the PR 2 specification.

## DiT (verified header, upstream config)

- `DiffusionTransformer`: dim 3840, 30 main layers, 2 noise-refiner and 2 context-refiner layers, 30 heads, no GQA,
  `cap_feat_dim` 2560, `in_channels` 16, `qk_norm` true, `norm_eps` 1e-5.
- RoPE: `rope_theta` 256, `axes_dims` [32, 48, 48], `axes_lens` [20480, 512, 512], `t_scale` 1000.
- Patch size 2 (`all_patch_size` [2], `all_f_patch_size` [1]).
- Header keys follow the engine's Z-Image names for attention (`layers.N.attention.qkv`, `attention.out`,
  `attention.q_norm`, `attention.k_norm`), with `x_embedder`, `final_layer`, `cap_embedder.{0,1}`,
  `t_embedder.mlp`. The bf16 file also carries `all_x_embedder.2-1` and `all_final_layer.2-1` naming that the
  current converter does not accept; the int8 file uses the plain names.
- Padding (upstream `padding.py`, `transformer.py`): under `zero_masked`, pad rows are zeroed and excluded as keys;
  pads are not learned tokens. Z-Image's default is learned pads, so this is a configuration difference.
- Caption stream: the second stream (directvlm) is appended after `cap_embedder` and the combined caption length is
  padded before the context refiners (upstream).

## VAE (verified header, upstream config)

- `AutoencoderKLQwenImage`: `z_dim` 16, `dim_mult` [1, 2, 4, 4], `base_dim` 96, `temperal_downsample` [false, true,
  true], `scaling_factor` 8.0064, `shift_factor` 0.0, `latents_mean` and `latents_std` null.
- Decoder head `decoder.head.2.bias` has shape [4] (verified): the decoder emits 4 channels. The engine decoder and
  tile accumulator are 3-channel today; the encoder accepts RGB only.
- Decode: `latent / 8.0064`, then the decoder, then clamp to [-1, 1] (upstream).

## Sampling (upstream)

- Task defaults (`infer.py`): text-to-image 1024 or 2048 (default 2048), 12 steps, CFG 1.0; image edit 1024, 12 steps,
  CFG 1.0; layer decomposition 512 or 1024 (default 1024), 12 steps, CFG 2.0.
- Dynamic shift: `image_seq_len` = (latent H / 2)·(latent W / 2). `mu` interpolates linearly from 0.5 at 256 tokens to
  1.15 at 4096; at or above 4096 tokens the upper end becomes 1.35 and the maximum sequence length becomes the actual
  length. `sigma_min` = 0.
- Model time: `(1000 - t) / 1000`. The model output is negated before the scheduler step.
- CFG applies only above 1.0: `pos + s·(pos − neg)`. The negative is zeros for both conditioning streams.
- `cfg_normalization` default off; `cfg_truncation` default 1.0; non-default `image_gen_image_cfg` and audio input
  are refused upstream.
- Seed 42 by default; noise is float32 from a CPU generator.
- Upstream validation hardware: one 80 GiB CUDA GPU. Not evidence for 24 GB.

## Layer decomposition (upstream)

- Design-Layer returns a leading full-canvas composite frame followed by the requested layers. `infer.py` skips the
  first frame when saving layers. Layer order is back to front in the engine's `ImageResult.Layers`.

## Engine gaps (corrected)

1. **BailingMoeV2 config factory and key mapper**: new. Fields: 20 layers, hidden 2048, 16/4 heads, head dim 128, vocab
   157184, `rope_theta` 600000, `rms_norm_eps` 1e-6, partial rotary 0.5, no QKV or linear bias, sliding window
   disabled, 256 experts top 8, one shared expert, 8 groups keep 4, `norm_topk_prob` true, scale 2.5, Q/K norm
   always on.
2. **Router selection**: the engine's `SplitFeatureRouting` sums two sigmoid scores and is not MultiRouter. A per-row
   router mode is needed, with its own expert bias per router.
3. **Group masking**: the engine's group-limited router masks dropped groups with 0, a DeepSeek-V3 choice. Upstream
   BailingMoeV2 masks with minus infinity. The value must be configurable per family.
4. **Connector wiring**: bidirectional attention in `GenericTransformer` (causal today), query-token injection, the
   layer taps, `proj_in`, `proj_out`, `proj_directvlm`.
5. **DiT**: `ZImageTransformer` with a zero-masked padding mode, a key mask through the refiners, and the second caption
   stream; the bf16 converter names.
6. **VAE**: 4-channel decoder output, 4-channel encoder input, tile accumulator channel count.
7. **Quantisation**: the stacked experts `[256, out, in]` are not accepted by `DequantW4A8` in 3-D form; flattening
   first works. Fused-QKV row slicing is refused for every quantised format today.

## Open questions

- BOS insertion behaviour for the chat template, and the exact chat-template token ids.
- The label rule that selects rows for the directvlm stream (upstream `modeling_bailingmm2.py` around line 716).
- Whether any layer carries `pre_quant_scale`.
- Whether the Comfy-Org 0.2 layer and design files pair with one another as the workflow expects.
- Whether the decoded design output uses the alpha channel, and how.
- The DiT's activation memory at 2048² on a 24 GB card: not measured.

## Licence

MIT (model card and repo `LICENSE`). No gated files.
