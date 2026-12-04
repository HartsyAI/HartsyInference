# Ming-Image-0.2-Design: architecture

Target: `inclusionAI/Ming-Image-0.2-Design` (MIT, ungated, 6B DiT). Comfy-Org repack: `Comfy-Org/Ming-Image`
(pinned at `93804ff374` in [COMFY_ORG_ROLLOUT](../Checklists/COMFY_ORG_ROLLOUT.md)). Upstream code:
`inclusionAI/Ming-Image` (`main`). Ming-Image-0.1-Design and -Layer variants exist; this document covers 0.2-Design only.

## Components

| Part | Checkpoint file (Comfy-Org repack) | Upstream source | Reuse |
|---|---|---|---|
| Text LLM (Ling-mini-2.0, BailingMoeV2) | `text_encoders/ming_image_0.2_ling_mini_2.0_{layer_bf16, layer_w4a8, w4a8, int8_convrot}.safetensors` | `modeling_bailing_moe_v2.py` | New. Needs group-limited routing (see gaps). |
| Connector (Qwen2-style, 28 layers, hidden 1536) | inside the text-encoder file (`connector.layers.*`); the inclusionAI repo ships it as F32 | `modeling_bailingmm2.py` | New wiring. Plain Qwen2 body. |
| Projectors and learned queries | `mlp/model.safetensors` (inclusionAI repo) | `diffusion/generator.py` | New, small. |
| DiT (Z-Image S3-DiT shape) | `diffusion_models/ming_image_0.2_design_bf16.safetensors` (12.3 GB, BF16, 519 tensors) | `diffusion/transformer.py` | Candidate reuse of `ZImageTransformer`; differences listed below. |
| VAE (Qwen-Image family, z_dim 16) | `vae/ming_image_vae_bf16.safetensors` (254 MB, BF16, 194 tensors) | `diffusion/autoencoder_kl_qwenimage.py` | Candidate reuse of `QwenImageVae`. |
| Scheduler | FlowMatchEuler, `shift` 6.0 in the checkpoint config | `diffusion/pipeline.py` | Upstream overrides the shift with dynamic shifting (see below). |

The LLM ships in six files (bf16 36.7 GB, int8 19.5 GB, w4a8 12.8 GB). The projectors and the connector are not in
the Comfy-Org inventory as separate files; the connector is inside the text-encoder file.

## Text path (from upstream source, not yet verified numerically)

- Prompt is wrapped in the chat template with a fixed Chinese system line, then `HUMAN` and `ASSISTANT` role tags.
- The LLM runs on the full sequence. 256 image-patch positions are inserted after the valid tokens and filled with the
  learned `query_tokens` (256 × 2048, checkpoint key `query_tokens_dict.16x16`).
- Hidden states: the final post-RMSNorm output feeds the connector path. Layers 5, 12 and 20 feed `proj_directvlm`.
- Connector input: `proj_in` (2048 → 1536), then the Qwen2 body, run bidirectionally with positions 0..255, then
  `proj_out` (1536 → 2560).
- The DiT caption input is therefore 2560 wide and comes from `proj_out`.

### Checkpoint config facts (`mlp/config.json`, read directly)

| Key | Value | Consequence |
|---|---|---|
| `use_identity_mlp` | true | The 2048 → 2560 `ToClipMLP` in the upstream code is skipped. The checkpoint has no such weights. |
| `connector_norm` | false | No L2 normalisation of the caption features. |
| `text_encoder_norm` | false | None. |
| `use_vlm_directvlm_condition` | true | `proj_directvlm` (6144 → 3840) is active. |
| `use_learnable_token_condition` | true | Learned query tokens are used. |
| `img_gen_scales` | [16] | One scale, 256 tokens. |
| `selected_hidden_states_layers` | [5, 12, 20] | Layers that feed `proj_directvlm`. |
| `diffusion_c_input_dim` / `diffusion_inner_dim` | 2560 / 3840 | Match the `proj_out` output and the DiT width. |

## DiT (`transformer/config.json`, checkpoint headers)

- `DiffusionTransformer`: dim 3840, 30 main layers, 2 noise-refiner and 2 context-refiner layers, 30 heads
  (`n_kv_heads` 30, no GQA), `cap_feat_dim` 2560, `in_channels` 16, `qk_norm` true, `norm_eps` 1e-5.
- RoPE: `rope_theta` 256, `axes_dims` [32, 48, 48], `axes_lens` [20480, 512, 512], `t_scale` 1000.
- Patch size 2 (`all_patch_size` [2], `all_f_patch_size` [1]).
- Key layout matches Z-Image naming (`layers.N.adaLN_modulation`, `context_refiner.N`, `noise_refiner.N`,
  `cap_embedder.{0,1}`, `all_x_embedder.2-1`, `all_final_layer.2-1`, `t_embedder.mlp`).
- Safetensors metadata: `{"config": {"transformer": {"image_model": "ming_image"}}}`.

Differences from Z-Image that must be handled before reuse:

- `alignment_padding_mode` `zero_masked` (pads zeroed, keys masked). Z-Image uses learned pad tokens. The checkpoint
  config value is not confirmed; the upstream generation profile requires `zero_masked`.
- Caption padded to a multiple of 32 with copies of the last token; image padded the same way.
- Extra `cap_feats_2` path (the `proj_directvlm` output) concatenated on the caption side.
- `axes_lens` 20480 (Z-Image default 1024).

## VAE

- `AutoencoderKLQwenImage`: `z_dim` 16, `input_channels` 4 in the config, `dim_mult` [1, 2, 4, 4], `base_dim` 96,
  `temperal_downsample` [false, true, true], `scaling_factor` 8.0064, `shift_factor` 0.0.
- Decode: `latents / 8.0064`, then the decoder, then clamp to [-1, 1].
- Checkpoint header (verified): 194 BF16 tensors; `decoder.head.2.bias` has shape [4], so the decoder emits 4
  channels. Upstream treats the output as RGBA. Whether the alpha channel is meaningful for the design model is not
  yet verified.
- `latents_mean` and `latents_std` are null and unused.

## Sampling (upstream defaults)

- Steps 12, CFG 1.0 (no negative pass by default), seed 42, BF16.
- Default size 2048 × 2048. The 1024 bucket is faster.
- Upstream says validated on one 80 GiB CUDA GPU. Our reference hardware is a 12 GB RTX 3060 (sm_86).
- Noise: float32, CPU generator seeded by the seed.
- Shift: the scheduler config sets `shift` 6.0, but upstream forces dynamic shifting with `mu` from the image sequence
  length. Which of these runs is unconfirmed.

## Engine gaps

1. **BailingMoeV2 LLM.** `HartsyInference.LLM` has `MoeFeedForward`, and `Ernie5` routes with `TopkGroup`. `Ernie5`
   currently refuses group-limited routing (`NGroup > 1`). The shared MoE router needs group-limited top-k
   (8 groups, 4 kept, top 8 experts), sigmoid scores with an expert bias used only for selection, and routed scale 2.5.
2. **Connector wiring** (`proj_in`, Qwen2 body run without causal mask, `proj_out`, learned query tokens, the
   `proj_directvlm` tap). Nothing in the engine does this.
3. **DiT** is a candidate reuse of `ZImageTransformer` plus the padding and directvlm differences above.
4. **Partial rotary** (`partial_rotary_factor` 0.5) and `video_rope` positions in the LLM. Text positions reduce to
   standard partial RoPE; confirm against the checkpoint.

## Open questions (must be settled from weights or running code, not from reading)

- Whether the checkpoint `transformer` config's `alignment_padding_mode` is `zero_masked`.
- Whether the upstream T2I path uses the shifted scheduler or the checkpoint's shift 6.0.
- Whether the decoded output is RGBA, and whether the design (non-layer) model emits 3 or 4 channels.
- The tokenizer's EOS string and the BOS behaviour, from `mllm/` (not in the Comfy-Org repack).
- Whether the 0.2 layer text encoder and the 0.2 design DiT are the pairing the Comfy-Org workflow uses.

## Licence

MIT (model card and repo `LICENSE`). No gated files.
