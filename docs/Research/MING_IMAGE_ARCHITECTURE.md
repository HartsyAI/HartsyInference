# Ming-Image-0.2-Design: architecture

Target: `inclusionAI/Ming-Image-0.2-Design` (MIT, ungated, 6B DiT). Comfy-Org repack: `Comfy-Org/Ming-Image`.
Upstream code: `inclusionAI/Ming-Image` at **`041945f5c36d20cbf0fc6debc0a810a747e19644`** (2026-12-02, read by
`git clone`; every upstream line reference below is at this SHA). Engine base: `origin/main` `a268131b5`.

Evidence labels: **verified** = read from a checkpoint header, a config file, engine code, or a run of host/container
code on the real files; **upstream** = read from upstream Python at the SHA, not executed; **open** = not settled.

## Phase 0 answers

| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | Directvlm row rule | See "Directvlm rule" below. Kept rows are the real prompt and template rows before the query block. Query and start/end markers and padding are zeroed. Cut at the longest kept row. | upstream `modeling_bailingmm2.py:512-570, 661-734` |
| 2 | Chat template | See "Chat template and tokens" below. No BOS. | upstream `processing_bailingmm2.py:57-61, 355-415`; `infer.py:191, 420`; tokenizer run (below) |
| 3 | `video_rope` positions | See "Positions" below. The query block is a 1×256 grid, not 16×16. | upstream `modeling_bailing_moe_v2.py:322-445, 1658-1667`; `modeling_bailingmm2.py:~607-612` |
| 4 | `gate_up_proj` order | Per expert, gate rows `[0,512)` then up rows `[512,1024)`. `StackedExperts.SplitGateUp` assumes this and is correct. | **verified**: bit-identical to upstream `gate_proj`/`up_proj` (below) |
| 5 | `pre_quant_scale` | None in any file read (DiT int8 and bf16 for 0.2 Design and Layer, text-encoder int8 and w4a8 and layer variants). Quant metadata is `weight_scale`, `weight_s_rel` (F8_E4M3 expert scales), `comfy_quant`. | **verified** headers (below) |
| 5b | Text encoder embeds `tokenizer_json`? | Yes, in both the int8 and the w4a8 file: U8 tensor, 12,210,709 bytes, byte-identical to upstream `mllm/tokenizer.json` (sha256 prefix `e7ff01708d504f7b`, the HF LFS oid). | **verified** |
| 6 | DeepSeek-V3 group-mask value | **`-inf`**. The engine's `0` is not DeepSeek-V3's value. | upstream `modeling_bailing_moe_v2.py:717`; DeepSeek-V3 `modeling_deepseek.py:457` (`masked_fill(~score_mask.bool(), float("-inf"))`) and `inference/model.py:592` (`masked_fill_(mask, float("-inf"))`), both `deepseek-ai/DeepSeek-V3` main |
| 7 | Design-Layer output order | Composite frame first (index 0), then the layer frames in the order the sampler returns them (index 1..N). `_save_outputs` skips index 0 and writes `layer_{i:02d}` in frame order. **No reversal exists in upstream code**, so "back to front" is not established. | upstream `infer.py:246-260, 451, 460`; `diffusion/pipeline.py:550-552, 689-691`; grep for reverse/flip in `infer.py` and `diffusion/` finds only VAE temporal dims |

### Directvlm rule (upstream `modeling_bailingmm2.py`)

- Labels come from `append_input_ids_with_multiscale_learnable_tokens` (`:512-570`), called for generation from
  `get_condition_embeds_for_image_gen` (`:661`). For each batch row with `padding_start` real tokens (attention mask 1
  from the start):
  - the text ids become `real[:padding_start] + block + real[padding_start:]`, where the block is
    `[image_start] + [image_patch]*256 + [image_end]` (`:520-527, 665-667`; ids `157158`, `157157`, `157159`);
  - labels are `-100` for the `padding_start` real rows, `+1` for every block row (`:553`), and `-100` for the trailing
    padding.
- Directvlm mask: `use_input_mask = (labels < 0) * attention_mask` (`:719`). Kept rows are the real prompt and template
  rows. Zeroed rows are the block (`+1`), and trailing padding (attention 0).
- Cut: `L = max over batch of (last masked index + 1)`, computed as `cumsum(-1).argmax(-1).max() + 1` (`:721-723`). For
  T2I this is the longest real prompt-plus-template length in the batch. Edge case: with no kept row anywhere the
  argmax is 0 and `L = 1`.
- Each of hidden states 5, 12 and 20 is sliced to `[:, :L]`, multiplied by the mask (zero rows stay in place), and
  concatenated on the last axis to width 6144 (`:725-731`). `proj_directvlm` then runs on all `L` rows, zeroed rows
  included (`:733-734`). Output `[L, 3840]` per prompt, padded to `L` across the batch.
- Padding rule for PR 2: the stream is padded with zero rows to the batch maximum, and those rows are excluded as keys
  by the DiT's pad mask (PR 3a), not by this stream.
- The connector stream is separate: it uses `hidden_states = outputs.hidden_states[-1]` (`:712`) selected by `gen_mask`
  (1 for the 256 patch rows only, `:739-740`).

### Chat template and tokens (verified)

Text fed to the tokenizer for T2I (`processing_bailingmm2.py:382-413`, system from `:355`; the Python
`apply_chat_template` is used by `infer.py:420`, not the Jinja `chat_template` in `tokenizer_config.json`):

```
<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|><role>HUMAN</role>{prompt}<|role_end|><role>ASSISTANT</role>
```

(`\n` is a real newline. `add_generation_prompt` is ignored by this method.)

Ids, from the `tokenizer_json` embedded in the text-encoder file, parsed with `tokenizers` 0.23.3 in the
`hartsy-ref:cpu` container (the host's 0.19.1 cannot parse this JSON):

| Token | Id | Note |
|---|---|---|
| `<\|startoftext\|>` | 156891 | BOS. **Not inserted**: `add_bos_token` false in `tokenizer_config.json`; default encode starts at `<role>`. |
| `<\|endoftext\|>` | 156892 | = `config.json` `pad_token_id`. |
| `<\|role_end\|>` | 156895 | = `config.json` `eos_token_id`. **Conflict**: `tokenizer_config.json` sets `pad_token` to `<\|role_end\|>` (156895). The engine should use 156892 for the config pad. |
| `[CLS]` / `[gMASK]` | 156893 / 156894 | Not used by T2I. |
| `<role>` / `</role>` | 157151 / 157152 | |
| `<imagePatch>` (`image_patch_token`) | 157157 | |
| `<image>` (`image_start_token`) | 157158 | = patch + 1 (`:665`) |
| `</image>` (`image_end_token`) | 157159 | = patch + 2 (`:666`) |

Query block order: directly after the last real token (the `</role>` of ASSISTANT), i.e. at index `L` of the real
sequence: `[157158] + [157157]*256 + [157159]`. Trailing padding follows.

Example: the prompt `a red apple on a white table` gives 33 ids; the first is 157151 and the sequence is followed by
the block.

### Positions (upstream `get_t_scale_rope_index`, `scale_factor=2.0`)

The query grid is `[1, 2, 512]` (`modeling_bailingmm2.py` gen branch), and `llm_grid_h = 2//2 = 1`,
`llm_grid_w = 512//2 = 256`, `llm_grid_t = 1`. Let `L` be the real prompt-plus-template length (rows `0..L-1`).

| Row | (t, h, w) |
|---|---|
| text row `i < L` | `(i, i, i)` |
| start marker (row `L`) | `(L, L, L)` |
| query row `j` in `0..255` | `(L+1, L+1, L-126+j)`; `h` offset is 0 because the grid height is 1, `w` offset is `j-127` |
| end marker (row `L+257`) | `(L+2, L+2, L+2)` |
| trailing text after end | from `L+3` |
| trailing padding | position 1, masked |

Derivation: `text_len` for the first chunk includes the start marker, so `t` base = `L+1` (`:408-426`). The next text
position is `max(t of last block) + 1 = L+2` (`:410, 436`).

### gate_up_proj layout (verified)

- Comfy-Org `text_encoders/ming_image_0.2_ling_mini_2.0_layer_bf16.safetensors` key
  `thinker.layers.1.mlp.experts.gate_up_proj.weight`: BF16 `[256, 1024, 2048]`.
- Expert 0 rows `0..511` are bit-identical to inclusionAI `mllm` `model.model.layers.1.mlp.experts.0.gate_proj.weight`
  (`[512, 2048]`, shard `model-00001-of-00007`). Rows `512..1023` are bit-identical to `...up_proj.weight`.
  Checked by HTTP range reads of both files (`max_abs = 0`, `exact = True`), no weights downloaded.
- Upstream code has no fused experts. Its experts are per-expert `gate_proj`, `up_proj`, `down_proj`
  (`modeling_bailing_moe_v2.py:654-667, 765-770`), and the inclusionAI checkpoint is unfused. The fused layout is the
  Comfy-Org repack's, so the gate-then-up order is a repack fact, verified by value.

### Header facts (verified, local `E:\Models\Ming-Image` and HTTP range reads)

- Key counts: DiT int8 0.2 Design 882 tensors (F32 202, BF16 249, I8 202, U8 229). DiT int8 0.2 Design-Layer 884
  tensors. DiT bf16 0.2 Design 519, bf16 0.2 Design-Layer 521.
- Design-Layer DiT adds `cap_pad_token` and `x_pad_token`, and its `attention.comfy_attention.config` set differs from the
  Design DiT (layers 16–18 present only in Layer; 26–28 present only in Design). The Design DiT has neither pad token.
- 0.1 and 0.2: identical header signature (names, dtypes, shapes) for the DiT int8 (both 882 tensors, identical
  signature) and the text-encoder w4a8 (identical signature). File sha256 differs, so the weights differ. The bf16 files
  were not compared.
- Text-encoder int8 0.2 has 1707 tensors; w4a8 0.2 has 1783. Experts in w4a8 use `weight_s_rel` (F8_E4M3) and
  `comfy_quant`.
- Text-encoder top-level keys: `thinker.*`, `connector.*` (729 tensors), `vision.*` (390), `linear_proj.*`,
  `proj_directvlm.*`, `proj_in.*`, `proj_out.*`, `query_tokens` (`[256, 2048]` BF16), `tokenizer_json`.
- Router layouts, both verified:
  - Comfy-Org text encoders (header): `image_gate` 38 tensors (19 MoE layers × `weight` and `expert_bias`), **no `audio_gate`**.
  - inclusionAI `mllm/model.safetensors.index.json` (15,283 keys): `gate`, `image_gate` and `audio_gate`. `audio_gate` has 38 keys (19 layers, layers 1–19, × `weight` and `expert_bias`), and `image_gate` has 38 keys.
  - So the Comfy-Org repack drops `audio_gate`; the upstream checkpoint keeps it. Upstream computes `audio_gate` and uses it only when audio rows are present (`modeling_bailing_moe_v2.py:801-815`).
- Shapes: `proj_in` `[1536, 2048]`, `proj_out` `[2560, 1536]`, `proj_directvlm.1` `[3840, 6144]`.
- VAE: `vae/ming_image_vae_bf16.safetensors` 194 tensors, all BF16. Decoder head bias shape `[4]` (4 output channels).

### Configs (verified against `mllm/config.json` at the SHA's HF repo)

BailingMoeV2 fields used by the engine: hidden 2048, 20 layers, 16 query and 4 KV heads, head dim 128, vocab 157184,
max positions 32768, `hidden_act` silu, `tie_word_embeddings` false, `rope_theta` 600000, `rms_norm_eps` 1e-6,
`partial_rotary_factor` 0.5, `rope_scaling.type` `video_rope`, `use_qkv_bias` false, `use_bias` false,
`use_sliding_window` false (`sliding_window` 4096 is present but inactive), dropout 0, `first_k_dense_replace` 1,
`intermediate_size` 5120, `moe_intermediate_size` 512, 256 experts, top 8, `num_shared_experts` 1, `n_group` 8,
`topk_group` 4, `norm_topk_prob` true, `routed_scaling_factor` 2.5, `use_expert_bias` true, `norm_head` false,
`norm_softmax` false, `router_type` `MultiRouter`. No `use_qk_norm` key; Q/K RMSNorm is always applied
(`modeling_bailing_moe_v2.py:906-907, 951-952`) and the checkpoint has `attention.q_norm.weight` and
`attention.k_norm.weight`.

Other configs: `mlp/config.json` has `image_gen` settings: `img_gen_scales` [16], `selected_hidden_states_layers`
[5, 12, 20], `use_vlm_directvlm_condition` true, `use_learnable_token_condition` true, `connector_norm` false,
`text_encoder_norm` false, `use_identity_mlp` true, `diffusion_c_input_dim` 2560, `diffusion_inner_dim` 3840.
`connector/config.json`: Qwen2, 28 layers, hidden 1536, 12 heads, 2 KV heads, `rope_theta` 1e6, `tie_word_embeddings`
true. `transformer/config.json`: dim 3840, 30 layers, 2 noise and 2 context refiners, 30 heads, `cap_feat_dim` 2560,
`in_channels` 16, `qk_norm` true, `rope_theta` 256, `axes_dims` [32, 48, 48], `t_scale` 1000,
`alignment_padding_mode` `zero_masked`, `multi_frame_output` false. `vae/config.json`: `input_channels` 4,
`z_dim` 16, `scaling_factor` 8.0064, `shift_factor` 0.0, `latents_mean` and `latents_std` null.

## Capability contract (upstream, verified)

Upstream `inference_profile.py` accepts two pairs:

| Padding | Multi-frame | Family | Layer count |
|---|---|---|---|
| `zero_masked` | false | Design (T2I, edit) | 1 |
| `learned` | true | Design-Layer | per request |

Both need a 4-channel `AutoencoderKLQwenImage` with `argmax` sampling. Packages declare the pair in
`transformer/config.json` and `vae/config.json`; legacy packages use a root `inference_profile.json`. Upstream refuses to
infer capability from missing state-dict keys. The Comfy-Org single files carry only `config.transformer.image_model`.

## Package matrix

Comfy-Org (`Comfy-Org/Ming-Image`). sha256 is the HF LFS oid, which is the sha256 of the file. Local copies in
`E:\Models\Ming-Image` are the ones named in the brief (sha-verified).

| Version | Family | Component | File | Bytes | sha256 |
|---|---|---|---|---|---|
| 0.1 | Design | DiT int8 ConvRot | `diffusion_models/ming_image_0.1_design_int8_convrot.safetensors` | 6,175,239,953 | `0d3f5bcc6d2cb830578ea6d0925b30b9fb66058bcb651cc8633e60760dceb1d0` |
| 0.1 | Design | DiT bf16 | `diffusion_models/ming_image_0.1_design_bf16.safetensors` | 12,309,858,664 | `8781c6fc679f1812ad318cc7fd84c4d05a23b3571b9a7efeff73a92054ef4659` |
| 0.1 | Layer | DiT int8 ConvRot | `diffusion_models/ming_image_0.1_design_layer_int8_convrot.safetensors` | 6,175,255,481 | `ef3f306c7981ac477f1fc28693144338ea35fb3f17cb0954c570553f53727a92` |
| 0.1 | Layer | DiT bf16 | `diffusion_models/ming_image_0.1_design_layer_bf16.safetensors` | 12,309,874,192 | `31c588e279f0dd461d3366ae7e21b4a0f6926fbc8b5a1f6580ab899a761be34a` |
| 0.2 | Design | DiT int8 ConvRot | `diffusion_models/ming_image_0.2_design_int8_convrot.safetensors` | 6,175,239,953 | `40732a86d99e47df8decc99acdee45ee42fd5d7ea6d3c70d5b6d40ec999a55a1` |
| 0.2 | Design | DiT bf16 | `diffusion_models/ming_image_0.2_design_bf16.safetensors` | 12,309,858,664 | `a1c168101f77348673a22106e81c5e3247a14035c1ce4f90a166af394fcabb03` |
| 0.2 | Layer | DiT int8 ConvRot | `diffusion_models/ming_image_0.2_design_layer_int8_convrot.safetensors` | 6,175,255,481 | `b5fab38660e0350634a199a04f39b019ec5fe0d134b60934a3541bf28dd5b86f` |
| 0.2 | Layer | DiT bf16 | `diffusion_models/ming_image_0.2_design_layer_bf16.safetensors` | 12,309,874,192 | `bc34dde58843b8c43e2969b79ce6178a4c21472494a05db6912dfc252b381113` |
| 0.1 | any | Text encoder bf16 | `text_encoders/ming_image_0.1_ling_mini_2.0_bf16.safetensors` | 36,677,768,245 | `7eccad21934f2e6d9103b5c589a448082e89f7b5b73a6b9c6d0332be7de26c1e` |
| 0.1 | any | Text encoder int8 ConvRot | `text_encoders/ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors` | 19,507,670,525 | `9d9f31cfce37c24ae1589287f5c33bd9dda80e14ddf773b5e17a0bb69c8cc4b1` |
| 0.1 | any | Text encoder w4a8 | `text_encoders/ming_image_0.1_ling_mini_2.0_w4a8.safetensors` | 12,813,574,339 | `91de4cd0718bec1452b74ff3b0df0dfde280493dab384f0eb4007c18bf932ccd` |
| 0.1 | Layer | Text encoder bf16 | `text_encoders/ming_image_0.1_ling_mini_2.0_layer_bf16.safetensors` | 36,677,768,245 | `09c1474738712b275fc0ed4e77f534196fe6ed676655428c865b552b48cf157a` |
| 0.1 | Layer | Text encoder int8 ConvRot | `text_encoders/ming_image_0.1_ling_mini_2.0_layer_int8_convrot.safetensors` | 19,507,670,525 | `086324b766a04844dc918866e48e40b5cede499d869ac3fa05ceaa87ad7c6850` |
| 0.2 | any | Text encoder int8 ConvRot | `text_encoders/ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors` | 19,507,670,525 | `ea4403f8b20a46585273e277ea3ce505e0b96469e0b6ff3e9884654691fd9310` |
| 0.2 | any | Text encoder w4a8 | `text_encoders/ming_image_0.2_ling_mini_2.0_w4a8.safetensors` | 12,813,574,339 | `568f398909e5333877f8eae6167f97550541b6b568cf130da7b6900083c20cb0` |
| 0.2 | Layer | Text encoder bf16 | `text_encoders/ming_image_0.2_ling_mini_2.0_layer_bf16.safetensors` | 36,677,768,245 | `8abba0b3525ee78c01cd04c9158f2d0266128ca13e1830d0c4e3f56e7d1c8559` |
| 0.2 | Layer | Text encoder int8 ConvRot | `text_encoders/ming_image_0.2_ling_mini_2.0_layer_int8_convrot.safetensors` | 19,507,670,525 | `7fa50b3b2eafc0013a0d5eeade692007f841218c751893c0944f9f318253edca` |
| 0.2 | Layer | Text encoder w4a8 | `text_encoders/ming_image_0.2_ling_mini_2.0_layer_w4a8.safetensors` | 12,813,574,339 | `9a150919e3066f65d6612a46c501980c7c248e80f1c08859030fec9092e436f6` |
| shared | any | VAE bf16 | `vae/ming_image_vae_bf16.safetensors` | 253,816,696 | `7f5bed402dc8c77dc2e0ab1929a85d4df433b7cf7b599dfa8c353da98db0b90a` |

No Comfy-Org 0.2 Design-only bf16 text encoder exists; `layer_bf16` is the only 0.2 bf16 one. Upstream
`inclusionAI/Ming-Image-0.2-Design` ships a different VAE file (`vae/diffusion_pytorch_model.safetensors`, 253,817,336
bytes, sha256 `06520463778e64dca1039c7447890065ee220bc408d15412182e5c3e06f304f1`) and an unfused `mllm` (7 shards),
`connector` (2 shards), `transformer` (5 shards) and `mlp`.

Local `E:\Models\Ming-Image`: `diffusion_models/ming_image_0.2_design_int8_convrot.safetensors`,
`text_encoders/ming_image_0.2_ling_mini_2.0_w4a8.safetensors`, `vae/ming_image_vae_bf16.safetensors`.

## Task defaults (upstream `infer.py`)

| Task | Working resolution | Steps | CFG | Source |
|---|---|---|---|---|
| Text-to-image | 1024 or 2048 (default 2048) | 12 | 1.0 | `infer.py:65-71` help text |
| Image edit | 1024 | 12 | 1.0 | upstream `infer.py` |
| Layer decomposition | 512 or 1024 (default 1024) | 12 | 2.0 | `infer.py:65-71`, `num_layers + 1` frames |

## Sampling (upstream)

- Timestep: `timestep = (1000 - timestep) / 1000` (`diffusion/pipeline.py:563`). Model output is negated before the
  scheduler step (`:669`).
- `image_seq_len = (latent_H // 2) * (latent_W // 2)` (`:525`). At 1024² this is 4096, so the 1.35 branch applies at
  1024² and 2048².
- `mu` (`:531-537`, `calculate_shift` at `:73-83`, base 256 → 0.5, linear):
  - below 4096: `mu` interpolates linearly from 0.5 at 256 tokens to 1.15 at 4096 (512² gives mu ≈ 0.63);
  - at or above 4096: `max_shift` 1.35 and `max_image_seq_len` = the actual length, so `mu` = 1.35 exactly.
- **Scheduler shift**: `diffusion/generator.py:214` sets `use_dynamic_shifting = True` on the scheduler that the pipeline
  uses (`:221`). With dynamic shifting diffusers applies `time_shift(mu, 1.0, sigmas)` and skips the static
  `shift = 6.0` formula (`diffusers.schedulers.scheduling_flow_match_euler_discrete.set_timesteps`, diffusers 0.35.1
  on host). The checkpoint's `shift` 6.0 is **not** applied on this path. The earlier draft of this document said it
  was; that is corrected here. `time_shift` type (diffusers default exponential) is not set in `scheduler_config.json`
  and was not checked against the 0.36 source (open).
- `sigma_min` = 0 (`:538`).
- Seed 42 by default; noise is float32 from a CPU generator (upstream, not run).
- CFG applies only above 1.0: `pos + s·(pos − neg)`. The negative is zeros for both conditioning streams
  (upstream, not re-verified in this pass).
- `cfg_normalization` default off; `cfg_truncation` default 1.0; a non-default `image_gen_image_cfg` and audio input
  are refused upstream (upstream, not re-verified).
- Upstream validation hardware: one 80 GiB CUDA GPU. Not evidence for 24 GB.

## Layer decomposition (upstream)

- Design-Layer returns frame 0, the full-canvas composite, then frames 1..N (`infer.py:451, 460`).
- `_save_outputs` (`infer.py:246-260`) skips frame 0 and writes `layer_{i:02d}.png` for the others in frame order.
- Layer order in `ImageResult.Layers`: frame order as produced. The "back to front" wording in the earlier draft is
  not supported by upstream code. **Open**: confirm the semantic order on a real Design-Layer run.

## Engine gaps

1. **BailingMoeV2 config factory and key mapper**: new. Fields as in "Configs".
2. **Router selection**: `SplitFeatureRouting` (`_routerW2`) sums two sigmoid scores and is not MultiRouter. Upstream
   `MultiRouter` (`modeling_bailing_moe_v2.py:775-815`) computes `gate`, `image_gate` and `audio_gate`, selects one
   per row by token mask (image rows use `image_gate`, others `gate`), and keeps each router's own expert bias. A
   per-row router mode is needed.
3. **Group masking**: the engine's group-limited router masks dropped groups with `0`
   (`src/HartsyInference.LLM/Transformer/MoeFeedForward.cs:1551-1560`, comment "masked to 0 outside kept groups (HF
   masked_fill)"). DeepSeek-V3's official source and BailingMoeV2 both use `-inf`. The `MoeConfig` value must be
   configurable, `-inf` for BailingMoeV2, and the comment corrected in PR 1.
4. **Connector wiring**: bidirectional attention in `GenericTransformer` (causal today), query-token injection
   (`query_tokens`, `[256, 2048]`), the layer taps (5, 12, 20), `proj_in` (2048 → 1536), `proj_out` (1536 → 2560), and
   `proj_directvlm` (6144 → 3840).
5. **DiT**: `ZImageTransformer` with a zero-masked padding mode, a key mask through the refiners, and the second caption
   stream. The bf16 converter names (`all_x_embedder.2-1`, `all_final_layer.2-1`) were recorded in the earlier draft and
   were not re-read in this pass.
6. **VAE**: 4-channel decoder output, 4-channel encoder input, and the tile accumulator channel count.
7. **Quantisation**: stacked experts `[256, out, in]` are not accepted by `DequantW4A8` in 3-D form; flattening first
   works (earlier finding, not re-run). Fused-QKV row slicing is refused for every quantised format today.

## Feature matrix

Status: **M1** = milestone 1 (0.2-Design T2I with RGBA, int8 and w4a8, CLI, API, SwarmUI); **Later n** = milestone n
from the plan; **Refused** = named `NotSupportedException` with no implementation planned in this series.

| Feature | Status | Notes |
|---|---|---|
| Text-to-image, 0.2 Design | M1 | Phases 1–4 |
| RGBA output (alpha into `ImageResult.Alpha`) | M1 | Upstream alpha path not yet read for the decoded output (open) |
| Text encoder int8 ConvRot | M1 | Pairing per SwarmUI |
| Text encoder w4a8 | M1 | Flattened experts |
| DiT int8 ConvRot | M1 | Existing int8 path |
| DiT bf16, text encoder bf16 | Later 4 | Quants and LoRA milestone |
| Edit (reference image) | Later 1 | Vision tower, `linear_proj`, 4-channel VAE encoder |
| Layer decomposition, rigging, bounding-box | Later 2 | Learned padding, multi-frame, CFG 2.0 |
| 0.1 releases | Later 3 | Resolver manifest |
| LoRA | Later 4 | `LoraStack` with a real file |
| Vulkan | Later 6 | 3060 run |
| CPU | Later 6 | Tiny-config parity in M1 (fixtures); full checkpoint run or named refusal later |
| CUDA | M1 | 4090 only, through the coordinator |
| Low VRAM / streaming | Later 5 | `IStreamableDenoiser`, budgets on 12 GB |
| Prompt enhancement (companion model) | Refused | Out of scope |
| Audio input | Refused | Upstream refuses it |
| Non-default `image_gen_image_cfg`, `cfg_normalization`, `cfg_truncation` | Refused in M1 | Named refusal unless implemented |

## Fixtures

`tools/ming-reference/make_tiny.py` runs on host Python 3.12 (`python -I`, no installs) and writes both fixture sets.
Generated, rerun checked: the second run reproduced all 99 fixture files byte for byte.

Library shims (only where the installed library lacks the pinned module; each recorded in `meta.json`):
- `transformers.modeling_rope_utils`, verbatim from transformers `v4.57.1` (RoPE init only).
- `AutoencoderMixin`, verbatim from diffusers `v0.36.0` `vae.py` (enable/disable flag setters, no math).

Not shimmed: upstream `diffusion/transformer.py` attention calls `dispatch_attention_fn(..., backend=, parallel_config=)`,
a diffusers 0.36 signature. Shimming it would replace attention math, so the DiT forward is a re-implementation
(`tools/ming-reference/dit_reference.py`, cited line by line). Its weights are the upstream `DiffusionTransformer`
state dict. Its outputs are labelled "re-implemented, not upstream-executed".

Reference status per fixture (also in each `meta.json`):
- BailingMoeV2 (hidden states, positions, router picks, labels, gen mask): upstream-executed.
- Connector: wiring from `modeling_bailingmm2.py:751-760`, run on a Qwen2 from the installed transformers 4.41.0. The 4D mask is zeros (inverted form), equivalent to upstream's ones. A check shows the connector is bidirectional.
- Directvlm: re-implemented from `modeling_bailingmm2.py:716-734`. Labels come from upstream `append_input_ids_with_multiscale_learnable_tokens`. RMSNorm is the installed diffusers 0.35.1 class.
- DiT: re-implemented (above). Two cases: caption 256+32=288 (on a multiple of 32) and 256+20=276 (pads to 288).
- Schedule (sigmas, timesteps, model time): `calculate_shift` verbatim from `pipeline.py:73-83`; installed diffusers 0.35.1 FlowMatch with `set_timesteps(12, mu=...)` (pinned 0.36.0 not installed).
- VAE decode: upstream-executed with the shim; the latent scaling is not applied in the fixture.

Sizes: LLM set 6.6 MB (hidden states for all 21 taps 2.9 MB, weights 2.8 MB), diffusion set 2.7 MB. Total 9.3 MB, above the "few MB" target. Halving the hidden-state files to float16 would save about 1.5 MB.

Layout (for PR 1 and PR 3a):
- `tests/HartsyInference.LLM.Tests/Fixtures/Ming/`: BailingMoeV2 tiny config, per-layer hidden states, MultiRouter with
  `gate` and `image_gate`, mixed text and image rows, partial rotary, Q/K norm, connector bidirectional run, directvlm
  stream with masked rows, `meta.json` (shapes, dtypes, upstream SHA `041945f5c36d20cbf0fc6debc0a810a747e19644`).
- `tests/HartsyInference.Diffusion.Tests/Fixtures/Ming/`: DiT with `zero_masked` padding and both caption streams at
  lengths on and off a multiple of 32, full sigma and timestep arrays at 1024² and 2048², tiny 4-channel VAE decode,
  `meta.json`.

## Open questions

- Semantic order of Design-Layer frames (see "Layer decomposition").
- `time_shift` type for the scheduler path (see "Sampling").
- Decoded output and alpha: how upstream produces RGBA (not read in this pass).
- The earlier draft's claim that 0.2 and 0.1 bf16 files match in keys and metadata: only the int8 DiT and w4a8 text
  encoder were compared.
- DiT activation memory at 2048² on a 24 GB card: not measured.

## Licence

MIT (model card and repo `LICENSE`). No gated files.
