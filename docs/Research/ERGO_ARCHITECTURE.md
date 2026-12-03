# Amazon Ergo architecture

Snapshot of 2026-12-03. Pins, licence terms, the constants the config and checkpoints carry, and the key map. The code is `src/HartsyInference.LLM/Models/Ergo/`;
status is in [MODEL_STATUS_LLM.md](../Checklists/MODEL_STATUS_LLM.md). Statements of maths are "as `modeling_ergo.py` computes it" at the pinned transformers release.

## Sources and pins

| What | Pin | URL |
|---|---|---|
| MXFP4 checkpoint (the one that can run: 626 GB, 65 shards) | Amazon-FMR/Ergo @ `746d7568105afa62f08e88f7632cef007897e1be` (modified 2026-12-02) | https://huggingface.co/Amazon-FMR/Ergo |
| BF16 checkpoint (2.2 TB, 65 shards; the one transformers loads) | Amazon-FMR/Ergo-bf16 @ `173c7520f36aca27fd694aeb5835c42b1a182827` | https://huggingface.co/Amazon-FMR/Ergo-bf16 |
| MXFP8 checkpoint (**not supported**) | Amazon-FMR/Ergo-mxfp8 @ `b6194d88041d5270a533cafe46c3855cdc378edb` | https://huggingface.co/Amazon-FMR/Ergo-mxfp8 |
| DSpark draft model (**not supported**, 3.2B, 5 layers, for speculative decoding) | Amazon-FMR/Ergo-dspark @ `dd6ea892381880c614a3b6167efb37ebd6dc781f` | https://huggingface.co/Amazon-FMR/Ergo-dspark |
| **Reference modelling code** | huggingface/transformers `src/transformers/models/ergo/` added by PR #51575 (`b5345886ab5aeb7e58397a928ca225633a2f4b0c`, 2026-12-01); pin the release **v5.25.0** = `100a003cfc8854ef2d743c259304ae05d4b97b1e` | https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/ergo |
| Announcement | "Introducing Amazon Ergo", Amazon Frontier Model Research, 2026-12-01 | https://www.aboutamazon.com/amazon-ergo |

The Hub org is `Amazon-FMR`, not `amazon`. The Python references of this repo run `pip install` of the pinned release inside `hartsy-ref:cpu`; fixtures are never built against a moving `main`.
Committed evidence: `tests/HartsyInference.LLM.Tests/Fixtures/Ergo/` holds both configs, `generation_config.json`, `tokenizer_config.json`, `chat_template.jinja` and the header
inventories `mxfp4.tensors.json.gz` / `bf16.tensors.json.gz` (every tensor's name, dtype, shape and byte size, read by HTTP Range; no weight data). `ErgoWeightMapTests` pins their provenance and hashes.

## Licence (Amazon Ergo Open-Weights License; `LICENSE.md`, 6,416 bytes, sha256 `8d5d4e7d…354fb9`, identical in the MXFP4 and BF16 repos)

Free of charge to use, run, deploy, copy, fine-tune, modify, merge, publish, distribute, sublicense and sell, including commercially, on these conditions:

1. The licence is included in all copies of the Model.
2. Use complies with law and with the **Acceptable Use Policy** (Exhibit A, dated 2026-12-01): no illegal or fraudulent use, disinformation, privacy violations, violence or self-harm,
   harm to minors, harassment, attacks on systems, IP infringement, spam, or circumventing safety measures. The Responsible AI part obliges the licensee to deploy with guardrails
   suited to the use case, to disclose the risks to end users, not to serve under-18s, not to use it for EU AI Act prohibited practices or Article 6 high-risk uses, and to add human
   oversight and testing for consequential decisions (health, legal, financial, employment, benefits).
3. **Model as a Service (MaaS)**: if the licensee or an affiliate runs a MaaS business (giving third parties access to inference or fine-tuning by API or hosted endpoint where they control
   the inputs and receive the outputs) and group gross revenue exceeds **US$20 million** in any 12 months, a separate written agreement with Amazon is needed before offering the Model.
   Not covered: internal use, research, any commercial activity that is not MaaS, and using the Model as a component of the licensee's own product that is not itself MaaS.
4. No use to reverse engineer or reconstruct the training data.
5. Provided as is; liability disclaimed (5, 6). "Amazon" is Amazon Media EU S.à r.l. for licensees in the EEA, Switzerland or UK, otherwise Amazon.com Services LLC.

There is no territory clause. Catalog text: "Amazon Ergo Open-Weights License (free incl. commercial use; Acceptable Use Policy applies; MaaS operators above US$20M revenue need a separate
agreement)". Hosting Ergo behind a Hartsy API for third parties is the MaaS case; the engine and the CLI run on the user's own hardware are not.

## Architecture constants (config.json of both repos; the BF16 one has no `quantization_config`)

Class `ErgoForCausalLM`, `model_type` `ergo`. 1.1T parameters, about 55B active per token.

- Stack: 64 layers, hidden 8192, vocab 262,144, untied head, `rms_norm_eps` **1e-12** (every norm, the QK norms included), `max_position_embeddings` 1,048,576.
- **Attention**: GQA 64 query / 8 KV heads, `head_dim` 128 (= hidden / heads), score scale `128^-0.5`, no bias, no sink, no output gate. Fused `wqkv` rows are `[q 8192 | k 1024 | v 1024]`.
  Per-head RMSNorm with learned weights `[128]` on Q and K before RoPE. Layer `i` is **global with no position embedding** when `(i + 1) % 4 == 0` (layers 3, 7, ..., 63: 16 of them);
  every other layer is **sliding**: the last 512 keys, its own position included (`kv_idx > q_idx - 512`, the engine's `SlidingWindow` meaning), with **interleaved-pair** RoPE (`x[..., ::2]`, `x[..., 1::2]`,
  cos repeated pairwise), theta 1e6, full head width, angles in float64. `global_attention_scale` is null (set, it would scale global-layer Q and K by its square root; refused).
- **Block** (sandwich + learned residual gate): `residual = x; h = input_norm(x)` (F32) `-> BF16 -> branch -> post_norm(h as F32)`, then
  `x = σ(w)·h + sqrt(1 + σ(w))·exp(-0.5·softplus(w))·residual` with `w` the per-channel `*_residual.scale` (F32 `[8192]`, no temperature, no floor). The same for the FFN with `ffn_norm` / `post_ffn_norm`.
  `exp(-0.5·softplus(w)) = sqrt(σ(-w))`, so the residual weight equals Muse Spark's `sqrt(σ(-w)(1 + β))` at temperature 1 without its 1e-3 floor.
- **Dense FFN** (layer 0 only, `num_dense_blocks` 1): `down(relu²(up(x)))`, width 32,768, ungated.
- **MoE FFN** (layers 1-63): router `gate_kernel` (BF16, used as an FP32 linear), `scores = sigmoid(logits)`, top-8 of `scores + router_bias` (selection only), weights
  `scores[sel] / (sum + 1e-20) × 2.8284271247` (`√8`). Each routed expert is ungated: `y = relu²(x @ up_e) @ down_e` (width 4096). **Per-route expert norm**:
  `y = rms_norm(y, weightless, eps) × expert_output_norm.scale[e]` (`[256, 8192]`), then the routing weight. **Shared expert** (width 8192, ungated relu²): `rms_norm(down(relu²(up(x)))) × shared_expert_output_norm.scale`,
  added to the routed sum. No shared-expert gate. `moe_expert_output_rms_norm` in the config is not read by the modelling code (the norms always run).
- **Precision of the reference**: embeddings and the residual stream are F32; each branch input is cast to the branch weight dtype (BF16) after its pre-norm; post-norms, the gate, the router and
  the final head output are F32. `output.weight` is stored **BF16**, `tok_embeddings.weight` F32.
- Not read: `model_flavor` ("55b"), `source_tp_size`, the token ids, `intermediate_size` (equals `moe_intermediate_size`; the reference config has no such field).

## Checkpoint layout (65 shards; read from the safetensors headers)

| Shard | Content | MXFP4 repo | BF16 repo |
|---|---|---|---|
| 1 | `tok_embeddings.weight` F32 `[262144, 8192]` 8.59 GB, `output.weight` BF16 `[262144, 8192]` 4.29 GB, `norm.weight` | 12,884,934,656 B | same |
| 2 | layer 0 (dense) | 1,375,929,344 B | same |
| 3-65 | layers 1-63 (MoE), one layer per shard | 9,710,045,184 B each | 34,942,978,048 B each |
| total tensor bytes | | 625,993,710,592 (1,275 tensors) | 2,215,668,481,024 (1,149 tensors) |

One MXFP4 MoE layer: `up_proj` and `down_proj` 4,294,967,296 B each (**exactly 2^32**), their `_scale` 268,435,456 B each, `wqkv` 167,772,160, `wo` 134,217,728, shared up and down 134,217,728 each,
`expert_output_norm.scale` 8,388,608, `gate_kernel` 4,194,304, and 14 small F32 vectors.

| Key (native) | dtype / shape (MXFP4 repo) | Notes |
|---|---|---|
| `layers.N.attention.wqkv.weight` | BF16 `[10240, 8192]` | `[out, in]`; transformers: `self_attn.qkv_proj` |
| `layers.N.attention.wo.weight` | BF16 `[8192, 8192]` | `self_attn.o_proj` |
| `layers.N.attention.{q_norm,k_norm}.weight` | F32 `[128]` | |
| `layers.N.{attention_norm,post_attention_norm,ffn_norm,post_ffn_norm}.weight` | F32 `[8192]` | `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm` |
| `layers.N.{post_attention,post_ffn}_residual.scale` | F32 `[8192]` | `attention_residual_gate.weight`, `feedforward_residual_gate.weight` |
| `layers.0.feed_forward.{up,down}.weight` | BF16 `[32768, 8192]`, `[8192, 32768]` | `[out, in]` |
| `layers.N.feed_forward.gate_kernel` | BF16 `[8192, 256]` | **`[in, out]`**; transformers transposes to `mlp.gate.linear.weight` |
| `layers.N.feed_forward.router_bias` | F32 `[256]` | `mlp.gate.e_score_correction_bias` |
| `layers.N.feed_forward.expert_output_norm.scale` | F32 `[256, 8192]` | `mlp.experts.post_expert_norm.weight` |
| `layers.N.feed_forward.shared_{up,down}_proj` | BF16 `[8192, 8192]` each | stored **`[in, out]`**; square, so only the conversion map fixes it |
| `layers.N.feed_forward.shared_expert_output_norm.scale` | F32 `[8192]` | `mlp.shared_experts.norm.weight` |
| `layers.N.feed_forward.up_proj` | U8 `[256, 4096, 4096]` + `up_proj_scale` U8 `[256, 4096, 256]` | MXFP4, **out-major** `[E, out, in/2]`, scale per 32 inputs |
| `layers.N.feed_forward.down_proj` | U8 `[256, 8192, 2048]` + `down_proj_scale` U8 `[256, 8192, 128]` | MXFP4, out-major |
| (BF16 repo) `up_proj` / `down_proj` | BF16 `[256, 8192, 4096]` / `[256, 4096, 8192]` | **in-major** `[E, in, out]`; no scale tensors |

Every key of both repos is mapped; **none is ignored and none is rejected** (the keys carry no MTP, vision or rotary buffers). `ErgoWeightMap.Check` reports a key outside this list as unmapped, a
missing one, and any shape or dtype difference; the two layouts reject each other's inventory.

## Tokenizer and chat template

- `tokenizer.json` (33,604,895 B, sha256 `c93b11a3…8282`) and `tokenizer.model` (4,584,257 B, sha256 `8146667a…5431`; SentencePiece). BPE, 262,144 ids, 549,662 merges, `byte_fallback` true, normalizer
  `Replace(" " -> "▁")`, `pre_tokenizer` null, decoder `Replace("▁" -> " ") + ByteFallback + Fuse`. 249 added tokens: 105 special, not normalized (`<pad>`, `<eos>`, `<bos>`, `<unk>`, the `<ctrl0>`..`<ctrl100>` family, ...) and 144 ordinary, **normalized**
  (matched on the `▁`-text: `<mask>`, `<2mass>`, `[@BOS@]`, `<start_of_turn>`, `<end_of_turn>`, and runs of newlines and spaces, ids 4-6 and 106-246). `<pad>` 0, `<eos>` 1, `<bos>` 2, `<unk>` 3, `<ctrl0>`..`<ctrl4>` 7..11, `<ctrl100>` 248. `add_bos_token` false.
- `tokenizer_config.json`: `eos_token` `<ctrl100>`, `sanitize_control_tokens` true (control literals in user text are not encoded as control tokens), and a `response_template` giving the
  anchors: assistant starts `Assistant<ctrl0>`, reasoning `<ctrl1>..<ctrl2>`, tool calls `<ctrl3>..<ctrl4>` (JSON), content closes on `<ctrl100>` or `<eos>`.
- `chat_template.jinja` (5,978 B): turns `Label<ctrl0>…<ctrl100>` joined by `\n`, labels System / User / Assistant / CodeExecutor (tool), a default system prompt when none is given, tool definitions appended to the
  first system turn as JSON, every assistant turn carries `<ctrl1>reasoning<ctrl2>content`, tool calls as `<ctrl3>{"name":…,"arguments":…}<ctrl4>`. The generation prompt is `\nAssistant<ctrl0><ctrl1>`, plus `<ctrl2>`
  when `enable_thinking` is false. The template uses `dict(a, **{k: v})`, `selectattr('role', 'in', [...])`, `map(attribute=)`, `unique`, `tojson(ensure_ascii=false, separators=…)`, namespaces, macros and loop controls.
- `generation_config.json`: temperature 1.0, top_p 0.99, `eos_token_id` [1, 248], `max_new_tokens` 131,072.

## What the engine reuses and what it lacks

Reused: sandwich norms with the residual join, sliding/global schedule with NoPE globals, interleaved RoPE, learned QK norm, the dense ungated relu² FFN, sigmoid routing with a selection bias, packed MXFP4 linears
on CPU, CUDA and Vulkan, layer split over `LlmPlacement`.

Added as parameterized extensions of those owners (not a per-model forward), with the defaults unchanged for every earlier model:
- `MoeConfig.GatedRoutedExperts` / `GatedSharedExpert` (false: `down(act(up(x)))`, no gate tensor; `PackedMxfp4Expert.Gate` is then null) and `SharedExpertOutputNorm` (a learned RMSNorm on the shared expert's output).
- `MoeConfig.ExpertOutputNorm` (`None`, Muse Spark's `ScaleThenRms`, Ergo's `RmsThenExpertScale` with an `[experts, hidden]` weight; the old `PostExpertNorm` flag is `ScaleThenRms`).
- `MoeConfig.RenormConvention` (`MaxClamp` as before, `AddEpsilon` for `sum + 1e-20`, also passed to the device router).
- `ResidualGateWeights.Resolve(gate, temperature, alphaSquaredFloor)` shared with Muse Spark (0.3 / 1e-3); Ergo is 1 / 0.
- Refusals by name: ungated experts and the per-expert norm are refused on expert offload, the host expert runtime and the device-routed paths (which report ineligible instead of throwing); expert-parallel rows (`ApplyLocalExperts`) carry their expert id and run.

Still missing (later phases): installing packed experts in `GenericTransformer` with their scale tensors preloaded, `long` element counts on the CUDA weight-cast path (the head is 2^31 elements, each packed stack 2^32 bytes),
a SentencePiece-style tokenizer with normalized added tokens, the Jinja constructs above, the control-token reasoning and tool markers, and an HF-directory path into layer split with a byte-weighted fit check (layer 0 is 1.38 GB,
every other layer 9.71 GB).

## Not supported

MXFP8 and DSpark (separate repos, see the pins); LoRA (none exist); GGUF (no converter upstream); image input (text only); the BF16 checkpoint at real size (2.2 TB; its layout is read for tiny fixtures only).
A real-weight CPU or Vulkan run is not planned; the 1M-token context is never allocated (a context limit is enforced at load).

## Verified against the real weights (phase 8)

Read at the pinned revisions (`Amazon-FMR/Ergo` @ `746d7568`, `Amazon-FMR/Ergo-bf16` @ `173c7520`); transformers at `b5345886`.

**Packing** (`tools/ergo-reference/check_packing.py`, HTTP range reads of one expert of layer 1 from both repos, `up_proj` and `down_proj`, experts 0 and 137). The MXFP4 expert is dequantized under each hypothesis and compared with the BF16 expert, and the BF16 expert is requantized (round to nearest E2M1 under the stored scale) and its nibbles counted:

| | low nibble = even column | high nibble first |
|---|---|---|
| up_proj nibble match, experts 0 / 137 | 0.9954 / 0.9953 | 0.0943 / 0.0912 |
| down_proj nibble match, experts 0 / 137 | 0.9989 / 0.9975 | 0.6011 / 0.2857 |

Result: the low nibble holds the even column; a scale byte `s` means `2^(s−127)` (bias 126 gives a relative error above 1); the packed stack is `[E, out, in/2]` with `out`-major rows and the scales are `[E, out, in/32]`; the BF16 repo holds the same matrices in-major (`up_proj` `[E, hidden, moe]`, `down_proj` `[E, moe, hidden]`). This is exactly the convention `Mxfp4LinearReference` reads, so the engine reads Amazon's bytes unchanged. The residual 0.1 to 0.5 % of nibbles are rounding ties between the two repos' quantizers.

**Real layers** (`tools/ergo-reference/layer_stream.py`, `ErgoRealLayerTests`): layers 0 (dense ReLU² FFN, width 32768; shard 2), 1 (sliding-window MoE: 64 heads, 8 KV heads, head_dim 128, 256 experts, top-8; shard 3, 9,711,093,768 bytes) and 3 (the first global NoPE layer; shard 5) loaded from the real MXFP4 checkpoint (SHA-256 of each shard matches the catalog) through the engine, against transformers' own `ErgoAttention`, norms, residual gates, router and shared expert loaded with the same weights and only the routed experts that 5 random positions select dequantized (float32 throughout):

| layer | backend | largest difference | against a largest value of | cosine |
|---|---|---|---|---|
| 0 (dense) | CPU (F32) | 5.3e-5 | 50.18 | 1.00000000 |
| 1 (sliding MoE) | CPU (F32) | 1.5e-5 | 46.67 | 1.00000000 |
| 1 (sliding MoE) | CUDA, RTX 3060, default GEMMs | 1.1e-2 | 46.67 | 0.99999997 |
| 3 (global NoPE MoE) | CPU (F32) | 1.5e-5 | 16.74 | 1.00000000 |

This covers the real shapes and values the tiny model cannot (the real BF16 matrices' numbers, the router, 2^32-byte stacks viewed in place) for the three layer kinds. The BF16 matrices are read and widened to float32 for these runs (`WidenToF32`); the engine's unwidened BF16 path on real matrices was not run here, and no activation-rounding mode that mimics a BF16 reference exists. It does not cover the embedding and head (the layer-range loader fills them with NaN stand-ins), a run across several layers, or the other 60 layers (assumed to use the same writer).
