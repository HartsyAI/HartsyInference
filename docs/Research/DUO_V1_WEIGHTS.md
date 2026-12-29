# Duo v1 weights and protocol

MiniMax-H3 Ref2VA with a rank-128 realization LoRA. Reference `inclusionAI/Duo`
@ `068e357ede2bdea233b408645301e522f560da73` (2026-12-04), mainline streaming, excluding serving-branch
extensions. See [numerical evidence and release runs](../Checklists/Parity/Duo.md) and
[video status](../Checklists/MODEL_STATUS_VIDEO.md) for scope.

## Pins and Duo-specific files

Check the Hugging Face LFS identities below. A LoRA-only release needs the causal base's backbone and codecs.

| Repo @ revision | `realization/dcp/__0_0.distcp` sha256 (2,784,751,539 B) | `.metadata` sha256 |
|---|---|---|
| `inclusionAI/Duo-1.0-causal-base` @ `345945e9` | `36a14c91142a15321d0d1e40257afb8ab4ddf1c5eddbb8723eca18d83d0620e1` | `e0a1e8802adb2fde9ddb6231056fca479a683014cad387ca39f8fc4f8f6cfd0e` (206,259 B) |
| `inclusionAI/Duo-1.0-distill` @ `2ac57adb` | `27b0188a15d7d52872db0005022c9737c3b128fdde9df360237aa0798a165bd4` | `4ca08a328ea6ecc19490bd16605164d07dd9d8dcd7d3b0774c4d9358349be10a` (207,733 B) |
| `inclusionAI/Duo-1.2-causal-base` @ `d65767bc` | `05332963e83056c3b3352329fdd55e84fb46881170f7889ddebf7ce7eede88a7` | same as 1.0 causal |

## Distributed checkpoint format

`.metadata` is a pickle of dataclasses (`Metadata`, `TensorStorageMetadata`, `ChunkStorageMetadata`, `MetadataIndex`, `_StorageInfo`); upstream's README warns it is unpickled before any check. `DcpMetadataUnpickler` interprets it with an allow-list and never calls anything.
`__0_0.distcp` is one standalone `torch.save` ZIP per tensor, found at `(offset, length)` in `storage_data`. The released file has 635 tensors and 695,937,536 elements (read with this reader from the real `.metadata` of the 1.0 causal and 1.0 distill repos on 2026-11-24, both 635 tensors and 317 LoRA modules, all mapped; the guarded tests `HARTSY_DUO_DCP_DIR` repeat it).
Keys are `models.<family>.<module>.lora_{A,B}.default.weight` with the diffusers module names, plus an unused `role_embeddings.weight`. Upstream resolves the family from the manifest (`generator`); the first research pass read `student` for the base. `DuoLoraSource.FromDcp` takes the one prefix that carries LoRA tensors.

## Layout traps

- **Fused qkv.** Backbone shards store `blocks.N.attn.qkv_proj.weight [21504, 5376]` per head (`[head0: q k v, head1: q k v, ...]`, each 128 rows). The engine reads `[Q; K; V]` blocks, as upstream does after `reorder_interleaved_qkv`. Feeding the raw shards to `MiniMaxH3CheckpointConverter` loads without error and gives wrong output; `DuoQkvLayout` and `DuoRepacker.MergeBackbone` reorder.
- **Token refiner.** Upstream's `load_original` applies the qkv reorder to every key ending in `.attn.qkv_proj.weight`, so `token_refiner.blocks.N` is reordered the same way as `blocks.N` (`duo/models/realization/modules/weights.py` @068e357). The repack does the same, and a test covers it. A wrong `--heads`/`--head-dim` pair is refused before any shard is written, by checking the qkv rows and each block's `q_norm` length. A fused qkv bias in per-head order is refused, since only weights are reordered.
- **fc1.** Backbone `mlp.fc1` is `[gate; value]`; the LoRA's `ff.net.0.proj` B is `[value; gate]` (diffusers `SwiGLU`), so B's halves swap on merge.
- **Merge numerics.** Upstream merges `local.add_((B @ A * scale).to(local.dtype))`: delta in F32, rounded to the weight dtype, added in that dtype. Two BF16 roundings, nearest even. The engine's `Tensor.CastTo(BF16)` truncates, so the merge has its own rounding. Scale is `alpha / rank` per module (released: 128 / 128).
- **Module map.** `transformer_blocks.N.attn.to_{q,k,v}` to rows of `blocks.N.attn.qkv_proj`; `attn.to_out.0` to `attn.out_proj`; `ff.net.0.proj` to `mlp.fc1`; `ff.net.2` to `mlp.fc2`; `token_refiner.refiner_blocks.N.*` to `token_refiner.blocks.N.*`; `proj_in`, `audio_proj_in`, `context_embedder`, `proj_out`, `audio_proj_out` to `video_patch_proj`, `audio_patch_proj`, `condition_proj`, `final_layer.video_out`, `final_layer.audio_out`. Weights that are F32 in the backbone (patch projections, heads) merge without rounding.

## AdaLN tables

Modulation depends on the scalar time and the row's modality only (`index = time_index * 3 + tag`, tags video 0, text 1, audio 2). Upstream feeds unscaled `t` in `[0, 1]`, a cos-first sinusoid, the time embedder in F32, then `silu` and the BF16 `adaln_proj`. For a fixed schedule the 13.0B-parameter per-block `adaln_proj` layers reduce to `blocks.N.adaln_proj.table [times * 3, 6 * hidden]`; 5 times (distill) are about 97 MB, 51 (causal) about 1 GB in F32. `DuoAdalnPrecision.Bf16Reference` rounds `silu` of the F32 embedding to BF16, accumulates the product in double, then rounds to F32 and to BF16; `F32` is the engine's linear. **Unverified that this is upstream's rounding:** it was read from upstream's code, never compared against an upstream dump, and it would differ if upstream casts the embedding to BF16 before `silu`.
`DuoSchedule.Grid` is upstream's `grid` (`schedulers/flow.py` @068e357): `t = linspace(0, 1, points)` then `1 - shift * (1 - t) / (1 + (shift - 1) * (1 - t))`, in torch's default float32. Noisy blocks take `grid[step]` as their time and committed chunks 1.0 (`pipelines/inference.py`, `streaming.py`); the training layout uses a 0.999 placeholder for clean rows, which inference does not. AdaLN rows are `time_id * 3 + tag` into the distinct-times vector (clean slot first). The transformer finds each forward time's table rows by exact bits (tables and sampler both take their times from `DuoSchedule.Grid`), never by nearness, and refuses a time the tables lack.

The Duo forwards read these tables in place of the block `adaln_proj` (`MiniMaxH3Transformer.UseDuoAdalnTables`); the final layer's `adaln_proj` (58 MB) still runs as a linear. The recipe takes `realization/adaln_tables/duo_adaln_tables.safetensors` (a `DuoRepack tables` output) when the release has it, else computes the stage's grid at load from the block `adaln_proj` with `Bf16Reference` rounding, then drops those weights. A table file must record `Bf16Reference` precision and the identity of the backbone the weights come from (`backbone_identity`: the sha256 of its `model.safetensors.index.json`, else its shard names and sizes). The tables hold the release's grid (51 causal times, 5 distilled). Only step counts whose F32 grid lies on that grid bit for bit can run, and F32 rounding, not divisibility, decides which: at shift 1 the causal releases take 1, 2, 5, 25 and 50 steps (10 is refused); the distilled release at shift 5 takes 1, 2 and 4. The run check refuses any other count and names the ones that fit; a service-bound plan runs it before the weights load.

Rebuild older tables missing `backbone_identity` with `DuoRepack tables --precision bf16`.

## Engine recipe

- Place `realization/dcp`, the 13 Ref2VA shards in `realization/backbone`, `codec/video_vae/model.safetensors`
  and `codec/audio_vae/diffusion_pytorch_model.safetensors` under one release. Only the LoRA is catalogued.
- `realization/merged` can hold a `DuoRepack merge` output. Match the manifest against the **data file** hash
  (both causal releases share metadata), family (`models.student.` causal or `models.generator.` distilled),
  rank = alpha, per-head QKV and exact shard list and sizes. `--drop-adaln` requires matching tables.
- `DuoRepack quantize --merged <dir> --out <empty-dir>` takes that dropped-table merge. It stores the 50 blocks'
  QKV, output, fc1 and fc2 in ConvRot I8 with F32 per-row `.weight_scale [rows,1]` and `.comfy_quant`
  (`int8_tensorwise`, default group 256). Other tensors retain their dtype. ModelOpt FP8 `3198ac8a` instead uses
  per-channel weight scales, dynamic activations and BF16 AdaLN projections.
- Per run, supply little-endian F32 files via `manifest.json` with `steps`, `shift`, `sharedText` and each block's
  `bodyText`, `noiseVideo`, `noiseAudio`. For distilled only, add `steps - 1` ordered draws of `renoiseVideo` and
  `renoiseAudio`. Choose one reference, `referenceVideo` rows, `referenceImage` PNG/JPEG or one request image.
  The prompt is empty. The seed has no effect. Use 17 frames per block, 24 fps and dimensions divisible by 32.
  HTTP resolves the run directory under the models root.

```sh
hartsy video -m duo-v1-causal --model-path "/models/Duo-1.0-causal-base" \
  --duo-run-folder "./run" --duo-window-frames 34 --frames 34 -o "./out"
```

Portrait preprocessing follows `StreamingVideoCodec.encode_reference`. Apply EXIF orientation to the folder
image, LANCZOS fit, divide by 255 and use ImageNet normalization. Encode in exact F32 (256 tiles, overlap ≥64),
normalize the posterior mean with the YAML statistics and round to BF16 before packing `sequence.video_rows`.

## Intent

`inclusionAI/Duo-1.0-causal-base` @ `345945e9`, adapter LFS files checked 2026-12-04.

| File | Size | sha256 |
|---|---|---|
| `intent_adapter/adapter_model.safetensors` | 84,867,880 B | `2f7de1b18f515398f3c56c35b7472c9a15033ddd7f544822c6786bf91853d021` |
| `intent_adapter/tokenizer.json` | 11,424,899 B | `08a5d3b401f178931d3c3a2e937ab8847095e407625d18806f8704f30ed474fe` |
| `intent_adapter/chat_template.jinja` | 5,292 B | `3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4` |
| `intent_adapter/adapter_config.json` | 1,054 B | `6d1515258df08d3979739a9572ee1afd08e713286b03778b52b1d14de0b27751` |
| `intent_adapter/protocol_manifest.json` | 1,813 B | `bb650b4233bb62781208bb3e59665111455a6f6ebdcc4f0390b4ebe8729c48db` |

- Resize the untied Qwen3-VL-32B base from 151936 to 151681 rows. Keep the rank-8 PEFT adapter separate.
  Add `2·B(Ax)` in F32 on q/k/v/o and the head. The four embedding replacements affect only token rows
  151676 (wait), 151677 (blank), 151679 (chunk), 151680 (speak). Verify manifest hashes and use the adapter's NFC tokenizer.
- Follow `StreamingIntent` on main. Re-render ChatML per chunk and rebuild the cache on prefix mismatch.
  Share description and cue rows. Greedily forward up to 128 tokens, taking layer 49's output before final norm.
  A reply without a leading speak commits a wait. Force waits through the first utterance, then stop on four
  unforced waits after input. The context ceiling is 262144. Reaching it ends the next chunk.
- Repeat frame 17 to 18. The video processor uses a 1024–16384 pixel budget over the clip and times each pair
  by its last frame. The live socket uses `userImage` or grey, ignoring subsequent camera frames.

## Speech

**Files.** The `speech/` files of `inclusionAI/Duo-1.0-causal-base` @ `345945e9` match `Qwen/Qwen3-ASR-1.7B` @
`7278e1e70fe206f11671096ffdd38061171dd6e5` and `Qwen/Qwen3-ForcedAligner-0.6B` @ `c7cbfc2048c462b0d63a45797104fc9db3ad62b7`. This was
checked file by file against the HF listings: LFS sha256 for the weights, git blob ids for the rest. Duo adds only a 56 B
`forced-aligner/configuration.json`.

| File | Size | sha256 |
|---|---|---|
| `speech/recognizer/model-00001-of-00002.safetensors` | 4,220,320,824 B | `a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6` |
| `speech/recognizer/model-00002-of-00002.safetensors` | 478,200,688 B | `6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc` |
| `speech/forced-aligner/model.safetensors` | 1,835,544,544 B | `47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7` |

Both checkpoints use the same vocabulary. `vocab.json` and `merges.txt` are git-blob-identical to the engine's embedded Qwen3 tokenizer files.
There is no `tokenizer.json`.

**Sources read.**
- QwenLM/Qwen3-ASR @ `7c6daf77a2421100f5fb066495372c00129d39ff` (2026-06-26): `qwen_asr/core/transformers_backend/{modeling,configuration,processing}_qwen3_asr.py` and `qwen_asr/inference/{qwen3_asr,qwen3_forced_aligner,utils}.py`.
- Duo @ `068e357`: `duo/preprocessing/speech.py` and `alignment.py`.
- transformers v4.57.6, the version the configs name: `feature_extraction_whisper.py` and `integrations/sdpa_attention.py`.
- Both `config.json` files, and the safetensors headers read by HTTP range requests (no weight data).

- Qwen-ASR 0.0.6 takes mono 16 kHz, 128 mel bins, `floor(samples / 160)` frames and a clip-wide max−8 clamp.
  Three stride-2 convolutions yield 13 tokens per 100 frames. Restart sinusoids each chunk. Eager and SDPA attend
  over the clip. FlashAttention 2 alone uses 800-frame windows, which matters past 8 seconds.
- Decode up to 1024 tokens until 151645 or 151643. `<asr_text>` (151704) survives special-token removal.
  The aligner takes bare words followed by two `<timestamp>` (151705) tokens, no chat template.
  Multiply the predicted indices by 80 ms and repair off-sequence timestamps. Japanese and Korean need
  additional segmentation. With timestamps, split at 180 s around the quietest 100 ms within ±5 s.

## Runtime traps

- Slide history before each denoise. Commit beside the same clean blocks. Default 144 frames means seven clean
  blocks plus current. The demo passes 238, and −1 retains all. Each audio block has
  `ceil(stop × 32000 / 24) − ceil(start × 32000 / 24)` samples.
- `GET /v1/native/duo/ws` opens with a `session` object using the HTTP session schema. Push PCM or typed turns.
  A recognizer is required for speech. VAD uses energy. Client endpointing takes `turn_end`. Each `chunk` event
  precedes one binary message of PNG or RGB frames followed by interleaved stereo audio. Chunk k carries block
  k−1 and `end` flushes the last. The clock advances only with work. A full output queue stalls generation.
- Budget for both denoise and decode peaks. A merged 38 GB file set that loses page-cache residency can
  re-read about 42 GB per step (RTX 4090, 2026-12-04, about 140 s cold vs 11–15 s warm). The cgroup cap's
  independent contribution is unknown. For slow Intent conversion on spinning disks, check `MADV_RANDOM`
  and parallel name-ordered access. Sequential 16 MiB file-order reads restore readahead.
- The released audio VAE is F32 (1087 tensors). `MiniMaxH3AudioVaeDecoder.Remap` borrows 134 convolution
  biases. Check conversion before using BF16 files.

## Licence

All four upstream repos ship the MiniMax H3 Community License (`license_name: minimax-h3-community-license`, `LICENSE` 17,604 B, `NOTICE` 121 B). Binding points from the research pass, §II to §V and Exhibit A:

- Rights only outside the EU, UK, Republic of Korea and the United States, for use and for distribution (§II, §V.4, Exhibit A.1). Separate licences for those territories: `https://platform.minimax.io/h3-license`.
- Redistribution only to third parties inside the territory, with the licence and `NOTICE` text beside each file, a prominent notice on modified files, and no added terms. A repack or merge of Duo is a modified Model Derivative (§I.11).
- Recipients bound to the §V restrictions, including no use of the Works or their Outputs to improve another AI model (§V.3).
- Above USD 20M yearly revenue, written authorisation; a commercial product displays "MiniMax H3" on its UI (§IV). Public machine-generated content is disclosed as such (Exhibit A.12).

**Hosting terms: not recorded.** The owner holds a separate MiniMax licence that allows hosting a repack; its terms have not been given, so the defaults above stand and nothing is uploaded. Record the licence's territory, redistribution, notice and recipient terms here before any upload, and name the repo and files for each upload.

## Open

- Released-weight DiT and adapter parity, including exact AdaLN rounding and real LoRA merge. The December 2026
  conversation runs and tiny rollout comparisons cover different cases.
- Real time and SolarX. Native decoding adds one 17-frame block of latency (0.708 s). The 20-chunk portrait run
  on a 4090 + 3060 averaged 266.8 s per chunk on 2026-12-09. Qwen3-ASR ran separately.
- Keep int8 opt-in. The causal six-block drift ratio 2.35 exceeded the preset 2 limit. Even the unquantized
  TF32-off control reached 5.30 over twelve blocks. Choose a new criterion before testing again.
- Compare the causal release at 50 steps with real Intent rows, isolate step count from release, check tile
  seams and measure window 51, longer conversations and other backends.
