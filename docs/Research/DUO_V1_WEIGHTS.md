# Duo v1 weights: pins, formats, layout traps, licence

inclusionAI Duo v1 is MiniMax-H3's Ref2VA video+audio DiT plus a rank-128 LoRA. This page keeps the weight-side facts the code cannot recover; the code is `ModelAssets/Dcp` and `ModelAssets/Duo`. Source snapshot 2026-11-23, re-read 2026-12-04 with no change to the pins on this page; upstream code `inclusionAI/Duo` @ `068e357ede2bdea233b408645301e522f560da73`.

## Pins and Duo-specific files

Each repo ships the same backbone, Intent base, codecs and ASR; only the realization LoRA differs. The LFS hashes are the repos' own, read from the HF API listing at the pinned revision.

| Repo @ revision | `realization/dcp/__0_0.distcp` sha256 (2,784,751,539 B) | `.metadata` sha256 |
|---|---|---|
| `inclusionAI/Duo-1.0-causal-base` @ `345945e9` | `36a14c91142a15321d0d1e40257afb8ab4ddf1c5eddbb8723eca18d83d0620e1` | `e0a1e8802adb2fde9ddb6231056fca479a683014cad387ca39f8fc4f8f6cfd0e` (206,259 B) |
| `inclusionAI/Duo-1.0-distill` @ `2ac57adb` | `27b0188a15d7d52872db0005022c9737c3b128fdde9df360237aa0798a165bd4` | `4ca08a328ea6ecc19490bd16605164d07dd9d8dcd7d3b0774c4d9358349be10a` (207,733 B) |
| `inclusionAI/Duo-1.2-causal-base` @ `d65767bc` | `05332963e83056c3b3352329fdd55e84fb46881170f7889ddebf7ce7eede88a7` | same as 1.0 causal |

Stage defaults: causal `grid(51, shift 1.0)`, distill `grid(5, shift 5.0)`.

**Re-pin, 2026-12-04: unchanged since 2026-11-23.** Upstream `main` is still `068e357` (HEAD of `main`, GitHub API). Each HF repo's current revision is the one pinned in the table above (and below for the quant repo), so every file in it is unchanged; the `__0_0.distcp` and `.metadata` LFS sha256 values in the table also match the API listing (`?blobs=true`). `Duo-1.0-distill-quant` is at `3198ac8a` (27 files, 47,025,258,552 B). Today's file counts are 81 for both causal repos, 9 for the distill and 27 for the quant. The search for `inclusionAI` models matching "Duo" finds only these four repos: there is no 1.2 distill and no v2.0. The upstream README still says both are coming. A maintainer reply on upstream issue #4 (2026-12-01) says v1.2 is planned for December and that it addresses the leftward drift and error accumulation reported in issue #3 (open). Issue #4 (open) asks about fine-tuning and gets no answer on training code. Re-read this page when a 1.2 distill or a `v1.2` tag appears, or when `Duo-1.2-causal-base` moves off `d65767bc` (the maintainers call v1.2 upcoming, so that repo may be updated in place); the 1.2 LoRA is a different file from the 1.0 LoRA.

Not a pin on this page, and not a parity target, but moved: the serving branch `inference/vllm-omni-duo` went from `34a4648` to `543e548` (2026-12-01 to 2026-12-03). Its `e6cd5ed` makes Realization KV resets keep visual anchors, extends absolute Intent positions while keeping the sliding window, and applies a 1.1 repetition factor to recent assistant speech by default. `main`, which the recipe follows, has none of this.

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

**A tables file built before `backbone_identity` existed must be rebuilt.** The engine refuses a file that lacks the key, with `'<file>' holds Bf16Reference tables of backbone unrecorded; this release needs Bf16Reference tables of <identity>, as the load-time route computes them. Write it with DuoRepack tables --precision bf16 from this release's backbone.` Run the current `DuoRepack tables` on the release's backbone to write the file again. The rebuild changes only that metadata key: as reported on 2026-12-04, all 51 tensors of the rebuilt file are byte-identical to the file made before the key existed.

## Engine recipe

`DuoRecipe` reads a release folder in the upstream bundle layout: `realization/dcp` (catalogued), `realization/backbone` (the 13 Ref2VA shards), `codec/video_vae/model.safetensors` and `codec/audio_vae/diffusion_pytorch_model.safetensors`. Only the LoRA is a catalog asset, so the other files are placed by hand, and the command line refuses a run whose release folder has no `realization/backbone` before offering any download; the distilled release ships its LoRA alone and takes the causal release's backbone and codec. A `realization/complete.json` naming the other stage (`causal` or `dmd`), a LoRA without that stage's keys (`models.student.` or `models.generator.`), a single-file backbone and a `DuoRepack merge` output in `realization/backbone` are refused.

Merged on disk: a `DuoRepack merge` output in `realization/merged` is read in place of `realization/backbone` and the load-time merge. It is accepted only when its manifest names `DuoRepack merge`, records `lora_sha256` equal to the sha256 of this release's `realization/dcp/*.distcp` (the 1.0 and 1.2 causal releases share `.metadata`, so the data file is the identity), and lists every file at its size with no extra weight file in the folder. It must also record the merge settings the load-time merge uses: the release's LoRA family (`models.student.` causal, `models.generator.` distilled), alpha equal to the rank, per-head qkv input, and the model's heads and head dim. A `--drop-adaln` merge also needs the table file above, made from the same backbone. Hashing the LoRA costs one 2.78 GB read per load.

A generation takes `VideoRequest.Extra["DuoRunFolder"]`: `manifest.json` (`steps`, `shift`, `sharedText`, `referenceVideo`, and per block `bodyText`, `noiseVideo`, `noiseAudio`) naming little-endian float32 files. The reference is given one way only: `referenceVideo` (encoded rows, the expert and parity input), `referenceImage` (a PNG or baseline JPEG portrait in the folder), or the request's one reference image (`--ref-images` on the command line). A request image is used as given: HTTP carries raw RGB, and the command line decodes `--ref-images` as it does for every model (a JPEG's EXIF orientation is applied, a PNG's `eXIf` is not). A portrait is encoded at generation as upstream's offline codec does it (`media_features.read_image` and `StreamingVideoCodec.encode_reference`, @068e357): EXIF orientation applied to a folder's `referenceImage`, `ImageOps.fit` with LANCZOS to the output size, pixels / 255, ImageNet normalisation, the tiled H3 video VAE encoder (tiles 256, overlap at least 64; exact F32, no TF32, as upstream encodes in float32), posterior mean, the yaml's latent mean and std, rounded to bfloat16 (the codec's feature dtype), and packed with `sequence.video_rows`. The released video VAE is F32 throughout (all 560 tensors, header read 2026-12-04) and the encoder runs on those F32 weights as stored. The video VAE file must carry its encoder; the encoder's device copies are freed before the DiT loads. The distilled model (`duo-v1-distill`, 4 steps at shift 5) also needs per block `renoiseVideo` and `renoiseAudio`, each `steps - 1` draws in step order laid out like the initial noise; a causal run refuses them. Intent row counts come from the file lengths, the geometry from the request, and the frame count must be 17 times the block count. The prompt must be empty and the seed is unused. From the command line the two keys are `--duo-run-folder` and `--duo-window-frames`, with no prompt; `-m` is required:

    hartsy video -m duo-v1-causal --model-path <release> --duo-run-folder <run> --duo-window-frames 34 --frames 34 -o <out>

Over HTTP (`/v1/native/video/plan` and `/stream`) the run folder must exist under the models root, and a relative one is taken under it. A prompt or negative prompt, guidance, a sampler other than the release's, a scheduler, an audio flow shift, another frame rate, trim, boomerang or a size off the 32-pixel grid is a blocking plan issue (`video.request.unsupported`, 422); the run folder and the history are still checked at generation. A run whose memory plan does not fit what the device can still hand out is refused before the merge, with the estimate against the free memory and the window key (see Device memory below).

`Extra["DuoWindowFrames"]` sets the history window (default 144, the default of upstream's `--sliding-window-size` option, `data/inference_options.py`: seven clean blocks behind the current one; upstream's demo runtime passes 238, thirteen; -1 keeps all). As upstream's `MediaSession` does, the window slides before each denoise and the block is committed beside the clean blocks it was denoised with, so the history holds the whole window (the current block included) right after a commit; until 2026-12-08 the engine evicted between the denoise and the commit, one block short (parity row, L1b). Upstream facts the recipe follows (@068e357): the demo runtime sets the `new` RoPE policy (`inference_runtime/engine.py`, which also sets an `adaln_timestep` flag that no Python file there reads); each audio block is decoded alone and cut to `ceil(stop * 32000 / 24) - ceil(start * 32000 / 24)` samples (`serving/common.py::clock_block`). The latent mean and std of `video_vae.yaml` and `audio_vae.yaml` equal the engine's H3 defaults to F32 precision (compared 2026-11-26).

Memory: the load-time merge makes about 40 GB of host copies beside the mapped BF16 backbone (computed; the measured figure is below). With the tables the 26 GB of block `adaln_proj` is read once at load and never again, and the tables add 1.0 GB (causal) or 0.1 GB (distilled) of heap. The merged route owns none of the weights: the host heap is the tables, and the about 40 GB of merged shards (with `--drop-adaln`) are mapped, reclaimable page cache. Measured on released weights for the 1.0 causal release on 2026-12-04 ([JOB B1](#job-b1-the-10-causal-release-both-host-memory-routes-2026-12-04)): the merge-at-load route peaked at 53.85 and 54.11 GiB of RSS, and the merged route read from disk at 2.93 GiB (about 54 GiB down to 2.9 GiB) with slower denoise calls. The distilled and 1.2 releases have a merge-at-load measurement ([rerun below](#rerun-with-the-adaln-tables-distilled-and-12-releases-2026-12-04), RSS for one run) and a merged-route measurement ([JOB B1b](#job-b1b-the-12-causal-and-distilled-releases-on-the-merged-route-2026-12-04): 2.98 to 3.37 GiB of RSS, a load to first denoise of 45 to 51 s, denoise calls of about 11 s for the distilled and about 106 s for the 1.2 release; [JOB B1c](#job-b1c-the-merged-route-repeated-with-host-disk-reads-sampled-2026-12-04) ties the spread to host page-cache residency of the merged shards). The history is held in F32, about 2.9 MB per row, so the default window at 576x768 (about 16,000 rows) needs about 46 GB on the backend (computed, not measured).

Device memory (DiT streamed): a run turns auto-promotion off for itself (`vram.noAutopromote` pinned on its own flow), so a streamed DiT never fills the card the history needs. The audio decoder's weights, and the video decoder's unless the plan keeps it resident (next paragraph), are placed only for a call that runs that decoder and taken off after it, whatever `vram.keepModels` says (the F32 video VAE decoder is 9.69 GB, header read 2026-12-04; the audio decoder is smaller); before they come in, a streamed DiT's weights and the allocator pool are released. A commit slices each transformer block's kept rows as the block finishes, so it holds one copy of the rows it keeps. Before the merge and again at each generation, `DuoMemoryPlan` checks the denoise peak (history at its capacity and one cached forward's scratch with the DiT's activation reserve) and the decode peak (history, the H3 decoder's estimated scratch for a 12-latent window from `MiniMaxH3VideoVaeDecoder.EstimateDecodeBytes`, a 256 MiB headroom, and the decoder's weights). The weights are placed only when that leaves 1.5 GiB more to spare (`PlacementMarginBytes`); otherwise the decode uploads them per operation (slower) and the plan counts only the largest weight, and a decoder whose placement runs out of memory is not placed again in the run. A run is refused only when the denoise or the unplaced decode does not fit. Measured on the RTX 4090 (`777cac217`, 1.2 causal, one block, 2026-12-04, before the margin existed): 640x832 decoded placed with 1,400 MB smallest free at a decode on a plan margin of about 2.7 GB (GPU peak 23,105 MiB); 640x1024, on a plan margin of about 0.5 GB, ran out of memory placing the video decoder after the denoise, fell back to uploading per operation and finished (852 s wall). One placement of the video decoder took 30 to 34 s on that box (a cold 9.3 GB read from its RAID at about 290 MB/s, then the upload), and a run placed it once per decoding call (blocks + 1 rounds), so placement is a real cost. The estimates are read from the code, not measured. The 640x832 failure that led to this is in [troubleshooting](../Checklists/TROUBLESHOOTING.md#video-specific-bugs).

**Video decoder resident for the run (done, with conditions).** The memory plan decides once, when a run opens, where the video decoder stays (`DuoMemoryPlan.Decide`, one reading of the device for the decision and its log line):
- **Resident** only when all of these hold:
  - the backend is CUDA, whose memory figure is the driver's (other backends' figures can overstate what is free, for example Vulkan without the memory-budget extension; `vram.duoDecoderPlacement=resident` allows them);
  - the backend reports a memory figure at all;
  - the denoise beside the decoder (history at the full window, one cached forward and the decoder's weights) and a decode with the audio decoder placed beside it both fit with the 1.5 GiB margin to spare. When the DiT streams, its largest weight, which each operation uploads, counts on top, so only real slack and not the margin absorbs it;
  - keeping the decoder does not cost the DiT its residency: a DiT that would stay resident beside the per-call peak must stay resident beside this one, with the 1.5 GiB margin to spare (the free figure still holds the room its preload takes). The run then preloads or streams the DiT as this decision counted it, from the same reading.

  The decoder is placed at the first video decode and kept until the run ends, so a run places it once.
- **Per call**, as before, otherwise, or when `vram.duoDecoderPlacement=per-call` forces it (unset or `auto`: the plan decides).
- **Uploaded per operation** when a placed decode does not fit either.

The plan line names the choice and the figures behind it (`video decoder resident for the run: … against … available`, or `placed per call:` and the reason). A block or a decode that runs out of device memory while the decoder is resident does not end the run where the per-call route would have gone on: the decoder is released, the call is run once more (a failed block commits nothing; the stream decoders keep their state when a call throws), and the rest of the run places it per call. A retried block reports only the steps past those already reported, so progress never goes back. A second failure is an error, as on the per-call route, and so is one before the first video decode placed the decoder, when there is nothing to release (the decision stands). A Realization always places it per call (`placed per call: a Realization frees its decoders after each one-block phase for the Intent`): each phase runs one block and at most one video decode, and frees the decoders so the Intent has its room back, so keeping the decoder would save no placement and only raise the conversation's memory need. Each block now logs its denoise and commit times (`[Duo] Block n: … denoise steps in … ms, commit … ms.`) and each decoder call its time (`[Duo] Video decode … ms.`), so the CLI's per-step line no longer has to carry them.

Conditions, computed by `DuoDecodeMemoryTests.TheReleasedModelKeepsTheDecoderResidentOnlyWhereItFitsTheG2Reading` against the G2 box run (`adfb3a57`, RTX 4090, distilled, 320x384, window 51, DiT streamed). At a video decode with the full history, that run held free 5,628 MiB + pool 7,584 MiB + weights 9,245 MiB of 24,082 MiB, which is 23.55 GB available when a run opens. The streamed DiT's per-operation upload is bounded at 0.62 GB (a fused gate and up projection in F32). Confirmed on the box by G2r for the first item below (13:47 against 24:16, [close-out runs](#gpu-box-close-out-runs-2026-12-09)); the rest not yet confirmed:
- **320x384 at window 51 keeps the decoder resident on the 4090 (G2r: one placement, 19 resident decodes).** Its 2,158 rows hold 6.19 GB of history. The resident peak is 18.10 GB (the denoise beside the decoder; a decode beside the audio decoder is 17.61 GB), 18.72 GB with the DiT upload, which leaves 3.22 GB after the 1.61 GB margin. That saves the 30 to 34 s placement on every decoding call but the first.
- **448x640 at window 51 does not.** Its 4,718 rows hold 13.53 GB of history, the resident peak would be 25.91 GB, and not even a placed decode fits (24.57 GB), so its decodes upload the weights per operation, as before this change. Larger sizes and windows hold more history and fit less.
- **A conversation stays per call on every device, the 4090 + 3060 included** (above). On that pair the Intent also holds most of the 4090.
- **Int8 and merged-on-disk routes.** The cost of a placement depends on whether the 10.4 GB decoder file stays in the host page cache. The box's page-cache test measures that.
- **The out-of-memory fallback** is exercised only by injected failures on the CPU test device, not yet on a real one.

## Intent (B5, read 2026-12-04)

Files of `inclusionAI/Duo-1.0-causal-base` @ `345945e9` (LFS sha256 checked against the HF tree listing; all but the base shards on this PC under `E:\Models\c-root-Models\Duo\Duo-1.0-causal-base\intent_adapter`, 2026-12-04):

| File | Size | sha256 |
|---|---|---|
| `intent_adapter/adapter_model.safetensors` | 84,867,880 B | `2f7de1b18f515398f3c56c35b7472c9a15033ddd7f544822c6786bf91853d021` |
| `intent_adapter/tokenizer.json` | 11,424,899 B | `08a5d3b401f178931d3c3a2e937ab8847095e407625d18806f8704f30ed474fe` |
| `intent_adapter/chat_template.jinja` | 5,292 B | `3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4` |
| `intent_adapter/adapter_config.json` | 1,054 B | `6d1515258df08d3979739a9572ee1afd08e713286b03778b52b1d14de0b27751` |
| `intent_adapter/protocol_manifest.json` | 1,813 B | `bb650b4233bb62781208bb3e59665111455a6f6ebdcc4f0390b4ebe8729c48db` |

- **Adapter** (`adapter_config.json`, header of `adapter_model.safetensors`): PEFT 0.18.1 LoRA, `r` 8, `lora_alpha` 16 (scale 2), targets `q_proj`, `k_proj`, `v_proj`, `o_proj`, `lm_head`, `trainable_token_indices` [151676, 151677, 151679, 151680]. 515 F32 tensors: per layer (64) q A [8, 5120] B [8192, 8], k and v A [8, 5120] B [1024, 8], o A [8, 8192] B [5120, 8]; `lm_head` A [8, 5120] B [151681, 8]; `embed_tokens.token_adapter.trainable_tokens_delta` [4, 5120]. No vision-tower factor.
- **Load** (`duo/models/realization/modules/intent.py::load` @068e357): the adapter's tokenizer, the base resized to `len(tokenizer)` = 151,681 (the base's embedding and untied head hold 151,936 rows; `mean_resizing=False` only cuts), `PeftModel.from_pretrained(..., autocast_adapter_dtype=True)` over the BF16 base, never merged. So the LoRA adds `2 · B(A x)` in F32 to each base projection, and the token delta replaces four embedding rows (PEFT casts it to the weight's dtype) and leaves the head rows alone. The engine carries the LoRA as unmerged adjuncts (`Qwen3VlTextAdapter`), not as the BF16-rounded merge the Realization uses.
- **Protocol manifest** (`duplex_qwenvl_checkpoint_v1`, `strict_causal_chunk_prediction_v1`): one chunk token `<chunk_708>` 151679 (17 frames at 24 fps), `<wait>` 151676, `<blank>` 151677, `<speak>` 151680 as the explicit speak token, no emotion tokens, `h50_layer` 50, hashes of the tokenizer and chat template (checked at load, as upstream's `resolve_chunk_token` does) and of the adapter files. The chat template, for string contents, is plain ChatML with no thinking block. The adapter's `tokenizer.json` has an NFC normalizer: the engine's `tokenizer.json` reader applies an NFC normalizer since B5 (it ignored it before), and the Intent refuses offsets for decomposed text rather than guess them. Lone surrogates become U+FFFD before NFC (the ids the reader gave before NFC was applied); NFC inside a `Sequence` normalizer is still not applied. At the context limit upstream stops decoding at the room left and reports the chunk neither ended nor truncated (`truncated` means exactly `max_new_tokens` tokens), and the next chunk ends the reply with `context_limit`; the engine does the same.
- **Which upstream path.** The demo's worker (`duo/serving/intent_codec_worker.py`) runs `duo/models/intent/streaming.py::StreamingIntent` (strategy `ntp_forward_layer50_v1`); `duo/models/realization/pipelines/intent.py::Intent` is referenced by nothing on `main`. The engine follows `StreamingIntent`: the shared rows are the system prefix tokens overlapping the description and the cue; each chunk re-renders the conversation and forwards what the cache lacks, rebuilding from scratch when the rendering no longer extends the cached ids; greedy decoding over the cut vocabulary, at most 128 tokens, each token forwarded on its own and its layer-50 row captured (the output of decoder layer 49, before the final norm, by a forward hook); a reply not starting with `<speak>` is committed as one `<wait>`; a forced `<wait>` until the user's first utterance (tokens closer than one chunk) is complete; four unforced waits after the input end the reply. User video: the chunk's 17 frames, last repeated to 18, through the video processor at `shortest_edge` 1,024, `longest_edge` 16,384 pixels over the clip (`duo/preprocessing/video.py`), each frame pair led by `<t seconds>` at its last frame. Off by upstream's defaults and not ported: the original-prompt shared variant, wait-row reuse, the wait KV window, the wait-silence prompt. No sliding window: `main` stops at the model's `max_position_embeddings` (262,144).
- **Unread pieces of the plan, resolved.** `h50_connector.py`, `body_repair` and `pending_tail_token` are not on `main`. They are on the serving branch `inference/vllm-omni-duo` @ `34a4648` (`third_party/vllm-omni/vllm_omni/model_executor/models/duo/h50_connector.py`, `duplex/session.py`, `duplex/plugin.py`): the connector is a ledger that moves vLLM's scheduled layer-50 rows to the Realization and checks their token ids (`main` takes the same rows from its hook); `body_repair` is a session field declared and cleared, never read; `pending_tail_token` serves the `strip_trailing_period` option (default off), which drops a final Chinese full stop from a committed body and its row. Being serving-branch behaviour, none is ported.
- **Adapter against base, header only (2026-12-04, this PC, HTTP range reads of the 14 `intent/` shard headers at `345945e9`, no tensor
  data downloaded; script not committed).** 1,058 tensors: 64 text layers, final norm present, embedding and `lm_head` both [151936, 5120]
  BF16, 351 `model.visual.*` tensors. All 514 LoRA factors fit their base weight (A's columns equal the weight's inputs, B's rows its
  outputs, the head's B the cut 151,681), and the token delta's width equals the embedding's.
- **Fit.** The base is 66.7 GB of BF16 (14 shards, byte-identical to MiniMax-H3's `text_encoder`). Loaded as stored it fits neither the 4090 nor the GPU box's 62 GiB of host RAM; the route below re-quantizes it at load.

## Intent fit (B8, built 2026-12-04; not yet run on released weights)

*Update, same day: the route ran on the released weights on the GPU box, Q6_K and Q4_K, 4090 + 3060 (measured figures and decisions in [JOB I1](#job-i1-the-intent-on-released-weights-2026-12-04)). This section keeps the plan and the CPU checks as written; where it says "nothing measured", "not run" or "not yet run", read JOB I1.*

**Route.** `DuoIntentModel.Open(intent, adapter, backend, new Qwen3VlChatModelOptions { ProjectionPrecision, HeadPrecision, QuantCachePath, ExtraStageBackends, StageLayers })`. The text decoder's projections (q, k, v, o, gate, up, down of all 64 layers) and optionally the head are converted once to a GGUF block type through the engine's existing converted-weight cache (`HfQuantCheckpoint` + `HfQuantWeightCache`, the MOSS-VL route): one tensor at a time is decoded from the mapped BF16 shards, quantized and appended to a cache file, which later loads map without converting. On CUDA the packed weights stay packed (CUDA has resident kernels for Q8_0, Q6_K, Q5_K and Q4_K); on the CPU they are widened to F32 after the round trip, so a CPU run computes with the rounded values a device holds. The Duo adapter is applied after the cache, as before: vocabulary cut to 151,681 rows (a row slice of the packed head), four embedding rows replaced in the stored BF16, and the rank-8 LoRA carried as unmerged F32 adjuncts on the packed projections and head, as PEFT runs it. The embedding is never quantized: it is a host gather table (F32, 2.9 GiB). The head stays BF16 unless `HeadPrecision` is set, because it alone gives the `<speak>`/`<wait>` logits. Layers split over the opening backend and `ExtraStageBackends` (an `LlmPlacement`; the hidden state is handed over through the host, the vision tower stays on the first device, the final norm and head go to the last), in proportion to free device memory or by explicit `StageLayers`. Each stage preloads what fits its device less 2 GiB; the rest is uploaded when an op reads it. A packed load turns off cached 16-bit casts on its device stages (`KeepPackedWeightCasts` keeps them), so a prefill GEMM dequantizes each packed weight transiently and the room stays with the KV cache. The split charges each layer its F32 KV cache at `PlannedTokens` (default 4,096) and logs a warning when a stage's share exceeds its room. Only a plain float checkpoint converts: an FP8, NF4 or GPTQ checkpoint is refused, since converting it would drop its scales. Nothing new was written for quantization itself: the cache, the GGUF quantizers, the packed CUDA kernels, the adjunct GEMM and the staged forward already existed; this phase connected them to the Qwen3-VL decoder and passed the M-RoPE tables and deepstack through the staged forward.

**Why.** The engine already re-quantizes Hugging Face checkpoints at load with bounded memory, so no offline tool is needed: the cache write is the conversion, and it goes wherever `QuantCachePath` points. The default is the repository convention (`_gguf-cache` inside the checkpoint folder, as for MOSS-VL); a folder that cannot be written (a read-only release, a Hugging Face snapshot) is refused with a message naming `QuantCachePath`, rather than a 16 to 31 GiB cache landing in the home directory. The GPU jobs pass an explicit path under the scratch folder. Keeping the LoRA unmerged keeps upstream's numerics for the delta (F32, `2 · B(A x)`), and a rank-8 delta merged into a 4- to 8-bit grid would be rounded away.

**Memory budget** (computed from the config, 2026-12-04; 1 GiB = 2³⁰ B; the measured Q6_K and Q4_K figures are in JOB I1). Per layer 487,587,840 projection weights; head and embedding 151,681 × 5,120 each after the cut; KV F32 0.5 MiB per token (64 layers, 8 KV heads of 128).

| Projections | Layers on device | Per layer | Head (BF16 / Q8_0) | Placement on the box | Host, steady (computed) | Cache file |
|---|---|---|---|---|---|---|
| Q8_0 | 30.88 GiB | 0.48 GiB | 1.45 / 0.77 GiB | does not fit 4090 + 3060 with the 2 GiB per-stage reserve: about 54 of 64 layers resident, the rest uploaded per use | about 24 GiB | 30.9 GiB |
| Q6_K | 23.84 GiB | 0.37 GiB | 1.45 / 0.77 GiB | 4090 + 3060, 45 + 19 layers, head BF16 on the 3060 (tight there: see below; 46 + 18 is the fallback) | about 20 GiB | 23.8 GiB |
| Q5_K | 19.98 GiB | 0.31 GiB | 1.45 / 0.77 GiB | 4090 + 3060 with room (not the 4090 alone: about 24.4 GiB with a Q8_0 head, vision and KV) | about 18 GiB | 20.0 GiB |
| Q4_K | 16.35 GiB | 0.26 GiB | 1.45 / 0.77 GiB | the 4090 alone at the edge (about 21 to 22 GiB with a Q8_0 head, vision, a 4,096-token KV and the CUDA context), or 4090 + 3060 | about 15 GiB | 16.3 GiB |

Host column: the fused gate/up copies `GenericTransformer` makes at the packed size (12.8 GiB at Q6_K, 16.6 at Q8_0, 8.8 at Q4_K; q, k and v are not fused because they carry adjuncts), the F32 embedding (2.9 GiB), its BF16 cut copy (1.45 GiB) and the vision tower (about 1.2 GB of BF16 on disk, derived from the shard total). The first load also holds up to `GgufQuantCache.ParallelProduceAhead` (at most 4) tensors in F32 while it writes the cache (read from `GgufWriter`, which produces that many at a time and disposes each once written; not measured) (0.49 GiB per MLP projection, 2.9 GiB for the head when it converts). Mapped shard and cache pages count in RSS as file pages and are reclaimable. KV: F32, 32 MiB per layer at 4,096 tokens (2 GiB in all, over the stages in proportion to their layers). A session that outgrows its cache doubles it by copy, and the old and new caches coexist during the copy: 4,096 to 8,192 tokens peaks at 2 + 4 = 6 GiB across the stages. The jobs plan and cap the session at 4,096 tokens, so it never doubles. The conversation service (B7) allocates the whole context's KV when it opens (`MaxIntentTokens`, default 4,096, at most 32,768), so its cache never grows. At Q6_K 45 + 19 that is about 1.4 GiB on the 4090 and 0.6 GiB on the 3060 (computed, not measured). The service refuses at open any Intent device left with under 1 GiB for one chunk's forward. **The 3060 stage at Q6_K 45 + 19 is tight:** 19 layers (7.08 GiB) + the BF16 head (1.45 GiB) + its KV share (0.59 GiB) is about 9.1 GiB, against about 9.5 GiB left on a 12 GiB card after the CUDA context and the 2 GiB reserve. The fallback is 46 + 18 (8.7 GiB on the 3060; the 4090 then holds 46 layers, 18.6 GiB with KV, plus the vision tower), not 44 + 20, which would load the 3060 further. A layer the preload cannot fit is uploaded per use rather than failing. Quantize time on this PC (i7-9700K, 8 threads, one 25,600 × 5,120 tensor, 2026-12-04): Q8_0 0.78 s, Q6_K 2.69 s, Q5_K 2.25 s, Q4_K 1.36 s, so the 238 projection-sized tensors of the decoder take about 3 to 11 minutes of CPU before disk time.

**Rejected.** (1) BF16 streamed from the host: 62.4 GB of BF16 layers do not fit the box's host RAM either, so every token would read them from disk. (2) An offline conversion tool beside `DuoRepack`: the load-time cache already is a one-time conversion to a file of the caller's choosing. (3) Merging the LoRA into the base and quantizing the sum: upstream never merges, and the delta would be rounded. (4) The engine's int8 ConvRot H3 text-encoder file: it stops at layer 49 and has no final norm or head. (5) Q8_0 fully resident: about 31 GiB of layers plus the head, vision tower, KV and two 2 GiB reserves exceed the two cards; it can run partly uploaded per use (optional job), and Q6_K is the largest type that fits resident. (6) A CPU stage for the layers that do not fit: the CPU has no packed GEMM, so those layers would widen to F32 (about 2 GiB per layer); a split that mixes CPU and device stages is refused.

**Verified (CPU, Windows PC, i7-9700K, 2026-12-04, PR #1618 head `14168acf7`, tiny random models; the reference is the engine's own BF16 load or F32 merge, not upstream).** `Qwen3VlQuantizedLoadTests` (LLM tests) and `DuoIntentModelOpenTests.SplitAndQuantizedOpens_RunTheSameRequest` (Engine tests):
- Re-quantized load against the BF16 load of the same multi-shard checkpoint, relative RMS: on the B4 fixture (hidden 64, Q8_0 only, with its image and video rows) prefill logits 1.54e-2, layer-4 rows 1.20e-2, decode logits 1.45e-2; on a wider model (hidden 256, MLP 512, 4 layers, head quantized too) prefill logits Q8_0 4.9e-3, Q6_K 2.2e-2, Q5_K 3.7e-2, Q4_K 8.1e-2, layer-3 rows 3.0e-3, 1.4e-2, 2.4e-2 and 4.8e-2, and 16 of 16 greedy steps pick the BF16 load's token for every type (the test holds it at 15 or more). The cache holds the requested type for every projection (and the head when asked); a second open maps it without rewriting it, and another block type on the same path rebuilds it.
- The adapter on a Q4_K base (vocabulary cut, two replaced rows, LoRA on q, k, v, o of every layer and on the head) against the cache's own rounded weights widened to F32 with each delta merged by hand: prefill logits 2.7e-7, rows 2.0e-7, decode logits 2.8e-7 (bound 1e-5). On the CPU the packed weights are widened, so this checks the load order and that the adjuncts survive, not a packed GEMM with an adjunct.
- A two-stage CPU split (layers 0-1 and 2-5, so a deepstack addend lands on the second stage) gives the one-backend logits, rows and decode step bit for bit; through `DuoIntentModel.Open` on a tiny synthetic release, the split gives the same chunk tokens and rows bit for bit, and a Q8_0 split runs the same three chunks.
- The device route on a 4-shard checkpoint with a backend stub that keeps Q8_0 packed: every projection and the head stay views of the mapped cache (no 16- or 32-bit copy); the owned host bytes among the weights are the norms and the fused packed concatenations, at most one packed copy of the projections.
- Refusals: a checkpoint with an FP8 projection (per-row scale) is refused by the conversion, before any cache is written, and by the as-stored load; a default cache path in a folder that cannot be written; a one-stage placement on a backend other than the decoder's.

**Not verified when this was written; JOB I1 since ran the released weights and a tiny CUDA packed-weight test.** Still not verified after JOB I1: Vulkan (not attempted); parity with upstream or BF16 (BF16 is 66.7 GB and fits neither card nor the host); Q8_0 and Q5_K on the real model; any chat but one synthetic 10-chunk run.

## Speech front end (B6b, read 2026-12-04)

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

**Architecture.**
- **Shared audio tower** (`thinker.audio_tower`):
  - Input: a 128-bin Whisper log-mel at the clip's own length, so `floor(samples / 160)` frames. The processor passes `padding=True` and
    `truncation=False`, and the max−8 clamp spans the clip.
  - Chunks of 100 frames (`2·n_window`), the tail zero-padded to the longest chunk, go through three Conv2D layers. Each layer is
    3×3, stride 2, pad 1, 480 channels, followed by erf GELU. So 128×100 becomes 16×13.
  - Then `conv_out`: Linear 7,680→1,024 with no bias, flattened channel-major. Then sinusoids that restart in every chunk.
  - 24 pre-norm layers: d 1,024, 16 heads, FFN 4,096, GELU, **q, k and v all biased**.
  - The head is `ln_post`, `proj1` (1,024→1,024), GELU, then `proj2` to 2,048 for the recogniser or 1,024 for the aligner.
  - Tokens: 13 per whole chunk plus the tail's three-conv length (`_get_feat_extract_output_lengths`).
  - **Attention span:** the encoder passes no mask, so the eager and SDPA paths attend across the whole clip. Only an explicit
    `flash_attention_2` uses the `n_window_infer` (800 frames, 104-token) windows through varlen. `speech.py` sets no
    `attn_implementation`, so Duo `main` runs full attention whichever of eager or SDPA transformers picks. The two spans agree for clips
    up to 8 s; the engine implements both, with full as the default.
  - **Version:** Duo pins `qwen-asr==0.0.6` (`pyproject.toml` @ `068e357`, extra `speech`), which requires `transformers==4.57.6`. The
    six source files read above are byte-identical to those in the PyPI wheel `qwen_asr-0.0.6-py3-none-any.whl` (sha256 `b9c55a38…`).
- **Recogniser:**
  - Decoder: Qwen3-1.7B (28 layers, hidden 2,048, 16 heads, 8 KV heads of 128, MLP 6,144, θ 1e6, q/k RMSNorm).
  - `lm_head` [151,936, 2,048] is stored. Six sampled rows are byte-equal to `embed_tokens`; the whole tensor is (JOB A1, below).
  - Interleaved M-RoPE `[24,20,20]`, but `get_rope_index` gives all three axes the token position, so it reduces to 1D RoPE.
  - Prompt: ChatML with an empty system turn, then `<|audio_start|>`, the `<|audio_pad|>`×N tokens, `<|audio_end|>`, then the opened
    assistant turn.
  - Greedy decoding with at most 1,024 new tokens (Duo's setting), stopping at 151645 or 151643.
  - Output: `language X<asr_text>text`. `<asr_text>` (151704) is a non-special added token, so it survives `skip_special_tokens`.
- **Forced aligner:**
  - Decoder: Qwen3-0.6B (28 layers, hidden 1,024, MLP 3,072, embedding 152,064 rows), untied, with a 5,000-class `lm_head`.
  - It is the same causal stack run once. The input has no chat template: `<|audio_start|>`, the audio pads, `<|audio_end|>`, then each
    word followed by `<timestamp><timestamp>` (151705, only in the aligner's `tokenizer_config.json`).
  - For each word, the argmax class at each `<timestamp>` position, times 80 ms, gives the start and end.
  - `fix_timestamp` replaces values off the longest non-decreasing run.
  - Words: whitespace split, keeping letters, numbers and `'`, with each CJK ideograph its own unit. Japanese and Korean need nagisa and
    soynlp; the engine refuses them.
- **Long audio:** chunks of at most 180 s with timestamps on (1,200 s without), cut at the quietest 100 ms within ±5 s.
- **Duo's call:** `transcribe(audio, language=None, return_time_stamps=True)` on the recording's 16 kHz mono f32 (ffmpeg), BF16 on
  `cuda:0`. It writes `{language, text, aligned_items[{text, start_ms, end_ms}]}`, which `alignment.py` maps onto Intent tokens
  (`DuoUserSpeech` on the engine side).

**Engine.**
- `Audio/Models/Qwen3Asr`:
  - `Qwen3AsrAudioEncoder` on the shared `WhisperEncoderLayer`, which now applies a `k_proj.bias` when one is stored.
  - `Qwen3AsrThinker` on `GenericTransformer`, with the audio rows spliced in by `QwenOmniProcessor.SpliceAudioRows`.
  - `Qwen3AsrRecognizer`, which is upstream's `transcribe`.
  - `Qwen3AsrTokenizer` and `Qwen3AsrText`.
- `Engine/Services/Qwen3AsrDuoUserSpeechTranscriber` steps the 0.708 s chunk clock over `DuoUserSpeechWindow`, which it shares with the
  Whisper stand-in. Duo `main` recognises a whole recording once; the per-chunk window is an engine choice for the live route.
- Weights: the decoders as stored (BF16); the towers' matrices F32 by default and BF16 (the checkpoint's own) in Duo
  (`Qwen3AsrDuoUserSpeechTranscriber.TowerMatrixDType`), their convolutions, norms and biases F32. The embedding table is an F32 host gather.
- **Device memory and residency** (computed from the configs by the rule `Qwen3AsrTowerPrecisionTests` checks on the tiny models): the
  recogniser 4.09 GB (tower 0.64, decoder 2.82, head 0.62) and the aligner 1.53 GB (tower 0.64, decoder 0.88), 5.62 GB together, on
  CUDA. Vulkan keeps a cached F16 or F32 copy of each preloaded BF16 weight, so it holds more. A model placed on the CPU is held wholly in F32
  on the host (the aligner about 5 GB with the decoder's fused copies; computed), because the CPU's Linear would otherwise widen each BF16 weight at every call. Placed
  at open before 2026-12-05 it was 9.33 GB, measured on the box: the towers in F32 (2.53 GB) and the decoders' split q/k/v and gate/up
  originals placed beside their fused copies (2.47 GB). The earlier 6.8 GB estimate already counted the F32 towers, so the gap to 9.33 GB was
  the split originals alone; holding the towers in BF16 saves a further 1.27 GB. The same rule gives 9.335 GB for that placement. The
  thinker now places only the fused copies and frees both. Measured on the 4090 after that change (S1b): 5.618 GB with BF16 towers and
  6.868 GB with F32 towers. The transcriber opens the checkpoints from their folders, outside the engine's model cache and placement.
  A conversation can place the recogniser and the aligner on devices of their own (see Recogniser below).
- **Not done:** weight-only quantization of the decoders (Q8_0 would save about 1.9 GB). The CPU backend cannot multiply quantized weights, so
  no CPU parity is possible, and CUDA caches a dequantized 16-bit copy of a preloaded quantized weight when free memory allows, unless the
  backend turns those casts off as the Intent's own backends do. The embeddings are not shared: the two tables differ in width (2,048
  against 1,024) and stay on the host. The aligner is not freed between steps: every live step aligns, so it would be uploaded at every
  step.
- **Live route:**
  - Each step re-recognises the window of at most `ContextChunks` chunks (5.7 s by default) and caps decoding at
    `16 + ceil(20 · window seconds)` tokens: 130 by default, against Duo's offline 1,024. The cap also sizes the KV cache.
  - 20 tokens a second is about 2.5 times fast speech: about 4 English words or 8 CJK characters a second, at most about 2 tokens
    per word and 1 per character. The 16 cover the `language X<asr_text>` prefix and the end token.
  - A session cancellation token stops a decode.
  - Upstream's repetition repair (`detect_and_fix_repetitions`) runs on every output, but after decoding, so it does not bound a
    loop. The cap does.
  - A window detected as Japanese or Korean keeps its text and gets no word times; only word times asked for a forced Japanese or
    Korean are refused.

**Verified (CPU, Windows PC, 2026-12-04, tiny random checkpoints; fixtures from `tools/qwen3asr/qwen3_asr_reference.py`).** That script
runs upstream's modeling file with only its transformers imports replaced by shims, on torch 2.6.0 F32. Results are in
[parity](../Checklists/PARITY_VERIFICATION.md#duo-v1--upstream-comparison-on-tiny-geometries-and-the-released-video-vae-encoder-no-dit-parity-on-released-weights).

**Not verified (as of the CPU work above; superseded in part).** The engine ran on the released weights on CUDA on 2026-12-04: text, word times, speed and memory are in [JOB A1](#job-a1-qwen3-asr-and-the-forced-aligner-on-the-released-weights-2026-12-04), for one 4.31 s English clip. Upstream on the released weights has still not run.

## Conversation service (B7, built 2026-12-04; CPU tiny models only)

*Released-weight conversations have run since, on the 4090 + 3060: [run section](#conversations-on-released-weights-gpu-box-report-of-2026-12-05). The bullets below that say none has run are as of the CPU work.*

The conversation loop replaces the run folder with live inputs. `DuoConversationSession` (`Engine/Features/DuoConversation`) takes pushed user
turns and produces chunks:

- **Turns.** A turn is typed text, or 16 kHz speech that `IDuoUserSpeechTranscriber` transcribes chunk by chunk as it is pushed. The recogniser
  is chosen per conversation (see Recogniser below): the Whisper stand-in or Qwen3-ASR, Duo's own.
- **Per pull.** Each pull runs one 0.708 s chunk: the Intent's `<speak>`/`<wait>` decision and its rows, that chunk's Realization block against
  the sliding history, and what the stream decoders publish. Both decoders run one block late, so a pull returns the previous block.
- **Intent and block together.** Chunk k's Intent decision and block k commit together. A cancelled pull keeps the decision and runs the block
  again from the same noise, which is seeded per block.
- **Turn timing.** A turn pushed while the reply runs interrupts it at the next block. A turn with no usable word is skipped.

The Intent works a turn at a time, as upstream's offline reference does. The user's camera is not an input: every chunk shows one still. These
two choices mean the decisions are not parity with upstream.

- **Engine.** `IInferenceEngine.DuoConversations.OpenAsync(DuoConversationRequest)`, in this order:
  1. Plans the release through the video planner and leases its Duo pipeline.
  2. Opens the Realization (`DuoRecipePipeline.OpenConversation`) and refuses an off-grid step count or window before anything loads.
  3. Opens the recogniser (resolved before step 1, so a bad one is refused before anything loads).
  4. Opens the Intent on backends of its own, quantized and split as asked.
  5. Checks the memory plan with the Intent's weights placed, before anything else runs on the Intent (see Memory plan).
  6. Forwards the Intent's system prefix, which allocates the whole KV context, and encodes the user still.
  7. Checks the memory plan again with those placed, and prefills the Realization.

  Device work runs inside the engine's device slots. One call runs at a time.
- **Memory plan.**
  - The Realization device must hold `DuoMemoryPlan`'s peak for the conversation (the history at its capacity and one cached forward, or a
    decode with its decoder placed when that fits with the 1.5 GiB placement margin). It must also, with the Intent on it, hold what the conversation needs once its
    window is full and the Realization is between phases: the history at its capacity, `RealizationResidualBytes` (3 GB) and one Intent forward
    (`IntentForwardBytes`: 1 GiB of activations and a 500 MiB dequantized FFN weight). An Intent listed only on other devices is not counted here.
  - Every other Intent device must keep 1 GiB past the Intent's weights and KV. This figure is estimated.
  - Before each Intent forward (once per finished block) the session reads the Realization device's own figures: the available memory with the decoders and
    a streamed DiT off it and the pool trimmed, and the history held against its capacity. A pull is refused with those figures when the history
    still to come plus one forward do not fit (`RefusalBeforeIntentForward`), and the session is then faulted.
  - **Why (box run G1, main `29eed06c7`, 2026-12-09).** An int8 causal Realization at 320x384, window 51, 2 steps, beside a Q4_K Intent split 40,24 on the
    4090 and 3060, was accepted at open ("needs 8.36 GB (history 6.10 GB), 9.22 GB available") and ran out of memory in the Intent's forward at chunk 3: the
    driver refused 500 MB with 508 MB free after the pool trim. The history is not allocated at open: its segments are added at each commit, 658 rows (1.89 GB) a
    block until the 2,127-row window is full, so chunk 3 was the first Intent forward beside all 6.10 GB. The plan planned 3.12 GB free for that forward
    (9.22 - 6.10) and checked only for 1 GiB of it; 0.51 GB was free, so at least 2.6 GB of the 4090 was held beyond the plan (it does not look like per-chunk growth, though no per-chunk figure was measured: nothing grows
    after the window filled, and the Intent's own KV is reserved at open). The 500 MB request is a 25,600 x 5,120 F32 dequantized FFN weight (524,288,000 B).
    The Realization alone on the same card (G2r) sat 1.1 to 1.4 GB above its baseline, the resident decoder and its history between phases. The plan
    did not count either. Which allocation holds the rest is not identified: no per-chunk 4090 memory was recorded for G1. A two-block window (34 frames, 1,469 rows,
    4.21 GB) holds what window 51 held before PR #1666, and passes the new plan with 0.41 GB to spare.
  - **Calibration (box run G1w34, 2026-12-09, 1 s nvidia-smi on the 4090, window 34, ON arm).** The plan read 9.23 GB available at open, and the 4090 had
    15,280 MiB in use then. At the end of chunks 0 to 5 it had 19,289, 21,447, 22,012, 21,532, 21,788 and 21,925 MiB in use (peak 22,268 MiB of the 24,082
    MiB CUDA sees). Net of the history held at each (2.33 GB after block 0, 4.21 GB from block 1), the Realization held 1.88, 2.26, 2.85, 2.35, 2.61 and 2.76 GB
    beyond the plan: `RealizationResidualBytes` is the largest, 2.85 GB, rounded up to 3 GB. It comes from this one configuration (int8 Realization, 320x384,
    window 34, Q4_K Intent split 40,24) and is applied at every size, model and device. It is a total, not an allocation, and it moves by about 0.6 GB
    between chunks. The same pair of runs measured the page-cache switch (`vram.dropResidentFilePages`): 11:36 on against 18:42 off, window 34, int8 causal, 6 chunks. At the end of chunk 2 the 4090 had 2,070 MiB (2.17 GB) free for the Intent's 1.60 GB forward; with window 51's 1,802 MiB more history it would have had
    268 MiB, which is what both window-51 arms found (344 to 508 MB free). The figures are the end of each chunk's line (after decode and speak), not each
    forward's.
  - **Which check refuses, and on which figure.** The plan is checked twice at open and the first check is the one that fires for a window the
    plan cannot hold. Step 5 reads the device with the Intent's weights placed and before its KV and still (G1: 10.63 GB available); step 7 reads it
    after them (G1: 9.22 GB, the KV and still being 1.41 GB). The window-51 conversation needs 6.10 + 3.00 + 1.60 = 10.70 GB, so it is refused at step 5
    with 10.63 GB, by 0.07 GB, after the Intent's load (about 96 s) and before its prefix forward; a card with 0.07 GB more would pass step 5 and be
    refused at step 7 on 9.22. Both are open-time refusals, before any Intent forward and any Realization block. The 9.22 GB in the G1 log is step 7 of the
    run that failed before this plan existed. The qwen3-asr 36,28 conversation (history 4.21 GB, 7.99 GB available with the recogniser's 4.09 GB) is refused
    at step 5 the same way.
  - **Host memory.** Before the Intent loads (after the Realization is built, so a load-time merge's copies are held) the service refuses a conversation
    whose host has too little room for it: `DuoConversationHostPlan` counts the Intent's fused gate and up copies at the packed size (Q4_K 8.8 GiB, Q5_K 10.7,
    Q6_K 12.8, Q8_0 16.6; any other block type at its own bytes per weight), the F32 embedding, its cut copy and the vision tower (5.5 GiB) and 2 GiB left to
    the system, against the host's room for memory that dropping file pages cannot free (`HostMemoryInfo.AnonymousRoomBytes`): the cgroup's limit less the
    group's anonymous and shared memory (`anon` and `shmem` of `memory.stat`; `total_rss` and `total_shmem` on v1), every process in the group counted,
    capped by `MemAvailable` for the machine's other processes. File pages, mapped weights included whether active or inactive, are re-read from disk when
    the group is short, so they are not counted (the working-set reading, usage less `inactive_file`, would charge a mapped merged-on-disk Realization
    against itself). Linux only: elsewhere there is no check, since Windows charges commit to a page file that grows on demand. The refusal names the merged-on-disk route (`DuoRepack merge --drop-adaln`, then
    `DuoRepack tables`), which holds about 3 GiB against the load-time merge's 54 GiB. Box run G4 (BF16 merge-at-load, `qwen3-asr`, 58 GiB
    cgroup) was killed during the Intent load with no refusal. A native Intent is not counted (mapped from its shards). Box refusals after #1686 are in the [close-out runs](#gpu-box-close-out-runs-2026-12-09); not measured on the box: the host-memory
    refusal, and the per-quant figures against a real load's RSS. `DuoConversationMemoryAccountingTests` and `DuoConversationEarlyRefusalTests` check this
    from the logged figures.
  - A plan that does not fit is refused at open with its figures (`DuoMemoryPlanException`).
  - The first check is at step 5, right after the Intent loads and its share is measured: it uses the system prefix's row count (from the tokenizer, no forward) for the history, so a plan the weights alone sink is refused before the prefix forward, the KV and the still (about 18 s of the first real-weight refusal's 143 s; the rest was the Intent's 125 s load). On the box since: a Q6_K 45,19 split was refused that way after 130 s with the Intent open at 115.3 s, and a 448x640 conversation was refused at open after 116 s (figures in the [run section](#conversations-on-released-weights-gpu-box-report-of-2026-12-05)). The KV is allocated lazily at the first forward, so that check is a necessary condition and step 7 keeps the whole one. Both print the plan line and refuse with the same text.
  - No check runs before the Intent loads. Its share on the Realization device is not computable from the split and the quant type alone: layers the preload cannot fit are uploaded per use, so the share is capped by the device, and the available figure after the first real-weight load (2.10 GB) sat at the 2 GiB per-device reserve the split leaves, which suggests the preload fills a card to its reserve (not verified). Predicting it needs the preload's fit logic as well as `Qwen3VlChatModel.Split`'s per-layer bytes, which that method keeps private; an uncapped estimate would refuse plans the post-load check passes. The plan line after the load is the earliest measured figure.
- **Defaults and limits.**

  | Setting | Default | Limit |
  |---|---|---|
  | `MaxIntentTokens` (KV allocated whole) | 4,096 (2 GiB of F32 KV for the 32B Intent) | 32,768 |
  | `MaxNewTokens` per chunk | 128 | 1,024 |
  | History window | 51 frames | at least 34 |
  | A turn | | 600 s |
  | A typed turn | | 4,000 characters |

  Duo v1 has no voice input, so a voice clip is refused.
- **Recogniser.** `DuoSpeechSelection` resolves it for the engine, the CLI and both HTTP opens, so all of them accept and refuse the same
  references with the same messages. Nothing is downloaded.
  - `whisper` (the default when a model is named) takes a Whisper id or a Whisper model folder.
    - An id names a known size: `whisper:base`, `whisper:large-v3-turbo` or `distilwhisper:large-v3`. An unknown size such as `whisper:junk`
      is refused rather than read as base. The id is looked up only under the models root, in `audio/stt/<owner>--<name>` (`whisper:base`
      reads `audio/stt/openai--whisper-base`). If the files are missing, it is refused with that folder named relative to the root.
    - A reference whose name before any `:` is `whisper` or `distilwhisper` is an id. To use a local folder literally named `whisper`, write
      it as a path (`./whisper`).
    - A folder needs `vocab.json`, `merges.txt`, `model.safetensors`, and a `config.json` whose `model_type` is `whisper`.
    - Both forms open from the folder (`WhisperPipeline.LoadFromDirectory`), so no optional file is fetched either. The geometry is the
      release preset when the folder's name is a release's (`openai--whisper-base`); otherwise it comes from `config.json`.
    - A folder without `generation_config.json` loads with a warning: word times then use the default alignment heads, and no decode
      suppression applies.
    - An id shares the engine's STT cache with `hartsy transcribe` under its repo id (`openai/whisper-base`), so a model one of them loaded is
      reused by the other. A folder is cached under its full path.
  - `qwen3-asr` takes a release's speech folder, the one holding `recognizer/` and `forced-aligner/` (`<release>/speech`).
    - Every file the loader reads is checked first:
      - in `recognizer/`: `config.json` (`qwen3_asr`), `tokenizer_config.json`, `vocab.json`, `merges.txt` and its shards;
      - in `forced-aligner/`: `config.json` (`qwen3_asr` with a `qwen3_forced_aligner` thinker), `tokenizer_config.json` and its shards.

      The tokenizer's vocabulary comes from `recognizer/` only.
    - It opens through `Qwen3AsrDuoUserSpeechTranscriber.Open`, outside the engine's model cache. The conversation releases it inside its device
      slots.
  - A folder of the other engine is refused, naming the right engine: a Qwen3-ASR checkpoint under `whisper`, or `recognizer/` or
    `forced-aligner/` given instead of the speech folder.
  - **Placement.** A speech device (`--speech-device`, `speechDevice`) places `qwen3-asr`: one device for both models, or the recogniser's
    and the aligner's separated by a comma (`0,cpu`). Each is an ordinal of the engine's GPU kind (`1`), `cuda:N`, `vulkan:N` or `cpu`.
    The default is the engine's device. Whisper always runs on the engine's device, and a speech device given with it is refused. The
    resolver checks the syntax for the CLI, the HTTP open and the live open alike. The service builds a backend for each device other than
    the engine's before anything loads, after checking the device against the machine (`BackendFactory.Validate`). A device the machine
    lacks, a Vulkan device that fails to open, or an ordinal on an engine that runs on the CPU is refused there (400 over HTTP). With the two
    models on different devices, a decode holds each stage's device only around that stage, so the recogniser's card is free while the
    aligner runs. A device too full to take its share while the weights are placed is a memory-plan refusal (422).
  - **CPU aligner cost:** the reviewer estimated 1 to 3 s per live step when the BF16 weights were widened at each Linear.
    Holding the CPU-placed model in F32 removes that widening, but the aligner's arithmetic still runs on the CPU. The aligner on the CPU suits
    scripted CLI runs; it is not expected to keep the 0.708 s clock. The box measured 3,262 and 3,011 ms for the aligner-on-the-CPU arm
    (S1b; the pair is not labelled in the report), not a live step.
  - **Memory.** The recogniser's weights are placed on their devices right after it opens. That happens inside the device slots and before the
    Intent's share is measured. What each device took is the plan's recogniser figure for that device: on the Realization's device the plan
    line's `recogniser N GB`, on an Intent device that device's figure (its refusal names it), and on a device of its own `recogniser N GB
    on <device>`. Every plan check counts it on the device where it sits. So a recogniser that does not fit is a memory-plan refusal at open
    (422 over HTTP), not an out-of-memory error at the first spoken turn. The sizes are about 0.3 GB for whisper-base and 4.09 + 1.53 GB for
    Qwen3-ASR (see Device memory above). The plan is checked right after the recogniser is placed, before the Intent loads.
  - Refusals name no absolute path, so they can reach an HTTP client.
    - Over HTTP, missing files are a 404.
    - Files that are there but do not open are a 422 (`DuoSpeechModelException`); the server log has the cause.
    - A reference that is neither an id nor a folder under the root is a 400, with the CLI's text.
- **CLI.** `hartsy duo <folder>` runs a scripted conversation offline.
  - `script.json` names the description, the portrait, an optional user still, and timestamped `text` or `wav` turns.
  - It writes `frame_NNNN.png`, `chunks.tsv` (per chunk: decision, texts, recognition, Intent, denoise, decode, wall and end-to-end times, and
    the real-time factor), `audio.wav` and `video.mp4`.
  - Nothing is downloaded: `--model-path` is required.
  - Spoken turns need `--speech-model`: a Whisper id found under the models root or a Whisper folder, or the release's speech folder with
    `--speech-engine qwen3-asr`. `--speech-engine` is `whisper` (default) or `qwen3-asr`, and needs `--speech-model`. A script with a `wav`
    turn and no `--speech-model` is refused before anything loads, and so is a reference the engine would refuse, with the engine's message.
  - Devices: `-b/--backend` and `--gpu <ordinal>` pick the engine's device, which runs the Realization and is the Intent's first stage.
    `--intent-devices` lists the further stages, separated by `,` or `+` (`--gpu 1 --intent-devices cuda:0`). The engine's own device is not
    listed again; a repeat or an unknown selector is refused before anything loads. `--speech-device` places `qwen3-asr` (see Placement
    above) and needs `--speech-model`.
  - Exit codes: 0 written; 1 refused or failed, including when only the mux failed; 130 cancelled, with the chunks before it written.
- **HTTP.** All routes are under `/v1/native/duo/sessions`.
  - `POST` opens a session through the long-running queue.
  - `POST {id}/turns` pushes a turn: text, or a WAV of at most 128 MiB.
  - `POST {id}/next` pulls one chunk: the previous block's frames as PNG and its audio as WAV, plus the timings. It answers 204 while the
    conversation waits.
  - `POST {id}/end` publishes the last block and closes the session.
  - `DELETE {id}` closes the session. It waits for a call in flight and is idempotent.
  - Every client path (release folder, Intent quant cache, recogniser) must lie under the models root. The quant cache defaults to
    `_cache/duo-intent` there.
  - The recogniser is `speechModel` with `speechEngine` (`whisper`, the default, or `qwen3-asr`), as on the CLI. A Whisper id stays an id,
    looked up under the models root. A folder is a path under the root, relative to it or absolute. An unknown engine, an engine without a
    model, a path outside the root, or a reference that is neither an id nor a folder is a 400; missing files are a 404, and files that do not
    open are a 422. `speechDevice` places `qwen3-asr` as `--speech-device` does; one that is not a device, one given for Whisper or one
    without `speechModel` is a 400, and so is a device the server lacks, at open.
  - One conversation is open at a time by default (`MaxDuoSessions`). A second gets a 429.
  - Status codes:

    | Status | Meaning |
    |---|---|
    | 409 | A busy or ended session |
    | 422 | A memory-plan refusal; the message starts with `duo.memory.does_not_fit` and gives the figures |
    | 499 | A pull whose client disconnected |

  - The video routes refuse the conversation marker (`Extra["DuoConversation"]`).
- **Verified (CPU, Windows PC, tiny synthetic release with a tiny random Qwen3-VL Intent and fake decoders, not parity):**
  - Session, engine service and HTTP routes end to end.
  - Cancel and rerun equal to an uncancelled run.
  - Interruption, and history carry (a shorter window changes the later blocks).
  - Skipped silent and unalignable turns.
  - The distilled re-noise path.
  - Early refusals.
  - No weight left placed after a failure.
  - Decoder weights placed only around their decodes.
  - Refusals of concurrent and re-entrant calls.
  - Every HTTP refusal and race listed above, except a client disconnect mid-pull, which is not tested.
- **Not run (as of the CPU work; superseded in part, see the run section):** any released-weight conversation, CUDA or the 4090 + 3060 split,
  the spoken path with a real recogniser over HTTP, and Qwen3-ASR in the loop. Since then conversations with typed turns and Whisper-heard
  turns have run on released weights on the 4090 + 3060 (J2, S1, J3, J6). Not in the box report: a conversation with Qwen3-ASR (its one
  attempt, S2, was refused at open before #1645), and which route J2, J3 and J6 took (S1 names the CLI's `--speech-model`; L1 was the live
  route), so the spoken path over the HTTP session routes is not shown either.
- **Recogniser selection (CPU, Windows PC, 2026-12-04):**
  - the resolver's ids, folders, model-type checks, refusals and messages;
  - the CLI, the HTTP open and the live open refusing alike;
  - the service opening the selection it resolved for each engine, using a scripted recogniser behind a seam;
  - the recogniser's weights placed at open and counted by the plan, on a memory-tracking device: a plan they sink is refused before the
    Intent's first forward;
  - a tiny random Whisper folder loading from its `config.json`, opening as Duo selects it, and decoding a chunk;
  - files present but not loadable refused without a path;
  - a whisper-base folder opened as Duo selects it, hearing the saved clip on CPU.

  Qwen3-ASR opened through the selection on real or tiny weights has not run. The tiny fixture has no tokenizer, and the released weights are
  not on this PC.
- **Recogniser fit (CPU, Windows PC, 2026-12-05, tiny random checkpoints against the F32 oracle; bounds set before the first run):**
  - Tower output, relative error (max abs over max ref) at 250 and 1,737 frames:

    | Tower matrices | Bound | Measured |
    |---|---|---|
    | F32 | 2e-5 | 3.8e-7, 4.8e-7 |
    | BF16, F32 activations (the CPU path) | 2e-5 | 3.8e-7, 4.8e-7 |
    | F16, F32 activations | 1e-4 | 3.8e-7, 4.8e-7 |
    | BF16, each Linear's input rounded to BF16 (an emulation of a CUDA BF16 GEMM) | 2e-2 | 7.3e-3, 7.8e-3 |

    The tiny weights are BF16 values, so the weight-only rows differ from F32 only in how the CPU sums.
  - The aligner under the emulated BF16 GEMM: logits 5.3e-3 from the oracle, and every timestamp class within one class of it (bound one
    class; moved 0). The tiny aligner picks the same class at every slot, so this check has little power.
  - The whole tokenizer-free path (tiny recogniser and aligner) with BF16 towers under the emulated GEMM against F32 towers: the same
    words and times (bound one 80 ms class). The tiny models give one repeated class, so this check has little power.
  - The placed set leaves out the decoders' split originals and the release frees them. The footprint rule equals the bytes the tiny models
    place, with and without the splits, and gives 9.335 GB for the old placement of the released models (bound 9.31 to 9.35 GB, against the
    box's 9.33).
  - The recogniser counted on the device it sits on, with two memory-tracking devices: refused on the Realization's device, opened with it
    on `cuda:1` (the plan reports it there and nothing on the Realization's), and the aligner measured on a device of its own.
  - Device refusals (syntax, Whisper, no model, a device the factory cannot build, an ordinal on a CPU engine) on the resolver, the CLI,
    the HTTP gate and the service.
- **Not verified (2026-12-05, written before the box ran it):** BF16 towers on CUDA with the released weights (`Cuda_Bf16Towers_KeepTheF32WordsWithinOneClass` is written for
  the box: F32 against BF16 towers and a CPU aligner on the saved clip, the same words and each time within 80 ms); the new footprint
  measured on a device; any conversation with the recogniser off the engine's device; the speed of a CPU aligner (now held in F32).
  **S1b on the 4090 since closed the first two** (identical words and word times, largest difference 0 ms; towers in BF16 placed 5.618 GB
  against F32's 6.868 GB, with the aligner on the CPU 4.085 GB; the CPU aligner took 3,262 and 3,011 ms; [figures](#conversations-on-released-weights-gpu-box-report-of-2026-12-05)).
  The last two stay open: the box report has no conversation with the recogniser off the engine's device, and the CPU aligner's 3,262 and
  3,011 ms (the pair is unlabelled) were measured in that test, not in a live step.

## Live route (B9, built 2026-12-04; CPU tiny models only)

*A live dry run on released weights has run since (L1, 4090 + 3060): [run section](#conversations-on-released-weights-gpu-box-report-of-2026-12-05). The route's real-time flag stayed false; the bullets below that say no hardware holds real time still hold.*

`GET /v1/native/duo/ws` runs a conversation continuously over a WebSocket. `DuoLiveSession` (`Engine/Features/DuoConversation`) drives a
`DuoConversationSession`; the route only reads, encodes and sends.

- **Open.** The first message is `{"session": <the body of POST /v1/native/duo/sessions>, ...live options}`.
  - The session is checked by the HTTP open's code: paths under the models root, the same limits.
  - It counts against the same `MaxDuoSessions` cap (a live conversation holds a slot for the socket's life, so an HTTP open gets a 429, and
    the other way round).
  - It opens through the long-running queue.
  - The open message must arrive within `DuoLiveOpenTimeoutSeconds` (30 s) of the upgrade and is held to the server's request body limit, as the HTTP open's body is.
  - A refusal is sent as `{"type":"error","status":N,"error":{...}}` with the HTTP body, then a policy-violation close.
  - Live options: `leadChunks` (0-8, default 1), `maxAheadChunks` (1-16, default 2), `turns` (`vad` or `client`), `vadSilenceMs` (200-5,000,
    default 600), `format` (`pcm16` or `f32`), `imageFormat` (`png` or `rgb`), `inputSampleRate` (16,000 only).
- **In.**
  - Binary messages: 16 kHz mono microphone PCM, any length.
  - Text messages: `{"type":"text","text":...}` (a typed turn), `{"type":"turn_end"}`, `{"type":"video_frame"}`, `{"type":"end"}` (publish the
    last block and close), `{"type":"close"}`.
- **Turns.** With `turns: vad` the server ends a spoken turn after `vadSilenceMs` of quiet. The endpointing is `SileroVadStream`'s; the speech
  score comes from loudness (`EnergyVadModel`), not the Silero network, so it suits a close microphone in a quiet room. With `turns: client`, the
  client's `turn_end` ends one. A turn starts on the conversation's own clock (its next chunk), not the wall clock. On hardware slower than real
  time the wall clock runs ahead, and a turn placed by wall time would wait for the conversation before it could interrupt a reply. A turn
  pushed during a reply interrupts it at the next block, as in the request/response routes. Without a recogniser (`speechModel`, with
  `speechEngine` as in the HTTP open), microphone
  audio is counted and dropped and only typed turns are heard.
- **Reply latency.** A spoken turn is pushed once it has ended, and the conversation then replays it on its own clock from its next chunk: the
  turn's chunks of listening run first, and the reply follows them. So the reply starts at least the utterance's length plus `vadSilenceMs`
  after the user started speaking, plus the time those chunks take to generate.
- **Input caps (server options).**
  - `DuoLiveMaxPendingTurns` (4) closed turns may wait for the conversation, and `DuoLiveMaxPendingSeconds` (120 s) of speech while more than one
    waits; a turn alone is bounded only by the 600 s cut. A turn past either is dropped with a `warning` event. This is also the cap on typed
    turns: at most 4 wait, each at most 4,000 characters.
  - After `DuoLiveDroppedTurnLimit` (16) drops in a row (an accepted turn resets the count) the conversation ends (`ended: input_flood`) and the
    socket closes as a policy violation. Drops after that are counted but not reported again.
  - The microphone may run at most `DuoLiveMicMarginSeconds` (3 s) ahead of real time; audio past that is dropped with a `warning`. Silence earns
    no credit: the account never lags real time by more than the margin, so at most twice the margin goes through at once.
  - `DuoLiveOpenTimeoutSeconds` (30 s) bounds the wait for the open message. The caps are checked at startup.
  - A turn waits until the conversation has begun the one before it, and each push is followed by a pull, so turns neither pile up inside the
    conversation nor starve its chunks.
  - A spoken turn is cut so that, padding included, it is never longer than 600 s; speech that goes on opens the next turn.
  - A turn the conversation refuses is reported with a `warning`, never dropped silently.
- **Camera.** Frames are counted and not used: the Intent sees the open's `userImage` (or mid-grey) for every chunk, as in B7. Using the frames
  needs a Qwen3-VL vision forward per chunk and per-chunk visuals in the session's turn requests. That is not cheap, so it was not done.
- **Out.** Per output, a text `{"type":"chunk",...}` and exactly one binary message.
  - The text event carries the decision, the texts, `timings`, `pacing` and the A/V `clock`, which is block, `frameStart`/`frames` at 24 fps and
    `audioStartSample`/`audioSamples` at 32 kHz on one clock. Chunk k carries block k − 1, and the end carries the last block.
  - The binary message is the frames (PNG or raw RGB; the server has no JPEG encoder) and then the interleaved stereo audio.
  - `stats` arrive every 8 chunks and at the end; `ended` carries the reason (`client`, `context_limit` or `input_flood`); `warning` events
    report dropped or refused turns and microphone audio dropped for running ahead.
  - A message past the 8 MB limit mid-conversation is answered with a 400 `error`, then the final `stats` and a policy-violation close.
- **Loop and back-pressure.** One worker owns every call (the session takes one at a time). It pushes the closed turns, otherwise pulls the next
  chunk, and waits while the conversation has nothing to run. The session renders nothing without a turn, so the output pauses and its clock does
  not advance. Finished chunks wait in a bounded queue of `maxAheadChunks`; when it is full the worker stops pulling. Nothing is dropped,
  because every block is already in the history. Each push and pull takes a long-running queue slot, as the HTTP routes do. Since the
  conversation was admitted at the open, those calls wait for a slot (`EnqueueAdmittedAsync`) instead of being refused when other clients
  have filled the queue, so ordinary load delays a conversation but does not end it.
- **Pacing.** `PacedClock` (`Core/Runtime`) is the slot arithmetic `DuplexVoiceSession` used, now shared by both:
  - output k goes out in slot k (one chunk length per slot);
  - an output ready after a client holding `leadChunks` needed it is late;
  - a stall past the lead plus two slots restarts the clock from it;
  - after a wait for a turn the clock restarts without counting a late output.
- **Honesty.**
  - `stats` give `chunksPerSecond` (the realised cadence, over producing time) against `realTimeChunksPerSecond` (1.41) and `realTimeFactor`.
  - Latency histograms (count, mean, p50/p90/p99, max, buckets with 708 ms as a bound) cover each stage: recognition, intent, denoise, decode,
    pull, endToEnd, send and lateness.
  - `realTime.capable` is false until a window of 8 chunks has been measured. It turns true only when the 90th percentile of the window's raw
    end-to-end times (with 8 chunks, their largest) is at most 708 ms and no output in it was late.
  - No hardware the project has measured holds it: JOB B1e measured a denoise step on the 4090 at 4.6 to 6.9 s (merge-at-load route, 320x384 to 640x1024, 2 steps per block).
    The live dry run L1 on released weights (distilled INT8, 4 steps) measured a cadence of 0.002 chunks/s against the 1.412 needed (inter-arrival mean 406 s against 708 ms) and left the flag false.
- **Lifetime.** A client that closes or drops cancels the pull in flight between denoise steps. On every way out the worker stops, the
  conversation is disposed (inside the device slots) and the cap slot is released.
- **Soak client.** `tools/DuoLiveClient` streams a WAV, looped with gaps, as a real-time microphone. It records each chunk's arrival, pacing, clock
  and timings (`chunks.tsv`), the last statistics (`stats.json`), every frame and the soundtrack, and a summary. It also checks that frames and
  audio start within one sample of each other and follow on with no gap. It uses the standard library only.
- **Verified (CPU, Windows PC, the tiny release as in B7, not parity):**
  - the handshake and a typed turn paced out a slot apart, with 17 PNG frames and 22,667 stereo samples per block on one clock;
  - the end with the last block, the final statistics with every stage, and the close;
  - the refusals the HTTP open gives, and the shared cap both ways;
  - a dropped client freeing the cap;
  - microphone speech through the VAD heard by a scripted recogniser;
  - back-pressure (the worker stays a fixed number of chunks ahead);
  - idle restarts without a late output, the real-time flag off when slow and on when fast;
  - device memory released after a stop mid-run (memory-tracking device);
  - the soak client end to end;
  - the energy VAD finding one turn per repetition of the saved speech clip looped as the soak streams it;
  - the 600 s cut in both turn modes, refused turns reported, a typed-turn flood capped, fair and ended as `input_flood`, a microphone far
    ahead of real time cut;
  - a full long-running queue delaying a conversation without ending it, and an oversized message refused with the final statistics.
- **Not run (as of the CPU work; superseded in part):** any released-weight live conversation, CUDA, the 4090 + 3060 soak, Whisper or Qwen3-ASR behind the VAD,
  and a browser client. Since then one released-weight dry run ran (L1: 4 chunks delivered, a recogniser heard 10 words, 4 late chunks, flag false);
  it is a dry run, not the soak, and the report does not restate its recogniser or the VAD's part in it. Not shown: Qwen3-ASR behind the route (its recogniser is unstated), a long soak, a browser client. There is no viewer page: the API serves no static assets.

## First run on released weights (2026-11-27)

JOB BL: `duo-v1-causal` on the `Duo-1.0-causal-base` release, `main` at `981965f36`, RTX 4090, host with 62 GiB of RAM (56 GiB available), the run's cgroup capped at 54 GiB, `vram.noAutopromote=true`, 320x384, 2 steps (the release runs 50), history window 34 frames. **The Intent rows, reference latent and noise were random draws, so the pictures mean nothing. This shows loading, merging, shapes, memory and time. It is not parity.**

| | A: 1 block | B: 2 blocks |
|---|---|---|
| Exit | 0 | 0 |
| Output | 17 PNG frames, 22,667 audio samples per channel | 34 PNG frames, 45,334 samples in each of 2 channels, mp4 muxed |
| Wall | 660 s | 942 s (`time -v` 15:42.66), budget 1800 s |
| Step intervals printed by the CLI | [2/2] 93,795 ms | [2/4] 93,652 ms, [3/4] 188,486 ms, [4/4] 93,652 ms |
| Peak host RSS | 56,564,256 kB (53.9 GiB) | 56,744,172 kB (54.1 GiB) |
| GPU-wide memory peak | 16,697 MiB, about 436 MiB of it SwarmUI's | 16,898 MiB |

Both merged 317 LoRA modules into 213 weights, loaded 560 video VAE and 1087 audio VAE tensors, held 842 history rows and produced no nonfinite latent. A logged the DiT as streamed (68.06 GB with its reserve against 13.99 GB free). The CLI prints the time since the previous step, so the first step has none, and B's [3/4] spans block 0's commit and decoder calls as well as block 1's first step (from the code). Load, merge and decode times are not logged. A first attempt at B, on a 754 s budget, was killed after 757 s in step 4 of 4, before any output was written. Evidence on the server: `/home/hartsy/evidence/peer-job-bl-2026-11-27/` (B in `outB/`).

Host memory, sampled every 3 s from start to exit of B: `RssAnon` peaked at 40,394,248 kB (38.5 GiB) and `RssFile` at 27,962,684 kB (26.7 GiB), not at the same moment; the cgroup peaked at its cap while page cache was reclaimed. A sample over only the last 61 s of the killed attempt read `RssAnon` 38.2 GiB, `RssFile` 9.0 GiB, cgroup anonymous 38.2 GiB and cgroup file 15.6 GiB. The anonymous peak (41.4 GB) agrees with the computed 40 GB of merge copies. Peak RSS is higher than that because it also counts the mapped checkpoint pages resident at the time, which the kernel can drop. B's peak reads 0.1 GiB over the cap; mapped pages that another cgroup had cached would count in RSS and not against the cap (a possible cause, not checked).

## JOB B1: the 1.0 causal release, both host-memory routes (2026-12-04)

`duo-v1-causal` on `Duo-1.0-causal-base`, RTX 4090 (24 GB), Linux box, engine = PR #1606 head `0707382` (not the later main of the rerun below), 320x384, 2 steps, run-folder inputs random draws. **The pictures are not quality evidence; this is not parity.** Two routes, same inputs. The load-time route merges the LoRA at load and computes the AdaLN tables at load (2A, 2B). The merged route reads `merged-1.0-causal` (a `--drop-adaln` `DuoRepack merge`, which needs the tables file) from disk under a 40 GB memory cap (`MemoryMax 40G`); its log reads `Reading the merged repack` (4A, 4B).

| | 2A: load-time, 17 frames | 2B: load-time, 34 frames (2 blocks) | 4A: merged, 17 frames | 4B: merged, 34 frames |
|---|---|---|---|---|
| Wall | 424.8 s | 440.3 s | 271.4 s | 223.9 s |
| Max RSS | 53.85 GiB (`RssAnon` peak 39.47, `RssFile` peak 37.23) | 54.11 GiB (`RssAnon` 39.22, `RssFile` 38.38) | 2.93 GiB (`RssAnon` 0.81, `RssFile` 1.58) | 2.93 GiB |
| GPU memory peak | 15,845 MiB | 15,818 MiB | 16,555 MiB | 16,557 MiB |
| Load to first denoise | at most 421 s (log-flush bound) | at most 433 s | at most 267 s | at most 219 s |
| Denoise calls | 4,597 ms | 4,598, 9,297 and 4,654 ms | 16,082 ms | 27,433, 23,215 and 11,557 ms |

**The tradeoff.** The merged route takes the host memory from about 54 GiB to 2.9 GiB and shortens the wall time, but each denoise call is slower (4.6 s against 11 to 27 s). The expected cause is that the 38 GB of merged shards are read from disk again during the run under the 40 GB cap; JOB B1b below measured calls from about 11 s to about 106 s on the same route, and [JOB B1c](#job-b1c-the-merged-route-repeated-with-host-disk-reads-sampled-2026-12-04) shows that the time follows whether the merged shards are resident in the host page cache (warm 11 to 15 s per step, cold about 140 s). **Byte comparison, same inputs:** 4A against 2A, 17 of 17 PNGs and `audio.wav` identical; 4B against 2B, 34 of 34 PNGs and the audio identical. The merged route reproduces the load-time merge's result exactly on these two runs. 2A and 2B were not compared with JOB BL's frames (no JOB BL reference frames exist on the box), so nothing is said about whether they differ.

Repack that made the merged route's inputs (`DuoRepack` from PR #1606 head, CPU): `tables --stage causal` 125.0 s, peak RSS 24.38 GiB, 942 MB output; `tables --stage distill` 12.9 s, peak RSS 24.36 GiB, 93 MB; `merge --drop-adaln` of the 1.0 causal LoRA 521.8 s, peak RSS 3.73 GiB, 38 GB output, manifest `sources.lora_sha256` `36a14c91142a15321d0d1e40257afb8ab4ddf1c5eddbb8723eca18d83d0620e1` (the 1.0 causal `__0_0.distcp` of the pins table).

**Not verified:** pictures or quality, parity with upstream, a conditioned generation, and the later engine main (these ran at `0707382`).

## Rerun with the AdaLN tables: distilled and 1.2 releases (2026-12-04)

`duo-v1-distill` and `duo-v1-2-causal` on released weights, RTX 4090 (24 GB), Linux box, engine main `cd1651d31`, LoRA merged at load, AdaLN tables read from file, 320x384, shared 64 plus body 16 text rows, run-folder inputs random draws. **The pictures are not quality evidence; this is not parity.** Both LoRA releases ran: `Duo-1.0-distill` @ `2ac57adb` (`__0_0.distcp` sha256 `27b0188a15d7d52872db0005022c9737c3b128fdde9df360237aa0798a165bd4`) and `Duo-1.2-causal-base` @ `d65767bc` (`05332963e83056c3b3352329fdd55e84fb46881170f7889ddebf7ce7eede88a7`), both as pinned in the table at the top.

| | distill, 4 steps, 17 frames | distill, 4 steps, 34 frames (2 blocks) | 1.2 causal, 2 steps, 17 frames | 1.2 causal, 2 steps, 34 frames |
|---|---|---|---|---|
| Exit | 0 | 0 | 0 | 0 |
| Wall | 314.6 s | 339.9 s | 305.5 s | 322.1 s |
| GPU memory peak | 15,777 MiB | 15,893 MiB | 14,945 MiB | 15,973 MiB |
| Denoise call | about 4.5 s | block 2's first call 9.0 s, the others 4.5 s | 5.2 s | not recorded |
| Max RSS | 54.20 GiB (`RssFile` 26.5, `RssAnon` 38.9 GiB) | not recorded | not recorded | not recorded |

Every run logged `merged 317 LoRA modules into 213 weights` and `AdaLN tables: 5 times` (distill) or `51 times` (causal), loaded the Video VAE (560 tensors) and the Audio VAE (1087 tensors, 32000 Hz), held 842 history rows and produced 17 frames and 22,667 samples per channel (34 frames and 45,334 for two blocks). From load to the first denoise took about 4 min 49 s (an upper bound: the log is buffered). The DiT (42.04 GB) streamed against 13.4 GB free.

**Not verified:** pictures or quality, parity with upstream, a conditioned generation (the Intent rows are random), and the host cap of these runs (not recorded). Max RSS and its split were recorded for the first column only. No speed or memory comparison with JOB BL is made.

## JOB B1b: the 1.2 causal and distilled releases on the merged route (2026-12-04)

`duo-v1-2-causal` and `duo-v1-distill` read from a `DuoRepack merge --drop-adaln` output, RTX 4090 (24 GB), Linux box, engine main `cd1651d31`, `MemoryMax 40G`, tables file v2 (with `backbone_identity`), 320x384, run-folder inputs random draws. **The pictures are not quality evidence; this is not parity.**

Merges (CPU): 1.2 causal 542.5 s wall, peak RSS 3.73 GiB, 38 GB output, manifest `lora_sha256` `05332963…88a7` (equals the 1.2 `__0_0.distcp` sha256 of the pins table); distilled 394.2 s, peak RSS 3.72 GiB, 38 GB, `lora_sha256` `27b0188a…5bd4` (equals the distilled `__0_0.distcp` sha256).

| | 7A: 1.2, 2 steps, 17 frames | 7B: 1.2, 34 frames | 8A: distill, 4 steps, 17 frames | 8B: distill, 34 frames |
|---|---|---|---|---|
| Exit | 0 | 0 | 0 | 0 |
| Wall | 480.5 s | 790.6 s | 262.9 s | 293.9 s |
| Load to first denoise | at most 51 s | at most 45 s | at most 46 s | at most 49 s |
| Denoise calls | 107,101 ms | 105,988, 211,154 and 105,579 ms | 11,925, 11,542 and 11,204 ms | 42,908, 27,321, 11,634, 22,739, 11,188, 11,288 and 11,143 ms |
| Max RSS | 3.19 GiB | 3.35 GiB | 2.98 GiB | 3.37 GiB |
| GPU memory peak | 16,507 MiB | 16,539 MiB | 16,533 MiB | 16,539 MiB |

Every log read `Reading the merged repack` and none read `merged 317 LoRA modules`. The frames and `audio.wav` are byte-identical to the merge-at-load runs of the rerun above (7A to the 1.2 17-frame run, 7B to the 1.2 34-frame run, 8A and 8B to the distilled 17- and 34-frame runs). Load to first denoise was 45 to 51 s on the merged route against about 4 min 49 s for merge-at-load (the rerun's figure; both are upper bounds, the log is buffered). Host RSS stays near 3 GiB, as for the 1.0 causal release in JOB B1. The wall time is lower than merge-at-load for the distilled (262.9 s against 314.6 s at 17 frames, 293.9 s against 339.9 s at 34) and higher for 1.2 (480.5 s against 305.5 s, 790.6 s against 322.1 s).

The denoise calls varied widely: about 106 s per call for 1.2, about 11 s for the distilled, and 11 to 27 s earlier for the 1.0 causal release (JOB B1). JOB B1c below repeated the route and explains the spread: the time depends on whether the merged shards are resident in the host page cache. The dirty and writeback state of the page cache during these runs was not recorded.

**Not verified:** pictures or quality, parity with upstream, a conditioned generation.

## JOB B1c: the merged route, repeated, with host disk reads sampled (2026-12-04)

`duo-v1-2-causal` and `duo-v1-distill` on the merged route (`DuoRepack merge --drop-adaln` outputs of JOB B1b), RTX 4090 (24 GB), Linux box, engine main `cd1651d31`, 320x384, 17 frames (one block), run-folder inputs random draws, tables file v2. **The pictures are not quality evidence; this is not parity.** The merged shards are read from `md0`, a RAID0 of two disks (`sda` and `sdb`) whose reads cap at about 300 MB/s. Each run sampled `md0` read bytes and the run's cgroup memory counters, with `MemoryMax` as listed.

| | 9A1: 1.2, 40G, first run after the repack | 9A2: 1.2, 40G, repeat | 9A3: 1.2, 40G, repeat | 9B: 1.2, 54G, warm | 9C: distill, 4 steps, 40G, cold after the 1.2 runs |
|---|---|---|---|---|---|
| Wall | 288.8 s | 144.9 s | 79.6 s | 66.6 s | 881.5 s |
| Denoise | one step, 14,595 ms | 13,385 ms | 11,184 ms | 11,647 ms | 142,649, 142,043 and 142,019 ms per step |
| `md0` reads, whole run | 69.8 GB | 19.1 GB | 7.3 GB | 1.7 GB | 239.4 GB |
| `md0` reads during denoise | 59.4 GB (mean 242 MB/s) | 7.1 GB | 0 | 0 | 235.1 GB (mean 275 MB/s) |
| cgroup file-cache peak | 38.1 GiB | not recorded | 6.2 GiB | not recorded | 20.5 GiB (current 21.9) |
| GPU memory peak | 16,551 MiB | not recorded | not recorded | not recorded | not recorded |

Dirty never exceeded 1 MB and Writeback never exceeded 0.3 MB in any B1c sample, so pending writes did not hold up the reads in these runs. (The dirty state during JOB B1b's runs was not recorded.)

**What decides the denoise time on the merged route: whether the 38 GB of merged shards are resident in the host page cache.** Warm, a step takes 11 to 15 s (9A1 to 9B). Cold, a step takes about 140 s (9C): about 42 GB re-read per step at about 290 MB/s, the speed the disks give. Over three repeats of the 1.2 release, the reads during denoise fell from 59.4 GB (9A1) to 7.1 GB (9A2) to none (9A3), and the step time fell with them. The host cache holds one release's weights at a time: 9C, run after the 1.2 runs, found the distilled shards cold and read 235.1 GB during its denoise. This replaces the earlier "unexplained" wording for B1b's 106 s and 11 s calls; B1b did not sample disk reads or the cache, so which state each of its runs started in is not recorded.

**Not isolated: the memory cap.** The 40 GiB cap is not shown to be the cause. 9C re-read its shards on every step under 40G while its cgroup held only 21.9 GiB. 9B ran warm under 54G, so it cannot tell a cap effect from a cache effect. A clean test needs the same cold state under 40G and under 54G; it was not run.

**Consequence.** The merged route is best when the host can keep the merged shards cached. Where it cannot, the merge-at-load route (JOB B1 and B1d: 4.6 to 5.5 s per step, 54 GiB RSS) is faster per step but loads for about 4 min 40 s cold.

## JOB B1d: the merge-at-load route at three sizes (2026-12-04)

`duo-v1-2-causal` (release 1.2 causal), merge-at-load route, RTX 4090 (24 GB), Linux box, engine main `cd1651d31`, `MemoryMax 54G`, one block (17 frames), `--steps 2`, seed 1, `--duo-window-frames 34`, run-folder inputs random draws. **The pictures are not quality evidence; this is not parity.**

| | 320x384 | 448x640 | 640x832 |
|---|---|---|---|
| Result | completed | completed | **failed during the decode** |
| Wall | 308.8 s | 311.8 s | not recorded |
| Load to first denoise | at most 281 s | at most 283 s | not recorded |
| Denoise step | 5,210 ms | 5,507 ms (+6%) | 5,784 ms (step 2; +11%) |
| GPU memory peak | 15,812 MiB | 20,510 MiB | sampler peak 21,408 MiB, below the true peak |
| Max RSS | 54.43 GiB | 54.81 GiB | not recorded |
| History | 2.41 GB against 13.44 GB free (streaming) | 5.17 GB against 13.44 GB free | 9.30 GB against 13.45 GB free, at denoise start |

The 640x832 run failed after its second denoise step with `OutOfVramException`: the driver refused a 71 MB allocation, with 50 MB of 24,082 MB free. 640x1024 was not run. Load to first denoise is about 4 min 40 s at every size (the log is buffered, so each figure is an upper bound); the backbone read of about 53 GB from a cold cache dominates it. The per-step time grew 6% and 11% over the 320x384 reference.

The failure was in block 0's history commit, not the decode (see [troubleshooting](../Checklists/TROUBLESHOOTING.md#video-specific-bugs)); PR #1620 fixed it, measured in [JOB B1e](#job-b1e-the-decode-fit-fix-at-five-sizes-2026-12-04).

**Not verified:** pictures or quality, parity with upstream, a conditioned generation.

## JOB B1e: the decode-fit fix at five sizes (2026-12-04)

`duo-v1-2-causal` (release 1.2 causal), merge-at-load route, RTX 4090 (24 GB), Linux box, `MemoryMax 54G`, one block (17 frames) unless noted, `--steps 2`, seed 1, `--duo-window-frames 34`, run-folder inputs random draws, PR #1620. Reference: the pre-fix JOB B1d runs above (engine `cd1651d31`). Metrics: exit, decode mode from the plan line, denoise step, GPU memory peak, smallest free memory at a decode. **The pictures are not quality evidence; this is not parity.**

| Head | Size | Result | Decode | Denoise step | GPU peak | Before the fix (B1d) |
|---|---|---|---|---|---|---|
| `e9cf48ce6` | 320x384 | completed | placed | 5,242 ms | 14,764 MiB | 5,210 ms, 15,812 MiB |
| `e9cf48ce6` | 448x640 | completed | placed | 5,653 ms | 18,513 MiB | 5,507 ms, 20,510 MiB |
| `e9cf48ce6` | 320x384, 34 frames | completed | placed | 4,694 / 9,233 / 4,618 ms | 14,737 MiB | |
| `e9cf48ce6` | 640x832 | completed | placed | 6,239 ms | 22,834 MiB | failed with `OutOfVramException` |
| `e9cf48ce6` | 640x1024 | exit 0 | the video decoder's placement ran out of memory (a 128 MB request, 65 MB free); fell back to uploading per call | | | not run |
| `e9cf48ce6` | 1024x1280 | refused early: exit 1 after 9 s, `needs about 27.34 GB` | | | | not run |
| `46304cd5e` | 640x832 | completed | placed; smallest free at a decode 1,577 MB | 6,216 ms | 22,953 MiB | failed |
| `46304cd5e` | 640x1024 | completed | uploaded per operation, as planned; no placement warning, no out-of-memory | 6,863 ms | 18,620 MiB | not run |
| `46304cd5e` | 640x1280 | completed | uploaded per operation, as planned | 7,413 ms | 20,537 MiB | not run |

An earlier head of the same PR (`777cac217`, before the 1.5 GiB placement margin) placed 640x832 with 1,400 MB smallest free (GPU peak 23,105 MiB, placement 34,363 ms). At 640x1024 the placement ran out of memory twice (30.3 to 30.5 s per attempt), after which the run fell back and finished in 852 s wall. Those two runs set the margin.

**What this shows:** on the 4090, 640x832, 640x1024 and 640x1280 now complete in one block, where 640x832 failed before. The smaller sizes peak 1.0 to 2.0 GiB lower at about the same step time. An oversize request is refused in seconds, before the load.

**Not verified:** two blocks at 640x832 or 640x1024 (JOB J6 did not run), a conditioned generation, picture or audio quality, parity with upstream, and the default with auto-promotion on. The recipe turns auto-promotion off for its own run; the logs quoted here do not show the knob, so that is not shown on the GPU.

## Int8 repack of the Realization DiT (B8, 2026-12-04)

`DuoRepack quantize --merged <dir> --out <dir> [--group 256] [--full-precision none|<layer,...>]` reads a `DuoRepack merge --drop-adaln` output (the LoRA already merged and rounded into BF16 as upstream merges it) and writes it in the layout of the published MiniMax-H3 image int8 build. The four linears of each of the 50 blocks (`attn.qkv_proj`, `attn.out_proj`, `mlp.fc1`, `mlp.fc2`) become ConvRot-rotated I8 rows (`.weight`), an F32 per-row `.weight_scale [rows, 1]` and a `.comfy_quant` descriptor `{"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256}`. Every other tensor is copied byte for byte. The output folder must be new or empty; the merge it reads is checked against its manifest and never written.

**Kept as stored (BF16 or F32):** norms and q/k norms, both patch projections, `condition_proj`, the time embedder, the two token-refiner blocks (text rows only), the final layer (its `adaln_proj` and both heads), `rope.inv_freq`. The block `adaln_proj` layers are absent; the AdaLN tables replace them. This set matches the header of the published H3 image int8 build (read 2026-12-04: the same four linears of the 50 blocks are I8, token refiner and final layer BF16/F32) and the `ignore` list of the ModelOpt FP8 release (plan §2.2).

**Size, computed from the shapes (the two repacks of [JOB Q](#job-q-the-int8-repack-of-the-realization-dit-on-the-4090-2026-12-04) came out at 21,004,279,943 and 21,004,279,942 B):** 50 × (21,504 × 5,376 + 5,376 × 7,168 + 28,672 × 5,376 + 5,376 × 14,336) = 19,267,584,000 int8 weights (19.27 GB) plus 12 MB of scales, plus about 0.84B BF16/F32 parameters (about 1.7 GB on disk): about 21.0 GB on disk, against 40.2 GB for the BF16 `--drop-adaln` merge (the 38 GB JOB B1 recorded is 37.5 GiB; this section counts GB as 10^9 bytes). In memory the engine holds those 0.84B parameters as F32 (about 3.4 GB), so the int8 DiT takes about 22.6 GB of weights, against 42.0 GB for the BF16 one (38.5 + 3.4; the runs logged 42.04 GB).

**Loader.** The recipe reads it in `realization/merged` like a BF16 merge: the manifest names `DuoRepack quantize`, format `int8_tensorwise` and `drop_adaln true`, and carries the merge's `lora_sha256`, `backbone_identity`, family, alpha, qkv input, heads and head dim, checked as for a merge (another release's LoRA or family is refused). It also records the merge folder and the sha256 of the merge's manifest as provenance; nothing checks that hash at load. The table file is required. A block linear that does not arrive as `int8_tensorwise` I8 with its row scale, a repack without the four linears of every block, and int8 weights in a folder whose manifest names a BF16 merge are refused at load. CUDA keeps the rows packed: its resident int8 GEMM rotates the activations and quantizes them per token (W8A8). A backend without an int8 path (the CPU) widens them to BF16 on the host.

`--full-precision` (none by default, as in the published H3 image int8 build) stores the named layers unrotated with `full_precision_matrix_mult`. CUDA then dequantizes them on the device and runs a dense GEMM, so their activations are not quantized. That is per-row int8 weights, **not BF16**, despite the flag's name. They are unrotated because the device unpack takes unrotated rows only (and needs the device dequant kernels); a rotated full-precision layer would be dequantized on the host on every call. The H3 MLP calls fc2 through a plain linear, which that unpack serves (read from the code; Q7 and Q9 of [JOB Q](#job-q-the-int8-repack-of-the-realization-dit-on-the-4090-2026-12-04) then ran it on released weights).

**Measured on the CPU (this PC, 2026-12-04, commit `aadd97057`).** The int8 path here is the CPU's (weight-only: dequantized to BF16, F32 activations), so none of these rows includes CUDA's activation quantization.

| What | Checkpoint | Reference | Metric | Result |
|---|---|---|---|---|
| Decode error per tensor class, real shapes | H3 image DiT `minimax_h3_image_pruned_bf16.safetensors` (trained H3 block linears with Duo's four block shapes; **not the Duo weights**, which are not on this PC), blocks 0, 16, 33, 49 | the BF16 weights | relative L2 of the weight, and of its product with 8 Gaussian input rows | qkv 9.40e-3 to 9.45e-3, out_proj 1.00e-2 to 1.24e-2, fc1 9.40e-3 to 9.44e-3, fc2 9.90e-3 to 1.01e-2 (products within 1% of these); bound 2e-2 set before the run |
| Codec against the published H3 image int8 build (a characterisation; its threshold was set after the first reading) | the same file and `minimax_h3_image_pruned_int8_convrot.safetensors`, block 0 | the published int8 rows | scales; levels | scales equal to 2.1e-7 relative; levels equal for 91.8 to 94.1%, one step apart for the rest except 14 of 385M levels (two steps). The cause is traced: the published quantizer divides in BF16, its levels being `round(bf16(bf16(v) / bf16(s)))` of the rotated row `v` and the stored F32 scale `s` (on 32 rows of each block-0 linear, 3 to 4 levels in 172k to 459k differ from that formula, 8.7e-6 to 1.7e-5), and BF16's spacing of 0.5 for quotients from 64 to 127 gives the two-step cases. This codec rounds the exact F32 quotient; scales, rotation and row order are the same, so the loader reads both |
| Decode error per tensor class | synthetic DiT, hidden 256, 4 heads of 128, ffn 512 (out_proj and fc2 rotate two groups of 256 per row), 4 blocks, one input column in 64 scaled by 8 | BF16 weights | relative L2 | 7.4e-3 to 8.0e-3 rotated; 2.0e-2 to 2.4e-2 unrotated (the full-precision storage) |
| Per-block output error | same model, first chunk, 2 Euler steps | BF16 run, same inputs and noise | relative L2 of the clean video latent | one block int8: 2.5e-3 to 3.1e-3; all four: 5.4e-3; bound 5e-2 set before the run |
| Rollout drift | same model, 6 chunks, history window of 2 chunks (evicting from chunk 2), replayed noise | BF16 rollout with its own history | relative L2 per chunk | 5.3e-3 to 5.9e-3, largest over first 1.08; bounds 5e-2 per chunk and growth ≤ 4, set before the run; measured before the eviction-order fix of 2026-12-08 (PR #1666), engine against engine, not rerun since |
| Recipe end to end | the synthetic release of the recipe tests (hidden 8, ConvRot group 4) | the BF16 merge it was made from | soundtrack max abs, frame max byte | 3.5e-6, 1 level |

What the CPU rows measure: weight error alone (no activation quantization), compounding over 6 chunks of a random 4-block model at 2 steps; their bounds sit about 10 times above the measured values, so they catch a broken codec or loader, not a subtle loss. They say nothing about 50 trained blocks.

**Measured on CUDA (this PC's RTX 3060, 2026-12-04, same commit, `DuoInt8GpuTests`, the synthetic DiT above).** With the rows packed, the resident int8 GEMM ran: the first chunk differs from the same int8 weights dequantized beforehand by 5.07e-3 relative L2 (a host-dequant fallback would give 0). Against the BF16 weights: packed int8 5.99e-3, dequantized int8 5.61e-3. The six-chunk rollout on CUDA, int8 against BF16: 5.97e-3 to 6.43e-3 per chunk, growth 1.07 (same bounds). These are the only measurements that include CUDA's activation quantization; 50 trained blocks need the box job.

**Fit, computed, not measured.** At 320x384 the int8 DiT (about 22.6 GB of weights in memory), plus the activation reserve and 2.4 GB of history, does not fit beside the codecs on the 4090, as main places them (13.4 GB free at denoise in JOB B1d). It streams like the BF16 DiT, but each step re-uploads about 22.6 GB instead of 42.0 GB. The host page cache needs the 21.0 GB file warm instead of the 40.2 GB merge, so a 40 GiB cap leaves room for it. Whether it can stay resident when the codecs are placed only around decodes depends on the activation reserve at each size. That belongs to the memory plan of PR #1620 (not on main at this commit) and is not decided here. JOB Q measured the runs: the DiT streamed at 22.77 GB, and the GPU peaks are in its table.

**The ModelOpt FP8 release (`Duo-1.0-distill-quant` @ `3198ac8a`, 47.0 GB) has no reader.** Facts from the research pass (header of shard 1): F8_E4M3 `qkv_proj`, `out_proj`, `mlp.fc1` and `mlp.fc2` with an F32 per-output-channel `weight_scale`, dynamic per-token FP8 activations at run time, everything else BF16, including the 26 GB of block `adaln_proj`. It is the distilled LoRA merged and then quantized, and upstream's offline runtime dequantizes it to BF16. No copy is on this PC or recorded on the box, and `ApplyFp8ScaledDequant` takes a scalar `weight_scale` only. It is deferred: the int8 repack of the distilled merge covers the same need from files already on the box.

**Not built:** a Q8_0 GGUF form of the DiT (the weight-error gate for building it was not met and the reader accepts only `int8_tensorwise`; see the Q8_0 investigation in JOB Q). **Not verified (when written; the CPU and 3060 rows above are still synthetic):** the Duo weights on CUDA, speed, VRAM and host memory ran afterwards in JOB Q. The first run **failed the pre-set drift bound**, and the later runs (fc2 unrotated, 12 blocks, a TF32-off control) showed that criterion cannot discriminate quantizers; the repack stays an opt-in lower-memory mode and is not the default for the causal release. Pictures and quality were never checked.

## JOB A1: Qwen3-ASR and the forced aligner on the released weights (2026-12-04)

`Qwen3-ASR-1.7B` and `Qwen3-ForcedAligner-0.6B` as shipped in the `speech/` folder of `Duo-1.0-causal-base` @ `345945e9`, the three files of the [speech table](#speech-front-end-b6b-read-2026-12-04), sha256 checked against the HF LFS values (recognizer shards `a4cd1f1a…` and `6e0b9d9e…`, aligner `47831d0e…`). Engine main `81d9f2010` (PR #1627), the GPU box's RTX 3060 (12 GB, Linux; not the Windows PC's 3060), CUDA. `Qwen3AsrDuoUserSpeechRealWeightsTests` passed 2 of 2 (`Cuda_WholeClip_AndStream`, `Released_RecognizerHead_EqualsItsEmbedding`). Input: `user_speech_16k.wav` of the Duo tests, 4.31 s, 'Hello there. Please turn the lights on in the kitchen.' **Not parity: no upstream run exists on these weights, and the word times are checked against Whisper-base's, which are not ground truth.**

| | Result |
|---|---|
| Recognition | language English; text exactly that sentence; 15 tokens |
| Load | 3.4 s |
| Whole clip | 2,892 ms cold, 443 ms warm |
| Streamed (10 chunks, 0.708 s clock) | median 269 ms, max 319 ms per chunk; final text `Hello there Please turn the lights on in the kitchen` |
| Memory | device peak 7,087 MiB (baseline 322 MiB); host VmHWM 11.96 GiB, RssAnon 7.08 GiB; test wall 13.9 s |
| Head | `lm_head` equals `embed_tokens` byte for byte (622,329,856 B each) |

Word times (s), start-end: Hello 0.080-0.480, there 0.480-0.800, Please 1.760-2.000, turn 2.000-2.320, the 2.320-2.320 (zero length, as the aligner output it), lights 2.320-2.720, on 2.720-2.880, in 2.880-2.960, the 2.960-3.040, kitchen 3.040-3.520. Against the Whisper-base times in `user_speech_16k.words.txt` they lie within -0.08 to +0.18 s.

**Not verified:** parity with upstream `qwen-asr` on the real weights (no reference environment on the box); CUDA beyond this clip; Japanese or Korean alignment; long recordings (the 180 s chunking); Vulkan.

## JOB I1: the Intent on released weights (2026-12-04)

The Duo Intent, Qwen3-VL-32B plus the rank-8 adapter (`intent/` and `intent_adapter/` of `Duo-1.0-causal-base` @ `345945e9`), through the [Intent fit](#intent-fit-b8-built-2026-12-04-not-yet-run-on-released-weights) route (PR #1618 on main). GPU box (Linux): RTX 4090 24 GB + RTX 3060 12 GB, 62 GiB of host RAM, a RAID0 of two spinning disks (`md0`, about 290 MB/s sequential) under the source. **The chat is synthetic (10 chunks, a moving red square), and the Intent is not compared with BF16 or upstream: no reference can run (66.7 GB of BF16 fits neither card nor the host).**

| Step | Checkpoint, backend, commit | Result |
|---|---|---|
| J0b: tiny CUDA packed-weight plus LoRA test | tiny model, 4090, engine main with #1618 (commit not recorded) | 1 passed; largest relRMS against the CPU 7.497e-3 (bound 1e-2); two-stage against one-stage 0 (bound 1e-5) |
| Q6_K cache conversion | the released Intent, main `6c1177888` (PR #1634 converter), `MemoryMax 52G` | 25,598,404,224 B (24,412 MiB) in about 9 min (10:06 total); reported 220 GB/h (194-247 per minute); `md0` reads mean 160 MB/s, max 259; testhost CPU mean 170% of one core; VmRSS peak 42.65 GiB (RssAnon 18.49 GiB) |
| Q6_K load (`Load_ReportsPlacementMemoryAndTime`) | same | Passed. 4090 layers [0,45), 3060 layers [45,64). After load 4090 20,604 MiB (weights 18,364), 3060 9,403 MiB (weights 8,757); after one forward 21,598 and 10,045 MiB |
| Q6_K generation (`Generate_PrintsDecisionsAndSpeed`) | same, cache read not rebuilt, 4,096 max tokens | Passed in 20 s. 19 one-token steps at 62 ms (16.23 tok/s); prefill 11 segments, 1,024 tokens, 6.2 s |
| Q4_K cache conversion (J3) | PR #1634 converter (commit not recorded for this run) | 17,553,204,864 B (16,740 MiB) in 8 min 14 s; reported 162 GB/h (144-185 per minute) |
| Q4_K generation (J3) | same, layer split 4090 [0,48), 3060 [48,64), cache read not rebuilt | Passed in 20 s. 22.56 tok/s (44 ms per one-token step) in the summary lines |

The reported GB/h rates are the run's monitor figures. They are not the cache size over the wall time (25.6 GB in about 9 min is about 171 GB/h; 17.55 GB in 8 min 14 s about 128 GB/h), and what the monitor counted is not recorded here; the old converter's 7.2 GB/h gives about 24 to 30 times either way ([converter](#quant-cache-converter-read-order-pr-1634-2026-12-04)).

**Decisions, Q6_K, the 10 chunks.** Chunks 0-5 `<wait>`, forced by the speech gate (first margins -2.45, -5.15, -4.55, -4.16, -3.10, +3.26 at chunk 5). Chunks 6-9 `<speak>` by `intent_greedy`: 'I can hear you', '.', ' It's red', '.' (margins +3.28, +5.17, +4.34, +5.37). The test asserts finite values only.

**Q6_K against Q4_K, same 10 chunks, same synthetic chat.** All 10 decisions equal. Committed text equal on chunks 0-7. Chunk 8: Q6_K ' It's red', Q4_K ' I see a red'. Chunk 9: Q6_K '.', Q4_K ' square.'. Largest first-margin difference 0.73 (chunk 8); every Q4_K margin is closer to zero than Q6_K's, with no sign flips. Q6_K is only the reference here: agreement says nothing about either against BF16 or upstream, and 10 chunks of one synthetic chat is a small sample. Speed: 22.56 tok/s (Q4_K) against 16.23 tok/s (Q6_K) in the summary lines, but the per-chunk times lie within about 3%, so the chunk-level run shows no clear speed difference. Q4_K needs less VRAM (48 layers on the 4090 against 45).

**Not verified:** the decisions against BF16 or upstream; Q8_0 and Q5_K on the real model; a real conversation (speech, video, a live user); the Intent with the Realization in one process; Vulkan.

## JOB Q: the int8 repack of the Realization DiT on the 4090 (2026-12-04)

`DuoRepack quantize` ([above](#int8-repack-of-the-realization-dit-b8-2026-12-04)) on released weights, then runs on the GPU box's RTX 4090 (Linux). Repacks: PR #1626, main `0c0e1bb21`. The CUDA runs' commits are not recorded beyond that PR. Run folders are random draws, so **the pictures are not quality evidence; this is not parity.**

**Result first: the int8 repack works end to end on CUDA and saves host RAM (3.3 to 3.7 GB of max RSS against 54 to 57 GB for the BF16 merge-at-load), but it fails the drift bound that was fixed before the run (Q6 below), so it is NOT accepted for the causal release. The bound was not moved.** The fc2 full-precision fallback (Q7), the 12-block run (Q8), an all-unrotated variant (Q9) and a no-quantization control (Q10) ran afterwards and are recorded after Q6 below: the 'block N at most twice block 0' criterion passed for Q7 at 6 blocks, failed for Q7 at 12 blocks, and **fails a BF16 run with TF32 turned off**, so it is not a valid acceptance test. The int8 repack stays an opt-in lower-memory mode and is not the default.

**Repacks (CPU only).**

| Release | Wall | Max RSS | Output | Notes |
|---|---|---|---|---|
| 1.2 causal | 375 s | 3.82 GB | 21,004,279,943 B (21.0 GB) | 200 block linears `int8_tensorwise`, ConvRot group 256, full precision none; `lora_sha256` equals the source merge's (`05332963…88a7`) |
| distilled | 374 s | 3.82 GB | 21,004,279,942 B | `lora_sha256` `27b0188a…5bd4` |

**Q1b, tiny CUDA test on the 4090 (`DuoInt8GpuTests`):** 2 passed. Against the BF16 weights, packed int8 6.100e-3 and int8 dequantized beforehand 5.611e-3; packed against dequantized 5.146e-3, so the int8 GEMM ran. Six-chunk CUDA rollout 5.9e-3 to 6.5e-3 per chunk, growth 1.06.

**Q4: released 1.2 causal, merge read through the repack, 2 steps per block, `MemoryMax 40G`.** The DiT streams (22.77 GB); the log read '200 int8 block linears, 0 widened to BF16 on the host for CUDA'.

| Size, frames | Wall | Step | GPU peak | Max RSS |
|---|---|---|---|---|
| 320x384, 17 | 2:37 cold, 1:28 warm | 7,172 ms cold, 6,594 ms warm | 15,485 / 16,614 MiB | 3.32 GB |
| 320x384, 34 (2 blocks) | 1:01 | 6.1-6.4 s, then 12.2-12.3 s for block 2's first pass | 16,605 MiB | 3.5 GB |
| 448x640, 17 | 0:40 | 6.1 s | 19,368 MiB | 3.39 GB |
| 448x640, 34 (2 blocks) | 1:03 | 6.2 s, 12.5-12.7 s, 6.4-6.5 s | 23,008-23,040 MiB (no OOM on the 24 GB card) | 3.68 GB |

BF16 merge-at-load on the same release, from JOB B1d (engine main `cd1651d31`, before #1620): 320x384 5,210 ms per step, 15,812 MiB, 54.43 GiB RSS; 448x640 5,507 ms, 20,510 MiB, 54.81 GiB. With #1620 (JOB B1e) the GPU peaks were 14,764 and 18,513 MiB. The reported summary: int8 steps about 15 to 35% slower, host RSS about 15 times lower, GPU peaks similar. The pairs above range from about 11% (448x640) to about 39% (Q5), so read the pairs, not the range.

**Q5: distilled, 4 steps, 320x384, 17 frames.** Int8 (warm): wall 1:08, steps 6.4, 6.2 and 6.3 s, GPU peak 16,614 MiB, max RSS 3.35 GB. BF16 merge-at-load (same box and session; commit not recorded): wall 5:15, 4.6 s per step, 13,794 MiB, 56.6 GB RSS. Frames, int8 against BF16: mean absolute difference 21.34 levels of 255, max 237; audio mean absolute difference 2.49e-4. **No bound was set for this pair.** The distilled sampler re-noises every step, which may amplify weight differences; this is a risk for the distilled int8 repack, not a finding.

**Q6: drift test, 1.2 causal, 6 blocks (102 frames), 2 steps, 320x384, same run folder.** Bound fixed before the run: block 0 mean absolute difference at most 8 levels, and block 5 at most twice block 0. **FAIL on the drift criterion.** Int8 against BF16 merge-at-load:

| Block | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Mean absolute difference (levels) | 2.938 | 4.688 | 5.651 | 6.138 | 6.479 | 6.897 |
| Max | 68 | 65 | 80 | 91 | 115 | 103 |

Block 0 passes (2.938 at most 8). Block 5 is 2.35 times block 0, above the 2 times limit (5.876). Audio mean absolute difference 2.143e-6, max 6.1e-5 over 272,000 samples. BF16 merge-at-load: wall 6:30, max RSS 57.4 GB, step 9.1-11.4 s on a block's first pass and 4.5-4.6 s on the second. Int8: wall 4:01, max RSS 3.55 GB, first pass 12.6-14.6 s, second 6.2-6.3 s, 4090 peak 16,681 MiB.

**Q7 to Q10 (2026-12-04, the GPU box (Linux): RTX 4090 and RTX 3060, i7-6900K, RAID0 of two spinning disks).** Same setting for all four: released 1.2 causal release, engine main `0c0e1bb21`, random run-folder inputs, 320x384, 2 steps, seed 1, 17 frames per block, frames compared in 0 to 255 levels (mean absolute difference over a block's frames, maximum in brackets) against the engine's BF16 merge-at-load output of the same inputs. The comparator is not upstream, and the pictures are not quality evidence. Whether Q7 onward used Q6's run folder is not recorded here.

| Block | Q6: all four linears ConvRot int8 (6 blocks) | Q7: fc2 unrotated per-row int8 (6 blocks) | Q8: the Q7 repack (12 blocks) | Q9: all four unrotated (6 blocks) | Q10 control: BF16, TF32 off, no quantization (12 blocks) | Q8 over Q10 |
|---|---|---|---|---|---|---|
| 0 | 2.938 | 3.223 (88) | 3.223 (88) | 3.365 (73) | 0.737 (30) | 4.37 |
| 1 | 4.688 | 4.419 (74) | 4.419 (not given) | 5.144 (65) | 1.744 (39) | 2.53 |
| 2 | 5.651 | 4.986 (74) | 4.986 (not given) | 5.175 (72) | 2.345 (48) | 2.13 |
| 3 | 6.138 | 5.702 (91) | 5.702 (not given) | 5.905 (69) | 2.473 (46) | 2.31 |
| 4 | 6.479 | 5.715 (83) | 5.715 (not given) | 7.308 (90) | 2.603 (59) | 2.20 |
| 5 | 6.897 | 6.224 (98) | 6.249 (104) | 8.177 (98) | 2.772 (69) | 2.25 |
| 6 | | | 6.437 (not given) | | 2.912 (73) | 2.21 |
| 7 | | | 6.760 (not given) | | 3.052 (72) | 2.21 |
| 8 | | | 7.025 (not given) | | 3.096 (80) | 2.27 |
| 9 | | | 7.181 (not given) | | 3.233 (76) | 2.22 |
| 10 | | | 7.711 (not given) | | 3.807 (139) | 2.03 |
| 11 | | | 8.458 (119) | | 3.906 (100) | 2.17 |
| Last block over block 0 | 2.35 (block 5) | 1.93 (block 5) | 2.62 (block 11) | block 5 is 8.177 against a gate of 5.95 | 5.30 (block 11) | |

The Q6 column repeats the table above for comparison. The last column divides the Q8 mean by the Q10 mean of the same block, as reported.

**Q7: fc2 stored unrotated, 6 blocks (102 frames).** fc2 is per-row int8 **without** ConvRot rotation, dequantized on the device and run through a dense GEMM, so its activations are not quantized. **This is not BF16**, whatever the CLI flag's name (`--full-precision`) suggests. The bound was fixed before any run: block 0 mean at most 8 and block 5 at most twice block 0 (6.45). **PASS**: block 0 3.223, block 5 6.224, ratio 1.93, a margin of 0.22 levels. Audio mean absolute difference 2.063e-6. Repack 20 GB, 0 linears widened on the host, 4 min 21 s wall, GPU peak 16,711 MiB. **Q7b**, the same run repeated: frames and audio byte-identical to Q7 (run-to-run spread 0 for these inputs). Q6 for comparison: block 0 2.938, block 5 6.897 (2.35 times), FAIL. The one change from Q6 to Q7 is that fc2 moves to unrotated storage.

**Q8: the Q7 repack at 12 blocks (204 frames).** The bound was fixed before the run (recorded 19:33:59 in `duo-quant/q8-bound.txt` on the box): block 11 at most twice block 0 (6.446). **FAIL**: block 11 is 8.458, a ratio of 2.62. Audio mean absolute difference 1.724e-6. Int8 5:52 wall against 8:09 for the BF16 merge-at-load, max RSS 3.8 GB against 56.6 GB, GPU peak 16,865 against 15,914 MiB. Blocks 0 to 4 equal Q7's to three decimals, but block 5 reads 6.249 (max 104) here against 6.224 (max 98) in Q7. **That difference is unexplained**: Q7b reproduced Q7 byte for byte, so it is not noise between identical runs; the run folder's identity across Q7 and Q8 is not recorded, the 12-block BF16 comparator is a separate run, and the cause was not investigated. Both values are kept as measured.

**Q9: all four linears unrotated per-row int8, weight-only on the device (activations untouched), 6 blocks.** The gate was fixed before the run: block 5 at most 5.95 to proceed to 204 frames. Block 5 is 8.177, **worse than Q6 and Q7**, so the gate was not met and the 204-frame run was not started. Mean of 11 timed steps, BF16 7,476 ms, Q6 int8 path 9,803, Q7 9,585, Q9 (dense after unpack) 9,928, so Q9 is about 1.3% slower than the Q6 path and 3.6% slower than Q7 (page-cache dependent, indicative; the conditions of these timed steps are not recorded, and they are not comparable with JOB B1d's 5,210 ms). No Q9 audio figure is recorded.

**Q8_0 investigation (CPU only, no PR; the commit and the exact H3 file are not recorded).** The question was whether a Q8_0 form of the DiT would beat ConvRot int8 by a margin worth building. Weight error alone, no activations, on the H3 image DiT block linears (trained weights with block shapes close to Duo's: **a proxy, not the Duo weights**), blocks 0, 16, 33 and 49, relative L2 per weight:

| Weight form | Relative L2 |
|---|---|
| ConvRot int8 (the repack's form) | 9.40e-3 to 1.24e-2 |
| Per-row int8, unrotated | 1.02e-2 to 2.68e-2 |
| Q8_0 | 5.35e-3 to 6.88e-3 |
| Q6_K | 2.22e-2 to 2.65e-2 |

Q8_0's error is 1.5 to 2.3 times below ConvRot int8's, under the 3 times gate fixed before the investigation, so nothing was built. Q6_K and Q5_K are worse than ConvRot int8 (Q5_K's figures are not recorded here). The engine has dequant kernels for Q8_0 and Q6_K and runs large-M GEMMs as dequant to F16 or BF16 plus cuBLAS (weight-only); `DuoAssets.ReadMerged` accepts only `int8_tensorwise`, so a Q8_0 DiT would also need a reader. Not measured: the product error with real activations, and any Duo weight.

**Q10 control: BF16 merge-at-load, 12 blocks, TF32 off, no quantization.** Run with `--set numerics.noTf32=true --set numerics.sdpaNoTf32=true` (the perf flags line read `Tf32Gemm=False Tf32Sdpa=False`) against the default BF16 output of the same inputs. Audio mean absolute difference 1.389e-6. All 204 frames and the audio differ from the default run. Block 11 over block 0 is 5.30.

**What these runs show.**

- The pre-set verdicts stand as measured and none was moved: Q6 FAIL (2.35 against 2), Q7 PASS at 6 blocks (1.93), Q8 FAIL at 12 blocks (2.62), Q9 gate not met.
- **The 'block N at most twice block 0' criterion is not a valid acceptance test.** Q10 changes no weight and quantizes nothing, and it fails the criterion by a wide margin (5.30 against 2). A criterion that a benign perturbation fails cannot tell quantizers apart, so neither the Q7 pass at 6 blocks nor the Q8 fail at 12 is evidence of acceptance or rejection. The ratio measures how a difference grows over blocks of this model on these inputs.
- **A post-hoc reading, not a test.** Per block, Q8 over Q10 is 2.0 to 2.5 for blocks 1 to 11 and 4.37 for block 0, with no upward trend: the int8 difference looks like a roughly constant multiple (about 2.2 times) of the TF32-off difference. It comes from one control, one seed and one input folder, and was read after the runs. A better criterion (int8-against-BF16 drift relative to a benign perturbation's drift, per block) has to be fixed before any new run; no such bound is set here, and this reading does not accept the repack.
- The differences are in levels of 255 on random inputs, so none of this says how the pictures look.

**Product status: unchanged.** The int8 repack is an opt-in lower-memory mode (3.5 GB of host RAM instead of 57 GB; steps 15 to 35 percent slower), **not the default**. The causal release's default stays the BF16 merged route (warm page cache) or merge-at-load. No quality claim: random inputs, no conditioned run, no upstream parity.

**Not verified:** any quality; parity with upstream (the comparator is the engine's own BF16 merge-at-load, so these figures say how far int8 moves from the BF16 run, not how far either is from upstream); a conditioned run; the distilled release with the Q7 repack (the 21.34-level pair in Q5 is the all-ConvRot repack); Q9 beyond 6 blocks; Q10 or any run on a second seed or input folder, and any repeat other than Q7b; a Q8_0 DiT (not built); the unexplained block 5 difference between Q7 and Q8; the 3060 and Vulkan for these runs.

## Conversations on released weights, GPU box (report of 2026-12-05)

The first conversations through the engine on the released weights, on the box that holds both cards. Nothing here is parity, nothing has an
upstream reference, and no picture or audio is quality evidence: the inputs are synthetic.

- **Box and inputs.** GPU box (Linux): RTX 4090 24 GB and RTX 3060 12 GB, 62 GiB host RAM, i7-6900K, the models on a RAID0 of two spinning disks
  (`md0`, about 290 MB/s). The test portrait is a 101x113 rainbow test pattern, not a face; the Intent chat is scripted; the causal release ran
  at 2 denoise steps (the release's own setting is 50; the distilled one's is 4). Engine `1f6324d23` / `47edc3dfc` unless stated: the box
  report does not say which run used which commit (`1f6324d23`, #1641, contains #1640; `47edc3dfc`, #1635, does not). Which causal release
  (1.0 or 1.2) J2, S1 and J3 loaded, the dates of the individual runs and the commit of S1b are not recorded; S1b needs #1645
  (`277b66a77`, 2026-12-05).
- **J2: a typed three-turn conversation (turns at 0 s, 9 s and 15 s), 320x384, history window 51, 30 chunks.** Intent at Q4_K split 40,24
  (4090 layers [0,40), 3060 [40,64)); Realization the BF16 merge-at-load release. Memory plan at open: the Realization needs 6.47 GB
  (history 4.21 GB) against 9.34 GB available; the Intent holds 14.89 GB on the 4090 and 9.93 GB on the 3060. Exit 0 after 1 h 51 min wall,
  510 frames (21.25 s of video). Real-time factor mean 304 and worst 345 (a factor of 1 is real time); about 215 s end to end per 0.708 s
  chunk (denoise 190 to 215 s, decode about 24 s, Intent 0.8 s). The assistant spoke at chunks 8 to 11; the second turn
  interrupted it at chunk 12; it spoke again at chunks 18 to 20 and was interrupted at 21; "Okay." and " Bye." came at chunks 25 and 26 (the
  turns are scripted, the replies are the model's). The video's frames show clean rainbow bands up to about 10 s, and hatching, colour smear and streaks by 20 s. **The cause is
  unknown:** the portrait is not a person, sampling was 2 steps, and whether the slow path changes pixels was not tested.
- **S1: a WAV turn and typed turns, recogniser `--speech-model whisper:base` (the CLI flag).** Whisper placed 0.31 GB on the 4090 and
  heard 10 words over 7 chunks ('Hello there. Please turn the lights on in the kitchen.'), recognition 184.6, 39.9, 174.6, 82.8, 72.3, 67.8
  and 61.9 ms. The run hit its 2 h 15 min budget after 17 chunks, at 416 to 473 s per chunk with a cold DiT.
- **S2: `qwen3-asr` as the recogniser, before #1645.** It placed 9.33 GB on the 4090 (the estimate was 6.8 GB), and the memory plan refused
  at open: 'The Duo Intent's forward does not fit CUDA ... 1.79 GB is available with the speech recogniser holding 9.33 GB'. Exit 1 after
  2 min 21 s. The refusal worked as designed; no conversation ran. #1645 cut the footprint to 5.62 GB (computed); the box report has no
  conversation with Qwen3-ASR since.
- **S1b: Qwen3-ASR towers in BF16 against F32 on the 4090, after #1645.** The report does not say how it was run; its three arms match the
  three settings of the test written for the box (`Cuda_Bf16Towers_KeepTheF32WordsWithinOneClass`: F32 towers, BF16 towers, a CPU aligner),
  so it is read here as that recogniser-level check and not as a conversation. The words
  and the word times are identical (largest difference 0 ms). Placements: F32 towers 6.868 GB, BF16 towers 5.618 GB (against the computed
  5.62), BF16 towers with the aligner on the CPU 4.085 GB. Run times, two figures per setting as the report gives them without saying what
  the pair is: F32 towers 1,966 and 205 ms, BF16 towers 301 and 132 ms, CPU aligner 3,262 and 3,011 ms. Which clip it ran on is not
  restated. This closes the 'BF16 towers on CUDA with the released weights' and 'footprint measured on a device' items under the recogniser
  fit above; it has no upstream reference.
- **Q6_K, split 45,19: refused.** The 4090 holds 19.75 GB of Intent, the Realization needs 6.47 GB and 3.69 GB is available. Exit 1 after
  130 s, with the Intent open at 115.3 s: the plan refused before the prefix forward, as #1640 does.
- **J3: 448x640 refused at open; 320x384 stopped at its time budget.** At 448x640 the Realization needs 11.99 GB (history 9.26 GB) and 10.46 GB is
  available: exit 1 after 116 s. At 320x384, with a WAV turn and typed turns heard by Whisper, the run hit its 9,900 s budget at 20 of 30
  chunks: denoise 428 to 537 s per chunk, decode 18 to 74 s, and `md0` read 2,420,080 MiB over the run, which the report calls disk-bound.
- **J6: the causal INT8 release (the Q7 repack, fc2 unrotated; [JOB Q](#job-q-the-int8-repack-of-the-realization-dit-on-the-4090-2026-12-04)), 12
  chunks.** Whisper heard 10 words over 7 chunks. Denoise 238.2 to 238.9 s per chunk, decode mean 21.2 s, end to end mean 260.6 s,
  real-time factor mean 368; `md0` read 695,377 MiB, about 61 GB per chunk, which the report reads as three passes over the 20 GB DiT; the
  process's mapped file pages (`RssFile`) averaged 19.8 GiB, the mapped Intent cache. Exit 0 after 3,264 s. The report reuses the label J6:
  this run is not JOB J6 of [JOB B1e](#job-b1e-the-decode-fit-fix-at-five-sizes-2026-12-04), which did not run, and it shows nothing about two
  blocks at 640x832.
- **L1: the live route dry run (`GET /v1/native/duo/ws`; distilled INT8, 4 steps, a cap of 3 chunks).** The report gives 4 chunks delivered and
  10 s of audio; exit 0 after 32 min 29 s; the server's maximum RSS 37.6 GB; Intent open 18.7 s; the plan line 'denoise peak 6.47 GB, decode
  peak 15.03 GB'. The recogniser heard 10 words over 6 chunks (its model is not restated). Denoise mean 385.2 s, decode mean 15.0 s, Intent
  769 ms, recognition 99 ms. The first chunk arrived 391.7 s after the microphone started; the inter-arrival mean was 406 s against 708 ms of
  real time; cadence 0.002 chunks/s against the 1.412 needed; real-time factor 566.4; 4 late chunks, 4 rebases, 0 A/V clock problems; the
  real-time flag false, as the route reports it.
- **Page-cache diagnosis, taken during J6.** The cgroup cap was not the
  limiter: `memory.max` 56 GiB, `memory.high` max, no pressure, no direct reclaim (`pgsteal_kswapd` 118 million, `pgsteal_direct` 0). The
  host was full instead: `MemFree` 0.4 GiB, `Cached` 40.8 GB, the user slice 63.7 of 65.7 GB. Only 8.0 to 8.3 GiB (40 to 42 percent) of the
  20.0 GiB int8 DiT stayed resident, the shards cycling (the most recently read at 100 percent, the earlier ones at 2 to 4 percent), and
  `md0` read at 220 to 270 MB/s, equal to the refaults of 56,000 to 66,000 pages/s: global reclaim, with every page read from disk refaulted. The Intent's GGUF cache (16.7 GB) stayed 100 percent resident and mapped although its weights are on the cards. This is the
  diagnosis of J6 only: J3 and S1 are slow in the same way (a cold DiT, disk reads) but were not diagnosed like this. It does not close
  JOB B1c's open question (40G against 54G from the same cold state): J6 ran under 56 GiB.
- **The fix under test is now on main (merged 2026-12-07); measured at window 34 only (G1w34).** PR #1647 (the box's runs used its draft head `a9138b786`), gives the Intent cache's host file pages back after the
  upload (switch `vram.dropResidentFilePages`). The box's OFF arm ran on that head with more free host memory (`MemFree` 32.1 then
  16.6 GB): denoise 243.4, 240.9, 334.7 and 118.1 s (the DiT 100 percent resident by chunk 3), decode 0.02, 44.0, 57.6 and 283.5 s, exit 0
  after 32:57. That arm is confounded by the free memory, and the ON arms are pending (the SwarmUI instance holds the 3060). No effect of
  the fix is shown.
- **Symbolic-link tests on the box (main `e7b273b14`, #1646).** With a real symbolic link: Core 7 of 7, ModelAssets 2 of 2, LLM 1 of 1,
  Engine 1 of 1 pass (the report gives project counts and not test names).
- **Plain conclusions.**
  - The pipeline works end to end on the released weights: recognition, the Intent's decision, the Realization, the decode, and the audio
    and video output, with interruption.
  - The conversation is disk-bound: the DiT streams against a full host, and reads from disk set the time per chunk.
  - Live real time is not achieved on this hardware: the lowest mean real-time factor measured is 304 (J2; a factor of 1 is real time) and the live dry run's is 566.4.
- **Not verified.**
  - Output quality: the pictures degrade over J2's 21 s and the cause is unknown; no real face, no 50-step run, no upstream comparison.
  - A conversation with Qwen3-ASR (after #1645), and any conversation with the recogniser placed off the engine's device.
  - Whether the fix in PR #1647 (merged 2026-12-07) helps: measured at window 34 only (G1, 11:36 on against 18:42 off; [close-out runs](#gpu-box-close-out-runs-2026-12-09)); the diagnosis rests on J6 under a 56 GiB cap.
  - Which causal release J2, S1 and J3 loaded, and which commit each run used.
  - A box with a solid-state disk or enough host memory to hold the DiT; Vulkan.

## Quant cache converter read order (PR #1634, 2026-12-04)

The Q6_K conversion of the released Intent on the GPU box first ran at 7.2 GB/h with the old converter (2.36 GB of the cache in 20 minutes; test host at 10% of one core; `md0` reads mean 4.8 MB/s, while raw sequential `dd` on the same RAID0 gave 288 MB/s and two parallel streams 129 and 133 MB/s). The code reading names two causes: `ShardSetOptions.AdviseRandom` (default on) advises every mapped shard `MADV_RANDOM`, which turns off readahead, and the conversion ran in name order with 4 parallel conversions. PR #1634 reads each tensor sequentially through owned 16 MiB reads in file order. Cold sequential read of intent shard 2 (4,875,990,528 B): 16.74 s, 291 MB/s (page-cache residency 0 before, 4,650 of 4,650 MiB after). The new converter's conversions are in JOB I1 (reported 220 and 162 GB/h). The repack tool, which reads differently (sequentially), read its source at 256 to 276 MB/s in JOB Q. The mechanism and the fix are in [troubleshooting](../Checklists/TROUBLESHOOTING.md#llm--gguf-loading-gotchas) (the bullet "A load-time quant cache that converts from spinning disks at a few MB/s").

**Not isolated:** the share of each cause (the two were fixed together). The audit of the `AdviseRandom` default across the other loaders, including MiniMax-M3 and LongCat INT8, is PR #1637's; the advice itself was isolated once for the LongCat INT8 widening on this box ([troubleshooting](../Checklists/TROUBLESHOOTING.md#llm--gguf-loading-gotchas), the bullet "CPU code that walks a whole mapped safetensors tensor").

## GPU box close-out runs, 2026-12-09

Runs of 2026-12-09 on the GPU box and on the Windows PC, recorded from the box's `box-results/duo-closeout/` files (branch `box/duo-closeout-results`: `G0/SUMMARY.md`, `G2/SUMMARY.md`, `G2/g2-steps.txt`, the block 2 to 3 log excerpt) and from the PC's own logs, plus G3, G3b, G2r, G1, G1 at window 34 and G4 from the box branch (`SUMMARY.md` files, `chunks.tsv`, logs and sampler files; latest box commit `0df639d52`). Where a figure below comes from the coordinator's report and not from a file on that branch, it says so. No run here is parity, and no picture or audio here is quality evidence.

- **G0 (no GPU), engine `adfb3a57d`.** Release builds of the CLI, the API and `DuoLiveClient` exited 0; the pin contains #1666. A generated 768x1024 face portrait (a stand-in of no real person) was checked, the inputs were present, and five option cases exited 1 with the ffmpeg refusal message. `vram.dropResidentFilePages` was at its default. Not settled: `fincore` is absent on the box, J6's literal command line was not found, and items 9 to 11, 13 to 15 and 17 to 19 of the G0 list were not checked. No frame or video was produced.
- **G2: the distilled release, 4 steps, 20 blocks.**
  - **Setup.** Engine `adfb3a57d` (#1666), RTX 4090 alone, `duo-v1-distill` on the BF16 merge-at-load route (317 LoRA modules merged into 213 weights; AdaLN tables read 5 times), 320x384, history window 51 frames, `MemoryMax` 54G. The reference is the generated face portrait above, fitted from 768x1024 to 320x384 (120 rows, 2,932 ms). The Intent rows and the noise are random draws (`Random(1234)`, `Random(5678)`); there is no real Intent, no speech and no interruption. Log: "20 blocks, 4 steps each, 2158 history rows".
  - **Result.** Exit 0; 340 frames; `video.mp4` 14.17 s; `audio.wav` written. Wall 24:15.56. GPU peak 18,935 MiB. Host RSS 57,332,232 kB (about 54.7 GiB) at the 54G cap, with no out-of-memory kill.
  - **Memory plan lines.** History 6.19 GB, denoise peak 8.41 GB, decode peak 17.01 GB with the decoder weights placed (9.69 GB) or 7.45 GB uploading them per operation; the DiT is 42.04 GB with its reserve and streams.
  - **Per-step times.** 79 of the 80 logged steps are in `g2-steps.txt` (one line is missing from the buffered output). 61 ordinary steps average 4.77 s. 18 steps, at log steps 9, 13, 17 and every fourth step to 77, take 44.7 to 45.7 s each, 815 s together, about 13.6 of the 24.3 minutes. Log step 5, the first step of block 2, takes 9.2 s.
  - **Frames** (side by side with J2's frames at chunks 2, 7, 12, 14, 17 and 19). Chunks 2, 7, 12, 17 and 19 are clean in G2: sharp face, no hatching, no colour smear (J2 is hatched and rainbow-coloured at chunks 12 and 19). At chunk 14 the face is clean except the eye on the viewer's right, which is cloudy on zoom; it is localised, not hatching or smear, and is recorded as a defect. Six chunks of 20 were looked at, by eye.
  - **Audio.** Near-silent (mean -69.8 dB, max -43.5 dB by `volumedetect`). The Intent rows are random, so there is no speech to follow; the audio says nothing.
  - **What G2 alone does not show.** G2 differs from the earlier broken clip J2 in four ways at once: the history eviction fix (#1666), 4 steps instead of 2, a face instead of a test pattern, and random instead of real Intent rows (J2 also ran the causal release, G2 the distilled one). The controls below (G3, G3b) were run to separate them. G2 is not a quality result: random inputs, one portrait, six chunks looked at, no upstream comparison.
- **G3: the 1.2 causal release at 2 steps (J2's release and step count).** Engine `e05092b3b` (contains #1666 and #1667), RTX 4090 alone, the generated face portrait, random Intent rows, 20 blocks, 320x384, window 51, no interruption. Exit 0, 340 frames, wall 21:17. Frames of chunks 2, 7, 12, 14, 17 and 19 were viewed side by side with G2's: chunks 2 and 7 are clean; from chunk 12 the face and hair are smeared, severely at chunks 14 and 17 (chunk 19 also smeared). G2 was clean at the same chunks. Source: the box's commit `fc7136f8e` message and its side-by-side images (no `SUMMARY.md` was committed for G3, so GPU peak and host RSS are not recorded here; the sampler file `g3-samples.csv` was not analysed).
- **G3b: G2's distilled 4-step run on the engine before the eviction fix.** Engine `e5be475` (before #1666), otherwise G2's exact distilled 4-step run (RTX 4090 alone, same portrait and random rows). Exit 0, 340 frames, wall 24:27. Chunks 2, 7, 12, 14, 17 and 19 are clean. Source: box commit `966831d0c`, its message and images.
- **What G2, G3 and G3b together show, and do not.**
  - With a face portrait and random Intent rows, the distilled release at its own 4 steps is clean at the viewed chunks (to chunk 19, about 14 s) both before (G3b) and after (G2) the eviction-order fix.
  - The 1.2 causal release at 2 steps degrades from about chunk 12 on the fixed engine (G3).
  - So, in these runs, running the 50-step causal release at 2 steps is the shown cause of that degradation: the other three differences from J2 (face, random rows, fixed engine) are all present in G3, which still degrades. The eviction-order fix, correct against upstream at tiny config, shows no visible picture change at these settings.
  - Caveat from the box's own summaries: G3 and G2 differ in release, step count and run folder at once (G3 used `run-g3c`, G2 `run-g2`; they share the body and video rows of chunk 19), and G3b differs from G3 in release, step count and build, so the frames cannot split the step count from the release. "Running the causal release at 2 steps" is the unit that degrades; which of the two matters is not separated. The box's G3b summary notes the chunk 14 eye defect of G2 is not visible in G3b at mosaic scale (not zoomed). The slow block-start steps are present in G3 and G3b as well (about 45 s, 18 of them), so they are not from the eviction fix.
  - Not shown: the causal release at its own 50 steps; real Intent rows; a frame-by-frame comparison of G2 against G3b (only the six chunks above were viewed, and the tile-seam check was not run); whether J2's pictures themselves came from the same cause (J2 used a test pattern and real Intent rows).
- **Usage note.** Step counts below a release's own setting (the causal releases' 50, the distilled one's 4) are for timing and memory tests only: their pictures degrade and are not evidence of the model's quality. Do not publish or judge output from a 2-step causal run.
  - **Timing diagnosis (a reading of the log, not a separate measurement).** The CLI prints the time since the previous step. The 44.7 to 45.7 s "first step" of each block from block 3 on (block 2's first step is 9.2 s) is that step's own 4.6 s plus the previous block's decode and commit. The log shows the video decoder's 9.69 GB placed in 33,826 ms after block 2 and in 33,475 ms after block 3, once per decoding call, re-read from disk because the host is full; the audio decoder's placement is 38 ms. The remaining time is the commit, which the log does not time separately, so the split between the two is an estimate. This predates #1666: JOB B1d and B1e recorded the same 30 to 34 s per placement. Keeping the codecs resident across the denoise is still open (see [Open](#open)).
- **Local Windows run (RTX 3060 12 GB), merged-on-disk route.**
  - **Setup.** Engine `adfb3a57d`. `DuoRepack merge --drop-adaln` of the distilled LoRA into the backbone (1,059.4 s; the log's end line has no exit code) and `DuoRepack tables` (244.1 s, exit 0, peak working set 24.35 GiB, minimum available memory 488 MB), written to the spinning disks. Then `hartsy video -m duo-v1-distill` with `--duo-run-folder`, CUDA, 2 blocks (34 frames), 4 steps, 320x384, `--duo-window-frames 51`, seed 1, the generated face portrait. The prep and run logs are kept under `.claude/run-outputs/duo-closeout/` and are not committed.
  - **Result.** Exit 0; wall 3,599.5 s; 34 frames and 1.4 s of audio. The DiT (42.04 GB with its reserve, streaming) is re-read from disk on every step: seven logged steps take 303.3 to 312.1 s, about 306 s each, and the first step of block 2 takes 632.9 s (log step 5). The video decoder ran with its weights uploaded per operation (memory plan at 320x384: history 4.30 GB, denoise peak 6.45 GB, decode peak 5.56 GB uploading). Whole-card VRAM peak 9,469 MiB in 10 s samples, of which about 2.4 GB belongs to other processes (2,374 to 2,510 MiB before and at launch); peak host private memory 8.80 GiB, minimum available memory 16,840 MB.
  - **Frames.** Frames 1, 17 and 34 were looked at; frame 34 is a clean face with no hatching or colour smear. Two blocks, random Intent rows and no comparison: this shows the route runs on a 12 GB card, not that the picture is right.
  - **Projection, not run.** At about 306 s per step, 20 blocks of 4 steps are 80 steps, about 6.8 hours of denoise and about 9 hours with the per-block decodes. That figure is arithmetic from the 2-block run; a 20-block run on the PC was not made.
- **G2r: G2's command with the video decoder kept resident (PR #1672).** Main `29eed06c7`, RTX 4090 alone, `duo-v1-distill` BF16 merge-at-load, 4 steps, 20 blocks, 320x384, window 51, the generated face portrait and G2's random rows, 54G cap, 2026-12-09. Exit 0, 340 frames, wall 13:46.84 against G2's 24:15.56 (about 43 percent less). Max RSS 56,639,456 kB (about 54 GiB, at the cap); GPU peak 18,937 MiB (2 s `nvidia-smi` samples). One decoder placement (34,053 ms, the first decode) and 19 decodes with the weights kept resident. The new `Block n` lines read 18.8 to 19.1 s of denoise and 4.7 to 4.8 s of commit for the three blocks the box summary quotes (0, 2 and 18) of 20. The older `denoise [k/80]` lines of the same run still show one slow step (`[9/80]`, 45.4 s) that disagrees with the block 2 line (19.1 s); the box could not say which is right, so per-block timing here uses the `Block` lines. Frames against G2: all 340 differ at the byte level, including frame 1, and the average PSNR at chunks 2, 7, 12, 14, 17 and 19 is 74.6, 71.1, 71.9, 74.2, 71.3 and 72.9 dB (71 to 75 dB: near-identical pictures, no visible change). Not settled: whether the byte differences come from #1667 or from the decoder path, and where they are (the tile-seam check was not run). This confirms the computed fit at 320x384, window 51 ([conditions](#engine-recipe)).
- **G1 at window 51 (conversation, both arms): out of GPU memory.** Main `29eed06c7`, RTX 4090 + RTX 3060, int8 causal Realization at 320x384, 2 steps, window 51, Intent Q4_K split 40,24, `whisper:base`, at most 6 chunks, 2026-12-09. The OFF arm (`vram.dropResidentFilePages=false`) exited 1 after 8:30.48 with `OutOfVramException` (the driver refused 500 MB with 508 MB of 24,082 MB free) in the Intent's forward during chunk 3, after three chunks (denoise 19.4, 17.9 and 191.8 s); the ON arm also ran out of memory (the box summary of that arm is not on the branch; the window-34 summary states that both window-51 arms did). Neither arm is a page-cache measurement. The cause and the fix are PR #1686, described in [the conversation memory plan](#conversation-service-b7-built-2026-12-04-cpu-tiny-models-only).
- **G1 at window 34: the page-cache switch (PR #1647's effect).** Main `29eed06c7`, same settings at `--window-frames 34`, RTX 4090 + RTX 3060, 6 chunks, 2026-12-09. Both exit 0: switch on (the default) 11:36 wall, switch off (`vram.dropResidentFilePages=false`) 18:42. The ON run advised away 10,462.5 and 7,758.8 MiB of host file pages after the Intent's two stages loaded. Per-chunk wall, ON against OFF: 21.4, 63.1, 44.1, 43.6, 43.7 and 43.8 s against 70.7, 85.5, 145.5, 145.8, 136.5 and 149.7 s. 4090 peak 22,268 MiB (22.27 GB) of 24,564 MiB, 3060 peak 9,964 MiB (ON run, 1 s samples). One run per arm, run in this order (OFF first), at one configuration; the OFF run has no log timestamps. This is the measurement of #1647's effect at window 34, int8 causal, Q4_K split 40,24; the first run of the pair does not isolate order effects.
- **A BF16 merge-at-load conversation was killed by the host.** G4's first attempt (window 34, distilled BF16 merge-at-load, `qwen3-asr`, 58G cgroup) was killed by the cgroup's OOM killer at 04:12:38, about 5 minutes in, during the Intent load, and left no chunk output. Host memory: a conversation needs the merged-on-disk or the int8 route. It was not retried.
- **G4 demo conversation (build `29eed06c7`, 2026-12-09).** Distilled release on the merged-on-disk BF16 route, 4 steps, window 34, 320x384, Intent Q4_K split 40,24, `whisper:base`, a generated face portrait (no real person), a WAV turn plus typed turns, 20 chunks, RTX 4090 + RTX 3060. Exit 0 in 1:33:39 with 340 frames and audio, host RSS 32.8 GB, peaks 22.37 GB on the 4090 and 9.96 GB on the 3060 (wall, RSS and peaks as reported by the coordinator; the files on the box branch hold the per-chunk table and logs, not a summary of these). The recogniser heard "Hello there. Please turn the lights on in the kitchen." (10 words over 7 chunks). Per chunk (`chunks.tsv`, 20 chunks): mean wall 266.8 s per 0.708 s chunk (mean real-time factor 376.7), denoise 56.3 to 319.9 s (mean 212.6 s), decode 19 ms to 86.1 s (mean 53.3 s). **This is not real time**: a factor of 1 is real time. The host page cache held 41 to 43 GB with the DiT 0 percent resident at every boundary, so each chunk re-read the merged DiT from disk (md0 reads of 12 to 69 GiB between chunk boundaries). The clip `G4demo/video.mp4` is on the box branch; this document makes no statement about its picture quality, which the user judges.
- **Conversation refusals on main `296a53e42` (PR #1686), 2026-12-09 (figures as reported by the coordinator; the refusal logs are not on the box branch).** The window-51 conversation, which ran out of memory in G1, is now refused at the first Intent forward, not at open, with the logged figures: history 6.10 GB, residual about 3.00 GB, forward about 1.60 GB, 10.63 GB available. A conversation with `qwen3-asr` on the 4090 (Intent split 36,28, recogniser 4.09 GB) is refused with 7.99 GB available. So Qwen3-ASR beside the Intent and the Realization does not fit this 24 GB + 12 GB layout; it has run only as a recogniser-level test (JOB A1), not in a conversation.
- **PR #1647 is measured at window 34.** The page-cache fix (merged 2026-12-07, `54bac8232`) shows 11:36 against 18:42 in G1 at window 34 (above). It was not tested at window 51, where both arms ran out of memory, nor on the 20-chunk G4 route (the merged-on-disk DiT is read through the page cache, which stayed full of it).

## Licence

All four upstream repos ship the MiniMax H3 Community License (`license_name: minimax-h3-community-license`, `LICENSE` 17,604 B, `NOTICE` 121 B). Binding points from the research pass, §II to §V and Exhibit A:

- Rights only outside the EU, UK, Republic of Korea and the United States, for use and for distribution (§II, §V.4, Exhibit A.1). Separate licences for those territories: `https://platform.minimax.io/h3-license`.
- Redistribution only to third parties inside the territory, with the licence and `NOTICE` text beside each file, a prominent notice on modified files, and no added terms. A repack or merge of Duo is a modified Model Derivative (§I.11).
- Recipients bound to the §V restrictions, including no use of the Works or their Outputs to improve another AI model (§V.3).
- Above USD 20M yearly revenue, written authorisation; a commercial product displays "MiniMax H3" on its UI (§IV). Public machine-generated content is disclosed as such (Exhibit A.12).

**Hosting terms: not recorded.** The owner holds a separate MiniMax licence that allows hosting a repack; its terms have not been given, so the defaults above stand and nothing is uploaded. Record the licence's territory, redistribution, notice and recipient terms here before any upload, and name the repo and files for each upload.

## Open

- **Live video decoder differs from upstream's demo.** Upstream's live server (`serving/intent_codec_worker.py` @068e357) decodes video with `StreamingVideoCodec(decode_backend="solarx")`. That is a causal decoder that keeps a KV cache across groups, runs its decoder and post_quant_conv in bf16 (`first_refresh` and brightness compensation on) and publishes each group of five latents as soon as it arrives.
  - The engine implements the offline `native` decoder instead, one block late (`DuoVideoStreamDecoder`, compared with upstream's native backend in the parity row, L3b).
  - SolarX is not ported. Upstream itself calls it "an approximate causal decode, not pixel-identical" to the native one.
  - Consequence for the live route: one block (0.708 s) more video latency than upstream's demo. Any picture difference between the two decoders is untested.
- **BF16 audio-VAE files would decode wrongly.** `MiniMaxH3AudioVaeDecoder.Remap` borrows the conv biases into the BigVGAN generator without a cast to F32: `decoder.conv_pre.bias`, `decoder.ups.{0..6}.0.bias` and `decoder.resblocks.{0..20}.convs1.{0..2}.bias` / `convs2.{0..2}.bias` (134 tensors). The weights, `dec_in_proj` and the SnakeBeta alpha and beta are cast. The released Duo audio VAE is F32 throughout (1,087 tensors, header read 2026-12-08), so nothing shipped is affected. A follow-up should cast in `Borrow`.
- The qkv order of the Comfy-Org H3 builds the engine runs (the `minimax-h3` catalog entry) is inferred from those runs working, not read from a file.
- A real-weight LoRA merge against upstream's merged tensors (plan level L2) needs the 2.78 GB LoRA and backbone shards; not run.
- Host memory: the AdaLN tables and the merged-on-disk route are built (2026-12-04) and checked on the tiny CPU model. On released weights both routes ran for the 1.0 causal release (JOB B1, 2026-12-04: about 54 GiB of host RSS against 2.93 GiB, merged output byte-identical to the load-time merge's, denoise 4.6 s against 11 to 27 s per call); for the distilled and 1.2 releases both routes ran as well (rerun above and JOB B1b below it). The merged route's denoise time depends on whether the 38 GB of merged shards are resident in the host page cache (JOB B1c, 2026-12-04: warm 11 to 15 s per step, cold about 140 s, about 42 GB re-read per step at about 290 MB/s; the host cache holds one release's weights at a time). Not isolated: whether the 40 GiB cap itself contributes. 9C, cold under 40G, re-read every step with the cgroup at 21.9 GiB, and the warm 54G run cannot separate cap from cache; a clean test needs the same cold state under 40G and 54G, not run.
- Merge-at-load at larger sizes: after PR #1620 (JOB B1e, 2026-12-04), 640x832, 640x1024 and 640x1280 complete in one block on the 4090. Still open: two blocks at those sizes. Keeping the video decoder resident when it fits is done ([conditions](#engine-recipe)); the box has yet to confirm the computed fit at 320x384, window 51, and to measure the page-cache cost of placements on the int8 and merged-on-disk routes.
- Auto-promotion during a run: weights a run did not preload are freed after it (`471f605f5`); since the 640x832 fix a Duo run turns auto-promotion off for its own flow, so `vram.noAutopromote=true` is no longer needed (read from the code, not yet run on released weights).
- The distilled and 1.2 releases ran on released weights from random inputs on 2026-12-04 (rerun above). Neither has an upstream comparison, a conditioned run or a quality check.
- The int8 repack ([above](#int8-repack-of-the-realization-dit-b8-2026-12-04)) ran on the Duo weights on the 4090 ([JOB Q](#job-q-the-int8-repack-of-the-realization-dit-on-the-4090-2026-12-04)): it works end to end and holds host RSS near 3.5 GB, but fails the pre-set drift bound over 6 blocks (block 5 at 2.35 times block 0, limit 2) and is not accepted for the causal release by that bound. Q7 to Q10 (same section) then ran: fc2 unrotated passed it at 6 blocks and failed it at 12, and a BF16 run with TF32 off, with no quantization, fails it too (block 11 at 5.30 times block 0), so the criterion is not a valid acceptance test. The repack stays an opt-in lower-memory mode, not the default. Open: a new acceptance criterion, fixed before any run (for example int8-against-BF16 drift relative to a benign perturbation's drift, per block); the distilled pair's 21.34-level mean difference (no bound set); and any upstream comparison.
- The Intent ran on released weights at Q6_K and Q4_K on the 4090 + 3060 ([JOB I1](#job-i1-the-intent-on-released-weights-2026-12-04)) and Qwen3-ASR with the forced aligner ran on one clip ([JOB A1](#job-a1-qwen3-asr-and-the-forced-aligner-on-the-released-weights-2026-12-04)); neither has an upstream or BF16 comparison, and no released-weight conversation (Intent, recogniser and Realization together) has run.
- Released-weight conversations (Intent, recogniser and Realization together) have run on the 4090 + 3060 with synthetic inputs ([run section](#conversations-on-released-weights-gpu-box-report-of-2026-12-05)): they work end to end, take from about 215 s to over 500 s per 0.708 s chunk, and are disk-bound on that box. Open: picture quality (J2's frames degrade by 20 s, cause unknown), a Qwen3-ASR conversation after #1645, the page-cache switch beyond window 34 (PR #1647), real time on any hardware, and any upstream or BF16 comparison.
- Close-out runs of 2026-12-09 ([section](#gpu-box-close-out-runs-2026-12-09)) are the final state of this series.
  - **Covered:** tiny-config rollout parity (L1b) and codec decode parity (L3b) against upstream; the released-weight distilled run at 4 steps and 20 blocks on the 4090 (24:16, 13:47 with the decoder resident) and a 12 GB RTX 3060 run from spinning disks; the causal release at 2 steps degrades and the distilled one at 4 steps does not (release and step count not separated); the page-cache switch at window 34; a 20-chunk conversation with a face portrait on a 24 GB + 12 GB pair (G4, 1:33:39, not real time, mean 266.8 s per chunk); conversations that cannot fit are refused with figures.
  - **Not done:**
    - real time on any hardware;
    - released-weight parity against upstream (only the two tiny-geometry comparisons exist);
    - int8 as the default (it stays an opt-in lower-memory mode, not accepted by the drift bound);
    - the SolarX live decoder;
    - a Qwen3-ASR conversation on this hardware (it does not fit beside the Intent and Realization; recogniser-level test only);
    - Vulkan, SwarmUI and hosting;
    - the causal release at its own 50 steps and real Intent rows;
    - a frame-by-frame G2 against G3b comparison and the tile-seam check;
    - the page-cache switch at window 51 or on a longer conversation.
