# Multi-GPU operation

Choose placement by purpose and measure on the actual topology. Engine PlacementConfig is the contract; CLI and extension settings translate into it. [Open work](Checklists/ROADMAP.md) tracks hardware/family gaps.

| Purpose | Library settings | CLI |
|---|---|---|
| Fit LM layers across cards | ShardDevices, optional ShardRatios | --device "cuda:0+cuda:1" (text), --lm-shard-gpu |
| Fit diffusion blocks | ShardDevices + EnableDitSharding | --dit-shard-gpu |
| Place text encoder or VAE | TextEncoderDevice / VaeDevice | --te-gpu / --vae-gpu |
| Run CFG branches concurrently | CfgParallelDevice | --cfg-parallel-gpu |
| Split attention context | ContextParallelDevices (primary first) | --cp-gpu |
| Serve independent requests | One InferenceEngine per ordinal | Separate processes or library routing |
| Audio on one card, LLM on another, one engine | Engine on the audio card; TextRequest.Device on every LLM request | --device (text) |

DiT sharding, CFG parallelism and context parallelism are mutually exclusive. Explicit settings take priority over ParallelPlanner suggestions (--parallel auto); inspect the logged decision. Confirm ordinal-to-physical-GPU mapping; CUDA_DEVICE_ORDER=PCI_BUS_ID makes it explicit.

For image and video, `--parallel auto` keeps the engine's primary CUDA card first. For example, `--devices cuda:1,cuda:0` starts on GPU 1. Use `--gpu 0` to start on GPU 0 while keeping both cards eligible.

## Memory planning in the CLI and API

The JSON forecast reports `deviceCapacityBytes` when the engine knows the primary GPU's budget. Zero means the budget is exhausted. A null value means the forecast has no separate primary budget. A mesh forecast without a manual limit or reserve uses the recorded whole-card comparison. For a split, check each stage separately. The older `capacityBytes` can include pooled memory or a configured ceiling even when a free reading is unavailable.

See the [engine support matrix](../tools/MemoryCampaign/AUTO_PLACEMENT.md) and [per-model evidence](../tools/MemoryCampaign/COVERAGE.csv).

Start with `hartsy memory status` (alias `memory devices`) to see host readings and CUDA ordinals. Use `--json` for bytes. CUDA enumeration can differ from the order shown in nvidia-smi. The inventory omits Vulkan adapters. Missing host readings are null.

For a Maxwell directory on CPU, the forecast checks the RAM and commit needed to project one output row. A shortfall can rule out a request. The decoder checks cache growth and residual workspace before each forward and checks the output projection again for the actual batch. The full peak remains unknown. The CPU route reads layers from the checkpoint on each forward and can be slow. It requires storage access. Hard RAM limits and multi-device execution are unavailable on this path.

For Ming-Image, use the same component paths in the forecast and the image request. For example, run `hartsy memory plan --modality image -m ming-image --model-path <dit> --text-encoder <ling> --vae <vae> --width 1280 --height 720 --json`. For the native memory endpoint, use `components.ling` and optionally `components.vae`. The VAE path identifies the pipeline for cache reuse. The forecast covers private Ling copies on the host. It excludes VAE and denoising work. An insufficient budget fails before conversion. Enough room for this minimum still leaves the full peak unknown. Forced GPU residency is unavailable because the backend can defer individual uploads.

For FastFrames-S training checkpoints, run `memory plan --modality video -m fastframes-s --model-path <file.pt> --width 832 --height 480 --frames 5 --json`. The `host.estimate.video` section reports the normalized clip, CPU frame cache and output buffers. A GPU can decide to keep the cache on the device or offload it after placing the generator. An unspecified host cache size means this decision is pending. The estimate is a lower bound, so a sufficient budget still returns `Unknown`. The engine rechecks RAM and commit for cached clips too.

For FastFrames-L on CPU, use `memory plan --modality video -m fastframes-l --model-path dit.safetensors --backend cpu --width 832 --height 480 --frames 5 --json`. Keep the refiner and decoder beside the generator. The estimate separates the generator mapping from the F32 copies of F16 and BF16 weights. It includes the frame cache and known companion costs. A GPU run of this safetensors model uses a different loader budget.

Use `memory plan --verbose` to see the CUDA primaries checked by text Auto, including warm choices and a CPU fallback if evaluated. In JSON these appear under `placement.autoCandidates`. Look at each candidate's `deviceBudgets` and `stages` for the memory checks and layer ranges. The candidate also reports host and commit readings when available, the effective context and whether it was assumed. Unsupported required prefetch returns `Unknown` with the rejection reason when a plan was evaluated. The search can stop at a resident fit. The final plan uses fresh readings under the slot lock. Loaded model statistics expose the original probes as `auto_candidates` and the retry reason as `upload_retry_reason` if a recoverable upload failed before generation.

Omit the controls to let the engine choose. A list of two GPUs permits selection from that pair. With GGUF text on CUDA, you can require GPU residency or expert offload and still let the engine choose one of several allowed CUDA devices. Leave the primary unspecified and keep fallback enabled. The execution mode stays fixed, including when multi-GPU execution is off. Pinning a device, configuring shards or choosing a split disables this search. To require a layer split on a supported text model, add `--split-mode layer`. To keep a GPU free for another process, exclude it. A reserve leaves headroom at planning time and cannot guarantee exclusive access.

```sh
hartsy memory plan -m ./model.gguf "Describe the aurora" --max-tokens 256 --devices cuda:0,cuda:1 --multi-gpu on --json
hartsy text -m ./model.gguf "Describe the aurora" --max-tokens 256 --devices cuda:0,cuda:1 --multi-gpu on
hartsy text -m ./model.gguf "Describe the aurora" --devices cuda:1 --multi-gpu off --cpu-offload off --cpu-fallback off
hartsy memory plan -m ./model.gguf "Describe the aurora" --devices cuda:0,cuda:1 --split-mode layer --split-ratios 2,1 --verbose
hartsy memory plan -m ./model.gguf "Describe the shapes." --image ./shapes.png --no-thinking --max-tokens 64 --json
hartsy memory plan -m ./video.safetensors --modality video --width 832 --height 480 --frames 25 --ram-reserve 4GiB
```

Replace the paths with local checkpoints. `memory plan` inspects the model without loading weights. Its exit codes are 0 for resident or streamed, 2 for infeasible and 3 for unknown. A model-only text preview can assume default context. Supply the actual prompt and `--max-tokens` to size the request. For a conversation, use `--messages-file`. For a Qwen3.5 image, use `--image`. The preview accepts `--system`, `--thinking` and `--no-thinking`. Match the sampling options on both commands, including `--temperature 0` for greedy decoding, penalties, cutoffs and `--graph-decode`. These affect logit and sampler workspace. Inspect `assumedContext` and `promptTokens` before relying on a context projection. Other work can change available memory before generation.

For Qwen3.5 GGUF and the Qwen3.6 checkpoints identified as `qwen35moe`, `placement.kvCacheType` reports the type used to size the cache. On a capable CUDA backend the default changes from F32 to F16 when the prompt plus eight padding tokens exceeds 8,192. A large reply alone keeps the original type. Explicit KV preferences still apply. Before opening CUDA the engine checks the card and installed kernels. It checks the actual backend again before allocating weights. For loaded models, the admin report keeps `kv_cache_type` from admission and shows the latest `current_kv_cache_type` and `current_kv_capacity_tokens` separately.

For a two-expert Wan video, pass the same low-noise checkpoint to `memory plan` and `video` with `--swap-model`. The native preview takes `videoSwapModel` at the top level. If omitted, both use the catalog pair when declared. The engine accounts for both host mappings and the larger of the two GPU weight sets, since the executor frees one before uploading the next. This projection covers matching plain F16, BF16 or F32 safetensors with local umT5 and VAE headers. A hard memory limit requires a verified profile. CPU execution, merged adapters, Bernini and other paired layouts remain unprofiled.

On CPU, Auto can run profiled Llama, Qwen2, Qwen3 and Granite MoE GGUF checkpoints without allocating extra combined projection weights. The engine keeps F32 computation, the requested context and output budget. It warns when separate projections may run slower. Check `placement.skipProjectionFusion` and `placement.projectionCopyBytesAvoided` in `memory plan --json`. The loaded-model API reports `skip_projection_fusion` and `projection_copy_bytes_avoided`. A tighter request may reload an idle model to save memory. Use `--retention keep` to preserve it.

For CUDA GGUF text, `--cache-weight-casts auto` keeps converted projections only when the chosen devices and system commit have room. `off` converts them as needed, which can slow prefill. `on` includes their full potential size before choosing layers and conflicts with expert offload on profiled loaders. Use the same switch on `text` and `memory plan`. Native text and preview use `request.cacheWeightCasts`. Compatible chat uses `hartsy.cacheWeightCasts`. Pass a boolean or omit the field for Auto. A slot with a different explicit setting must be unloaded before switching. The reported `weightCastBytes` per device includes the potential output projection even when a short decode uses a packed kernel.

### Controls

| CLI | JSON memory field | Effect on supported paths |
|---|---|---|
| `--devices cuda:0,cuda:1` | `devices` (string array) | Restrict GPU selectors. Use explicit ordinal keys such as `cuda:0` or `vulkan:1`. |
| `--multi-gpu off` | `multiGpu` | Limit a placement to one GPU. |
| `--cpu-offload off` | `cpuOffload` | Disallow weight offload to host memory. Ordinary host allocations are still necessary. |
| `--storage-offload off` | `storageOffload` | Disallow plans that rely on rereading cold weights. Checkpoints may still be memory-mapped. |
| `--ram-reserve`, `--vram-reserve` | `ramReserve`, `vramReserve` | Leave space for the OS or other applications. |
| `--ram-limit`, `--vram-limit` | `ramLimit`, `vramLimit` | Cap the planner's host or per-device budget. |
| `--retention unload` | `retention` | Select `auto`, `keep` or `unload` after generation. |
| `--primary-device cuda:1` | `primaryDevice` | Text primary within the allowed set. Image and video use `--gpu 1`. |
| `--placement split` | `mode` | Text placement. Choose `auto`, `gpu`, `split` or `offload`. |
| `--split-mode layer`, `--split-ratios 2,1` | `splitMode`, `splitRatios` (number array) | Require a text layer split. Give one positive relative weight per device, in device order. |
| `--cpu-compute`, `--cpu-fallback` | `cpuCompute`, `cpuFallback` | Independently permit CPU execution and CPU-only fallback for text. |
| `--expert-cache-vram`, `--expert-cache-ram` | `expertCacheVram`, `expertCacheRam` | Limit GPU and host copies of routed experts on supported MoE paths. |
| `--prefetch off` | `prefetch` | Skip speculative GGUF expert uploads and block lookahead on supported image and video streaming paths. |

For text, `--prefetch off` skips expert seeding and speculative uploads after each layer. It leaves live cache hits and required uploads for device execution available. `--prefetch on` requires a CUDA GGUF route with an expert cache and CPU execution on misses. When prefetch is required, Auto considers eligible hybrid expert caches even if all weights fit on one GPU. On Qwen4 a cache must be able to hold a complete expert from its own layers. A split cannot pool unused space across cards. The engine rounds automatic cache sizes to the amount the loader will attach. A fixed cache request keeps its size. Forcing GPU-only execution or forbidding CPU misses remains incompatible with this setting. A warm request can change this setting without discarding cached experts. Disabling storage offload still requires physical RAM for the mapped hybrid experts on reuse. The OS can reclaim file pages between calls.

Use `auto`, `on` or `off` for permissions. `on` permits a route when the loader supports it. Sizes are strings in bytes, KiB, MiB or GiB, for example `"512MiB"`. Image and video generation accept the common flags through `--retention` in the table and `--prefetch`. Use existing component or block placement flags for those models. Explicit multi-GPU image and video recipes cannot enforce per-device VRAM caps or reserves. Automatic parallelism stays on one GPU when such a budget is supplied. A text-only shard list cannot satisfy a forced image or video split. A component split needs a recipe that runs the selected role on another GPU. Ming Image, FastFrames and PixVid can move the text encoder only. FLUX.3 keeps both roles on the primary. Explicitly choosing the primary for a role still permits single-device VRAM limits. Use explicit ordinals for secondary Vulkan devices when restricting the allowed list. A pooled DiT estimate checks the primary activation budget but still requires a fit check for each stage.

For a plain Wan image-to-video forecast, pass the requested `--width` and `--height` plus the source frame's `--init-width` and `--init-height`. The optional `--video-resolution` selects the same sizing as generation. `Image` uses the initial frame's dimensions and `Model Preferred` uses the requested dimensions. The default matches the initial aspect ratio within the requested pixel budget. All three snap to the checkpoint's patch grid. The HTTP preview accepts `initWidth`, `initHeight` and `videoResolution` without uploading an image.

The server memory policy also applies to `/v1/systemone`. Decision trunks run on one device. Both Nemotron and Clef require CPU computation in the decision head, even on a GPU. Setting `cpuCompute` to `off` blocks these requests. CUDA Clef-2 GGUF also requires host expert offload and permission to read mapped weights. `expertCacheVram` and `expertCacheRam` limit retained expert copies. Zero cache space leaves misses on the host. Hard memory budgets, forced GPU residency and disabled storage offload cannot currently be guaranteed for decision models. The service rejects those requests before opening or reusing a pipeline. With `retention` set to `unload`, a decision releases its pipeline after the request. A live MOSS-VL session holds the model until its loop stops.

For a live MOSS-VL session, pass `request.memory` when opening `/v1/native/realtime/sessions` or use the text memory flags with `--realtime`. The single-device loader rejects forced splits and expert offload. Both `--retention unload` and `--always-free-memory` release the model after the loop stops.

For standalone Qwen-Image v1 F16, BF16 and F32 safetensors, the CLI and API memory response includes `ditPlan` when the checkpoint supports an exact block inventory. Ranges include the start and exclude the end. Stage zero owns the shared projections. Ranges on the same physical card share its budget. A weight shortage identifies the failing card. A weight fit alone leaves the verdict unknown because activation and transfer peaks have not been measured. LoRA merges, ControlNet, fused projections, other variants and quantized layouts are outside this projection.

The vision CLI accepts `--retention`, `--devices`, `--primary-device`, `--cpu-compute`, `--cpu-fallback`, `--ram-limit`, `--ram-reserve`, `--vram-limit` and `--vram-reserve`. For HTTP, use `request.memory` on native vision, vision sequence and embeddings requests, or `hartsy.memory` on `/v1/embeddings`. Vision and embedding models that use the engine's primary device validate that device against the request. To select a different primary backend on a running server, configure the engine before loading the model. These paths reject forced split or offload modes. Without a memory profile they return `Unknown` in a preview and refuse execution under a budget they cannot check. Open Vision Banana and RMBG 3.0 forward the budget to the image pipeline.

For Depth Anything 3 on CPU, specify the source image dimensions. Set `--batch` to the number of equal-sized views. Small and Base accept up to eight views. Mono and Metric Large process one image. A metric request still requires the focal length in pixels.

```text
hartsy memory plan --modality vision -m da3-s --model-path model.safetensors --width 640 --height 480 --batch 2 --backend cpu --verbose
hartsy vision views -m da3-s --model-path model.safetensors --mode depth --backend cpu --retention unload
```

Here `views` is a folder containing two images. In the native memory plan, use `width`, `height` and `batch` with `modality` set to `Vision`. The F32 safetensors forecast separates `host.load` from `host.vision`. The latter reports the resized dimensions and the larger known minimum across decoding and output. Its `requiredBytes` already includes any new private weight and position copies. A cached grid with the same dimensions reuses its interpolated positions. Each view has its own feature maps, while the CPU convolution uses a single temporary buffer across views.

Auto checks RAM and commit again before the forward pass. Insufficient space for the known allocations stops the request. A larger explicit RAM limit or a positive reserve still cannot be guaranteed because the encoder, managed cache and allocator peaks are unknown. Use `request.memory.retention` set to `unload` to release the model and mapping after a successful CPU call.

For BiRefNet, give the preview the original image dimensions. The CPU forecast reads the selected checkpoint and checks the decoder and output buffers for the requested operation. Matting returns an alpha plane. Background removal also builds a full-size RGB composite. A warm call can reuse resident weights. The complete encoder and decoder peaks remain unknown.

```shell
hartsy memory plan --modality vision -m birefnet-512 --width 1920 --height 1080 --vision-mode removebg --backend cpu --json
```

Use `--vision-mode matting` for a matte. The HTTP preview accepts `visionMode` set to `matting` or `backgroundRemoval`. An omitted mode assumes matting and labels that assumption.

For standalone SAM 3, use `hartsy vision image.png -m sam3 --model-path sam3.pt --mode segment --prompt "red square" --confidence 0.5 --retention unload`. Unpinned Auto uses the CPU executor when CPU fallback is permitted. A forced GPU returns an unsupported-route error. Preview with `hartsy memory plan --modality vision -m sam3 --model-path sam3.pt --width 80 --height 64 --confidence 0.5 --json`, using the original image dimensions. Send the same `threshold` in the HTTP preview as in the vision request. Its default is 0.25. Changing the threshold requires a new runner. For a supported local checkpoint the preview counts owned source tensors, known backbone casts, rotary tables and preprocessing buffers. The full forward pass and returned masks still have an unknown peak.

Standalone DINOv2 embeds one image at 518 × 518 on CPU. Use `dinov2` with a Small, Base, Large, Large with four registers or Giant HF checkpoint. The F32 torch.hub Large layout with four registers is also supported. The CPU profile reads each consumed tensor and checks F32 conversions, the largest live attention or feed-forward buffers and the OS commit budget. For fully converted weights, the engine closes the source mapping before checking forward memory. A borrowed FP32 tensor keeps the mapping open. A raw path to a supported standalone encoder selects image embedding, even in a folder named `dino`. A backbone inside a 3D checkpoint needs its own pipeline.

```shell
hartsy memory plan --modality vision -m dinov2 --model-path model.safetensors --width 1024 --height 512 --backend cpu --ram-reserve 64MiB --json
hartsy vision image.png -m dinov2 --model-path model.safetensors --mode embed --backend cpu --ram-reserve 64MiB --retention unload
```

Supply the original image dimensions in the preview. For both encoder families, `host.imageEmbedding` reports the processed side, token count, cache hit, reserve and separate physical and commit budgets. If a known limit fails, `shortfall` includes the resource, phase, required and available bytes and deficit. A temporary conflict with pending allocations is flagged only when the same input fits without them. A hard RAM limit still counts retained weight copies on a cache hit.

Standalone DINOv3 on CPU checks the mapped checkpoint, persistent F32 conversions and memory for one 224-pixel encoder input. The named `dinov3-vitl16` model requires ViT-L/16. A local checkpoint identified as DINOv3 can also use the ViT-S/16 and ViT-B/16 GELU presets with F32, F16 or BF16 weights. Use the same host limits in both commands. A successful response to a native request with `request.memory.retention` set to `unload` releases that encoder and its mapping. This profile covers one image. It does not size GPU runs or 3D conditioning.

```shell
hartsy memory plan --modality vision -m dinov3-vitl16 --model-path model.safetensors --width 224 --height 224 --backend cpu --ram-limit 2GiB --ram-reserve 256MiB
hartsy vision image.png -m dinov3-vitl16 --model-path model.safetensors --mode embed --backend cpu --ram-limit 2GiB --ram-reserve 256MiB
```

The 3D CLI accepts `--devices`, `--primary-device`, `--vram-limit`, `--vram-reserve`, `--ram-limit` and `--ram-reserve`. Native mesh generation takes the policy in `request.memory`. Use the same `--grid` on `memory plan --modality Mesh` and `3d` to compare a particular resolution. The HTTP memory preview accepts `gridResolution` and `memory` at the top level. An omitted grid or zero selects the checkpoint default for Hunyuan3D shape models.

For supported Hunyuan3D-2 Flux layouts, `host.load` shows incremental F32 weight copies, RAM, commit and reserve. Its `pendingBytes` and `pendingCommitBytes` have already been deducted from the corresponding available amounts. If `blockedByReservation` is true, a concurrent load accounts for the shortfall. `host.mesh` sizes the largest known host workspace at the resolved grid. Its required bytes already include cold copies. Compare each phase against the free reading separately. The engine checks again after matting and after waiting for the cached pipeline. A warm run reserves its workspace again. Mapped file pages can be reclaimed and reread. When `host.mesh.fieldOnly` is true, the engine could verify only the mandatory scalar grid. The weight requirement remains unknown even if the load minimum is zero.

Hunyuan3D Part (P3-SAM) checks the checkpoint mapping and private F32 weights. On CPU, `host.segmentation` also reports the sampled point count and the peak native head workspace. Its required bytes include the weight copies on a cold run. After setup and the first prompt the engine counts the live buffers only through the free memory reading. It releases the remaining reservation before labeling. Feature extraction, managed arrays and labeling still have unknown peaks. CPU shape and Part generation ignore GPU-only byte limits. A GPU Part request with an explicit device budget rechecks available VRAM after waiting for the device.

Auto refuses an impossible minimum and can run when the minimum fits. Unmeasured activations, mesh output and GPU scratch keep the full forecast unknown. A hard budget below a known minimum fails as infeasible. A larger hard budget still fails as unsupported when the full peak is unknown. Other 3D loaders check recorded whole-card peaks where available. Mesh retention and unprofiled limits remain unsupported.

An explicit image or video budget must cover the resident peak if the executor cannot enforce a maximum number of resident blocks. Automatic block streaming remains available. Use the leased generation APIs for explicit unload after generation. Pinned audio sessions cannot honor unload or per-call VRAM budgets. Close the session before changing those settings.

### Restoration

Use `--restore-device` to choose the device for a standalone SeedVR2 request or the restore stage of a video. The engine checks that selector against server and request permissions, including on a cache hit. Both native restore endpoints accept `request.device` and `request.memory`. For example, with local weights already installed, run

```shell
hartsy restore input.png -m seedvr2-3b --devices cuda:0,cuda:1 --restore-device cuda:1 --cpu-fallback off --width 640 --height 360
```

The width and height set a target area. The model preserves the input aspect ratio and crops to multiples of 16. Only an omitted area may shrink automatically. If a specified target cannot fit the untiled VAE on the chosen GPU, the engine reports the cropped size and memory shortfall. Video chains use `--restore-width` and `--restore-height` independently of the generated clip.

SeedVR2 stages the VAE and denoiser separately. A GPU restore requires permission to stage weights from host RAM. A forced resident GPU route, hard memory budgets, disabled storage access, explicit retention or prefetch settings, and multi-device splits cannot currently be guaranteed. The CLI checks incompatible settings before starting a chained video generation. A local `--model-path` can use a sibling VAE and positive embedding. The catalog supplies missing roles when available.

### Music and scores

Preview the CPU decoder's minimum RAM for the requested duration and guidance with a local combined F32 MusicGen Small checkpoint, the three AudioGen Medium files or the four F32 Stable Audio Open Small files.

```shell
hartsy memory plan --modality music -m musicgen --backend cpu --duration 1 --cfg-scale 3 --json
hartsy memory plan --modality music -m audiogen:medium --backend cpu --duration 1 --cfg-scale 1 --json
hartsy memory plan --modality music -m stableaudio --backend cpu --duration 1 --json
```

The HTTP memory preview takes `duration` in seconds and `cfgScale` at the top level. The response's `host.music` reports decoder rows, positions, incremental bytes, cache reuse and whether the preview used defaults. MusicGen and AudioGen reserve EnCodec weight copies once and decoder KV for each request. The AudioGen estimate includes the private decoder, codec and T5 copies plus conversion buffers and the largest temporary decoder projection cast.

Stable Audio Open Small uses its transformer, conditioner, Oobleck VAE and T5 base files. Its distilled sampler runs one branch and decodes the full latent window before trimming to the requested duration. Shortening the output alone cannot eliminate this workspace. The preview includes retained VAE copies and the overlapping latent and decoder tensors. It excludes the full T5 and denoising workspaces.

A shortfall against the corresponding minimum is infeasible. A fitting minimum remains unknown because text encoding, cross-attention and audio decoding have no verified total peak. A hard RAM limit above the minimum still cannot be enforced.

Use `--gpu` to pick the CUDA primary and `--devices` to restrict which GPUs may participate. For a single card, run

```shell
hartsy music "A wooden click" -m musicgen --duration 1 --backend cuda --devices cuda:1 --multi-gpu off --retention unload
```

For a model with a layer-sharded loader such as YuE, use `--gpu 0 --lm-shard-gpu 1 --devices cuda:0,cuda:1`. Listing cards alone does not split a model. The same memory options apply to `music --batch`, `music --score-only` and `score budget`. A batch row may tighten the command's policy. A saved stage bundle excludes the policy, so a resumed job uses its own device settings.

Both `/v1/native/music` and `/v1/native/music/stream` accept `request.memory`, for example `{"devices":["cuda:1"],"multiGpu":"off","retention":"unload"}` on a server whose primary is CUDA 1. The engine checks constraints before loading, including on warm calls. GPU runners cannot guarantee resident weights when CPU offload is forbidden. Music does not yet have verified RAM, pinned-memory or GPU peaks. Unverifiable limits, disabled storage and forced prefetch return an unsupported error before the stream opens. A CPU-only run ignores GPU limits. Live music sessions have a separate request type.

### Live music

Preview a local Magenta RT3 folder before opening a session.

```shell
hartsy memory plan --modality livemusic -m magenta-rt3 --model-path ./magenta-realtime-3 --backend cpu --json
```

For the native preview, set `modality` to `liveMusic` and supply `memory` at the top level. In the opening message to `/v1/native/live-music/ws`, use `request.memory`. For example, `{"devices":["cuda:1"],"multiGpu":"off","retention":"keep"}` works with a server configured for CUDA 1. The corresponding `live-music` options are `--devices cuda:1 --multi-gpu off --retention keep`.

Each session pins the runner and holds its own history in host RAM. The GPU opening budget also leaves room for the histories when processing starts. Model files remain mapped during conversion. On Windows the CUDA preload guard can leave selected weights on the host, increasing transfers per frame. Style changes need CPU computation even when the main model runs on the GPU. Unloading after each call, splitting this runner, forced prefetch and hard limits on unprofiled peaks are unsupported. A fitting opening minimum leaves the overall verdict unknown because later frames and style changes can allocate more.

### Speech synthesis

```shell
hartsy memory plan --modality speech -m piper --voice en_US-joe-medium --backend cpu --verbose
hartsy memory plan "Ready." --modality speech -m kyutaitts:1.6b-en-fr --backend cpu --verbose
hartsy speak "Ready." -m piper --voice en_US-joe-medium --backend cpu --multi-gpu off --retention unload
```

For a GPU runner, use `--backend cuda:1 --devices cuda:1 --multi-gpu off` to select only the second CUDA device. The server validates its existing primary and every configured speech stage against the request. A device list cannot move a live server to a different primary. A forced split needs a runner with a layer executor and at least two distinct GPU stages.

Send `request.memory` to `/v1/native/speech` or `hartsy.memory` to `/v1/audio/speech`. The preview at `/v1/native/memory/plan` accepts `{"modality":"speech","model":"piper","voice":"en_US-joe-medium","memory":{"retention":"unload"}}`. Buffered and streamed speech use the same policy. Unload requires an unpinned runner. Release any live synthesizer lease before requesting it. Duplex sessions stay pinned for their lifetime.

The CPU Piper preview inspects the selected local voice only. Native ONNX loading temporarily holds the source buffer alongside owned initializers. A converted F32 safetensors voice uses mapped storage. Later casts and the synthesis workspace are unpriced, so a sufficient load budget still returns `Unknown`.

For Kyutai TTS 1.6B on CPU, send `{"modality":"speech","model":"kyutaitts:1.6b-en-fr","speechText":"Ready."}` to the preview endpoint. Add `voice` to select a different local speaker. The preview reads the backbone and Mimi headers, separates file mappings from private weights and checks the speaker copy. Supplying the utterance lets the local tokenizer schedule frames and size conditioning and attention caches. Without it, these allocations are omitted. A warm request uses the loaded tokenizer and pays only for new allocations. A pinned synthesizer checks each utterance separately.

If the initial Kyutai request is short of RAM or commit, Auto checks whether releasing idle audio models could cover both deficits. The preview lists the possible release separately in `audio.reclaimableHostBytes`. The engine excludes pinned runners and models marked for retention. It rechecks live memory before proceeding. Use `--retention keep` or disable fallback to prevent this recovery attempt.

Known allocations above a Kyutai RAM limit return `Infeasible`. A smaller minimum still gives `Unknown` because codec output, streaming queues and other workspaces are incompletely measured. Execution checks RAM and commit again before conversion, speaker allocation, generation and decoding. A stream checks each Mimi chunk against the current history and releases the scratch reservation before waiting for the client. Speech cannot enforce a hard host limit across the full run. GPU memory guarantees on GPU paths, forced prefetch and disabled storage are also unsupported.

### Stem separation

For a local DeFormer S release, run the following command with the actual checkpoint path. Use `deformer_m` for M.

```sh
hartsy memory plan --modality fx -m deformer:deformer_s --model-path ./deformer_s.safetensors --backend cpu --json
```

The equivalent request body for `POST /v1/native/memory/plan` uses a model path on the server.

```json
{"modality":"fx","model":"deformer:deformer_s","modelPath":"./deformer_s.safetensors"}
```

The preview reads the tensor inventory. A cold load verifies the release hash and uses that same open file for admission and loading. The engine maps the FP32 safetensors export and copies the original PyTorch release into private memory. The `audio` result separates these costs from `forwardWorkspaceBytes`, the known host buffers for a four-second window. Actual separation includes the decoded clip length in its checks and rechecks the WAV output phase when the caller requests encoded stems.

A shortfall in the known minimum gives `Infeasible`. Otherwise the verdict is `Unknown` because the preview has no recording length and lacks a complete workspace measurement. When `devicePeakUnknown` is true, the GPU byte fields are unavailable. A hard VRAM limit or reserve on this GPU path is unsupported.

### Batch transcription

```shell
hartsy memory plan --modality transcribe -m whisper:tiny --devices cuda:1 --primary-device cuda:1 --vram-limit 8GiB --vram-reserve 512MiB --json
hartsy transcribe clip.wav -m whisper:tiny --devices cuda:1 --primary-device cuda:1 --vram-limit 8GiB --vram-reserve 512MiB
```

Use a catalog selector and local files. For the native API, send `modality` = `transcribe`, `model` and `memory` to
`/v1/native/memory/plan`. The transcription request accepts `request.memory`. Per-call limits can tighten the server policy.
A preview with `diarization: true` also checks for a speaker profile. The selected audio device must already be the server's primary.

When a Whisper lease opens a local runner first, the engine keeps the weight and decoder inventory for later batch requests. Opening the lease reserves host weight conversions. Each call through the lease reserves the decoder cache again, including word timing. On CPU the claim shrinks as the cross-attention and self-attention caches allocate. Each further CPU window or alignment pass must reserve its own room, even when the inventory was unavailable on the first open. On CUDA the decoder cache uses device memory. A CUDA lease checks the available VRAM before each call when the inventory is known. The first batch pass reuses its original admission. In both paths, the engine retires the pending claim when the decoder allocates its caches and checks room again before another window or alignment pass. Requested headroom stays reserved. Cold F32 conversions still need host RAM. A local directory uses the same preset or custom configuration as the loader. For a hard GPU limit, use the batch API.

For Whisper and DistilWhisper, the `audio` result separates file mappings, F32 conversions and one window's decoder
cache. A warm runner can still need a weight upload and a fresh cache. A verified shortfall gives `Infeasible`.
Otherwise the preview returns `Unknown` (CLI exit 3) because the waveform, forward workspaces and alignment peak
are unprofiled. The VRAM limit bounds the known resident target. The reserve is additional free space.
Capped GPU jobs need readable weights and device telemetry. Speaker diarization and SheetSage2 score transcription
have no complete device inventory and reject those limits.

For Qwen35 on one integrated or CPU Vulkan adapter, the host peak includes allocations on the shared heap. The heap still has its own limit. The verbose CLI prints a shared RAM notice. Text placement JSON reports `sharesHostMemory` and the loaded model in the admin memory endpoint uses `shares_host_memory`. Leave room for the larger of the host and device reserves in the shared pool. A discrete Vulkan card with a host-visible window keeps separate budgets. Without `VK_EXT_memory_budget`, `deviceBudgetEstimated` is true. The driver heap size minus this allocator's reservations can overstate free space when other applications use the GPU.

For a supported routed-expert loader, place the checkpoint on fast local storage and preview a bounded cache. A file-backed route can incur repeated reads and slower token generation. Inspect `storageBacked`, `cpuExperts` and the expert cache budgets in the placement response. The `expertUploadBytes` field reports how much temporary uploads add to the device peak. A long prompt can touch every routed expert of a layer, even with a small top-k per token. The estimate leaves room for those misses alongside the cache and treats KV growth as a separate phase on Qwen35. This field is a memory estimate. It does not measure cache hit rate or storage throughput.

```sh
hartsy memory plan -m ./moe.gguf "Hello" --cpu-offload on --storage-offload on --expert-cache-vram 4GiB --expert-cache-ram 8GiB --verbose
```

### Streaming CPU text from a checkpoint directory

For a complete local Hy4 Flash, Ling-3.3-flash or GLM-5.4 directory, set an explicit host budget to opt in to storage reads during generation. Start with a short reply. A slow SSD or a cold file cache can make each token take minutes. The examples below use the same inputs for preview and generation.

```sh
hartsy memory plan --model-path ./GLM-5.4 "Hello" --backend cpu --text-streaming-budget 18GiB --max-tokens 8 --json
hartsy text --model-path ./GLM-5.4 "Hello" --backend cpu --text-streaming-budget 18GiB --max-tokens 8
```

The budget includes at least 4 GiB of free RAM headroom. A smaller RAM limit still applies. The engine checks live RAM, pending reservations and available commit where reported. The budget cannot limit OS file caching or guarantee disk speed. A mapped file can be much larger than RAM. Storage reads and CPU execution must be permitted. These loaders do not split layers across GPUs. GLM accepts at most 512 prompt and reply tokens combined. Ling accepts 2,048 combined tokens and streamed Hy4 Flash accepts 16,384. Count chat formatting and special tokens in the prompt.

For the HTTP host, set `HartsyInference:TextStreamingBudget` at startup, for example with the environment variable `HartsyInference__TextStreamingBudget=18GiB`. The setting belongs alongside `Memory`. A request cannot activate these loaders on a server that has left them disabled. In C#, `EngineOptions.ForMemory(policy, "18GiB")` enables all three. For a single family, set just its individual `EngineOptions` budget in bytes. Leaving the option unset preserves the existing loader defaults. Ordinary GGUF expert offload does not need this option.

### Server policy and requests

Set defaults and restrictions at startup in `appsettings.json` under `HartsyInference.Memory`. A request can narrow the GPU list, lower a ceiling or raise a reserve. A request cannot turn on a permission the server disabled. The existing engine settings endpoint changes individual runtime knobs. The application reads its memory policy once at startup.

```json
{
  "HartsyInference": {
    "Backend": "cuda",
    "Memory": {
      "Devices": ["cuda:0", "cuda:1"],
      "CpuFallback": "off",
      "RamReserve": "4GiB"
    }
  }
}
```

Send this body to `POST /v1/native/memory/plan` to forecast and to `POST /v1/native/text` to run. `model` names a server-local checkpoint or catalog entry. The preview also accepts a top-level `memory` when `request.memory` is absent.

```json
{
  "model": "./model.gguf",
  "request": {
    "messages": [{"role": "user", "content": "Describe the aurora"}],
    "maxTokens": 256,
    "memory": {"devices": ["cuda:1"], "multiGpu": "off", "ramLimit": "24GiB"}
  }
}
```

For `POST /v1/chat/completions`, use the `hartsy.memory` extension. The same extension is available on `/v1/images/generations`.

```json
{
  "model": "./model.gguf",
  "messages": [{"role": "user", "content": "Describe the aurora"}],
  "max_tokens": 256,
  "hartsy": {"memory": {"devices": ["cuda:1"], "multiGpu": "off", "ramLimit": "24GiB"}}
}
```

Native image and video generation carry `request.memory` on `/v1/native/images` and `/v1/native/video/stream`. For a geometry preview, send this body to `POST /v1/native/memory/plan`.

```json
{"model":"./video.safetensors","modality":"video","width":832,"height":480,"frames":25,"batch":1,"memory":{"ramReserve":"4GiB"}}
```

For generation requests, a host or commit admission that would fit without another in-flight reservation returns HTTP 503 before streaming begins. Wait for other work to finish before retrying. A host limit violation still returns HTTP 400. Repeating a request with an unchanged limit cannot resolve that failure.

Use `memory` at the top level of `POST /admin/deployments`. Inspect the startup policy at `GET /admin/memory/policy`, allowed CUDA inventory and host readings at `GET /admin/memory/devices`, and loaded model placements at `GET /admin/memory/models` (alias `/admin/memory`). Loaded-model fields retain their existing snake_case names. For example, `host_required_bytes` and `host_peak_phase` describe the forecast made at load time.

## Routing requests across cards

`IInferenceEngine.MemoryEstimation.AssessAsync` returns `Resident`, `Streamed`, `Infeasible` or `Unknown`. Pass a `MemoryEstimateRequest` with the text request or generation geometry. CUDA GGUF can report request-aware text placement. Header-only estimates, default mesh workloads and specialized host paths have different coverage. A forecast cannot confirm CPU fallback, streaming support or split execution for every family. The loader rechecks admission where supported. These controls govern planning and do not impose an operating-system allocation limit.

## Contracts and limits

- Layer/block sharding places contiguous ranges using available memory or explicit ratios. It pools weights, but sequential boundaries add transfers. LLM final norm/head/sampler live on the final stage; stage-local KV follows layer placement.
- Staged LM decode disables graphs/speculation. SSM/Mamba and Gemma-4 per-layer embeddings are excluded, except `qwen4exp`: its Qwen4 trunk splits layers across devices (cached decode carries each stage's own layer state in `Qwen4DecodeState`, and long prompts pipeline their passes across two stages while `numerics.qwen4StagePipeline` is on; its step graph is captured per segment and replayed across a stage boundary, while the graph-disabling rule above applies to every other staged LM), and its routed experts may additionally offload per stage through `MoeExpertOffload`.
- Most diffusion families use two stages. Qwen-Image supports N stages; three backend instances on two physical cards do not verify three physical GPUs. Sharding disables step graphs/cache/streaming; inspect family-specific fallback logs for unsupported compositions.
- CFG replicas must fit both cards with operating headroom. Exception-only preload success can still leave the secondary thrashing; an active log alone does not prove a speed benefit.
- Wan context parallelism has two-rank/no-dual-expert/no-step-cache restrictions. Qwen-Image CP exists, but the documented unequal-VRAM pair verified fallback, not active two-card execution. LLM tensor parallelism has exact-token correctness coverage; expert parallelism remains open.
- Transfers can use peer/NCCL transport or host staging depending on operation/topology. Missing NCCL has a fallback; do not extrapolate PCIe measurements to NVLink.
- An engine built on the audio card serves an LLM on another card through `TextRequest.Device`. Text slots build their own backend per device and gate only that ordinal, so the LLM loads nothing on the engine's card. A generate or stream request without `Device` lands on the engine's card. `CountTokens` takes no device and loads nothing: it uses an idle loaded slot's tokenizer or an estimate. Audio runner leases (`OpenSynthesizerAsync`/`OpenTranscriberAsync`) always use the engine's backend, and their caller gates that device (`DeviceGate.Acquire(engine.ComputeBackend)`) around each call.
- One engine per card keeps independent requests local; this is a consumer routing pattern, not an automatic API fleet scheduler. DataParallelServingEngineTests records 1.71× for four requests in the August 7 campaign; the old “skeleton only” claim was obsolete.
- Same-GPU engines serialize by default. Concurrent mode is opt-in pending soak; the historical capture-abort allocation leak was fixed. Re-run capacity/cancellation tests for changes.
- Mesh and most world-model placement remain limited; Oasis VAE overlap is implemented. Frame-paced worlds need latency validation before adding boundary transfers.
- Precision differences across SM generations require controls. Same-device split parity does not establish cross-device equality; matched-SM physical pairs still need testing.

### Qwen4 (`qwen4exp`): the context a load reserves

Qwen4 reserves attention cache space on the same stage as its layer. Allocation can happen on first use.
The planner rounds K/V and indexer storage to physical pages. It includes waiting rows and, on each recurrent
layer, the active state, four conversation marks and one extra copy during prefill or mark replacement.
A larger context leaves less room for hot experts. An optional device embedding consumes only room left after
the stage reserve and other costs.

With a VRAM limit or a positive reserve, a text request uses its rendered prompt, complete output allowance and
attention padding. The engine checks each stage again before prefill, accounting for outstanding uploads, cache
growth and reusable rows in this conversation. If the new request needs more than the loaded context, unload the
idle model and resubmit to replan. A hard VRAM policy cannot cover the Qwen4 image tower yet. On an offloaded
stage, uncached experts run on the CPU in bounded batches. This can slow prefill. Warm resident experts stay on
the GPU. The checkpoint and requested output length stay unchanged.

Without these device constraints, `vram.textContextTokens` selects the context. The default of 0 estimates one
token per three prompt characters and counts up to 32,768 reply tokens for the initial load, with a minimum of
8,192. Longer requests can grow when every stage has room. A follow-up turn whose
prompt starts with the last conversation (its prompt, or its prompt and reply as generated) keeps that state and prefills only the new
tokens. When the follow-up outgrows the context the state's caches were sized for, the caches grow in place to the longer context (with
the same room for later turns, or exactly the need when the stage has no room for that), keeping every held row, after the same
per-stage memory check a new context gets, and the grown caches stay allocated for the conversation's life (an explicit
`vram.textContextTokens` is then no ceiling for a held conversation); without the room the conversation is dropped and the follow-up
prefills in full. Either way
the log says so (`[Qwen4] Conversation reuse: grew ...` or `dropped ...: <reason>`), and the reason is on the request's
`[TextService] Request:` line. A conversation past the reserve is sized with room for its next turns (4,096
tokens or a quarter of the prompt) so it keeps reusing; that room is allocated with the caches and held for the conversation's life,
so a model loaded on the same card later sees it as used, and when a stage has no room for it the conversation is sized without it. A request without a `PrefixCacheKey` reuses its tenant's last conversation, so on a
server shared by callers in one tenant the time to first token shows whether another caller's conversation began with the same tokens (no
content is shared); `vram.textPrefixReuse=false` turns reuse off. The load log prints one line with the context, each stage's reserve in MB, and what a longer request
does. Set it with `hartsy settings set vram.textContextTokens 32768`, for one run with `--set vram.textContextTokens=32768`, through the API
with `PUT /settings/engine/vram.textContextTokens` (`{"value": "32768"}`), or in SwarmUI through the engine settings file or `KnobStore.Set`
from the extension. The setting is `Construction`: restart, or load the model again, to apply it.

Cost per full-attention layer (10 of the 40 trunk layers on Qwen4-35B-A3B; the Gated DeltaNet layers keep a fixed state):

- K and V: 2 KV heads × 256 head dim × 2 × F32 = 4,096 B per token.
- Device indexer keys: a 128-wide raw key per token plus a pooled key per 4-token group, F32 = 640 B per token.
- Waiting hidden rows: at most 2,051 rows × 2,048 × F32 = 16 MiB, fixed.

| context | K/V | indexer | waiting rows | all 10 layers |
|---|---|---|---|---|
| 32,768 | 1,280 MiB | 200 MiB | 160 MiB | 1,640 MiB |
| 65,536 | 2,560 MiB | 400 MiB | 160 MiB | 3,120 MiB |
| 131,072 | 5,120 MiB | 800 MiB | 160 MiB | 6,080 MiB |

On a 24 GB + 12 GB split, each card holds the share of its own attention layers. With the 10 attention layers split 6 and 4, the 24 GB card
holds 984 / 1,872 / 3,648 MiB at 32k / 64k / 128k and the 12 GB card holds 656 / 1,248 / 2,432 MiB. The expert cache gets what is left, so
check the load log's per-stage line, then the placement line, before a long-context run.

YuE/CosyVoice use shared LM placement. The historical audio-LM policy chooses Q4_K for single-card fit and unquantized weights when sharded; inspect the resolved family policy and settings before comparing quality. Current settings and defaults are declared by EngineKnobs; see [Settings](SETTINGS.md).

Extension settings historically include GPU_ID, TextEncoderGpuId, VaeGpuId, DitShardGpuId, LmShardGpuId and CfgParallelGpuId. Verify the extension's pinned version for its current surface; do not infer deployment state from this repository.

## Recorded evidence

These are retained August 2026 measurements, not fresh runs. The previously linked local results/2026-08-05_multigpu_speeds.md is absent from the tracked repository. Preserve the numbers with this limitation; re-run tests/run-multigpu-campaign.sh with its required checkpoints for current evidence.

Highlights (RTX 4090 + RTX 3060, PCIe, no P2P — every hand-off host-staged):

- **Qwen3-32B Q4_K_M**: cannot load on the 4090 alone (OOM at 0.3% free) → **runs at 11.8 tok/s** split 16.7 + 10.2 GB (committed regression test).
- **Qwen-Image 20B fp8**: 13.4 + 6.2 GB pooled. Fidelity gates (2026-08-06): same-device split SSIM **1.0000** (> 0.99 gated), cross-device with matched fp8 regime (`numerics.fp8Native=false`) **0.9929** (> 0.95 gated); the default cross-device SSIM (~0.18) is **informational only** — a per-tensor-fp8 outlier-channel regime difference between SM 8.9/8.6, root-caused as NOT a sharding defect (`QwenImageFp8PrecisionDiagnosticTests`; the previously-recorded 0.9734 was contradicted and withdrawn).
- **MiniMax-H3 fp8**: cross-device sharded mosaic root-caused (scale-blind fp8 fallback dequant in `LinearImpl`) and **fixed** — cross-device SSIM 0.17 → **0.9597** at defaults, a real > 0.90 gate again; same-device 1.0000 throughout; pooling +13,998/+10,086 MiB at no wall-time cost in that run (cross-device sharded 30.7 s vs unsharded 30.8 s warm).
- **Chroma HD**: sharded run was *faster* than baseline (49.8 → 39.0 s) — the baseline paid other costs.
- **Wan TI2V-5B** TE placement: **43.7 → 32.7 s**. LTX-1 TE+VAE: **16.4 → 10.2 s**.
- **Wan context parallelism**: mechanism byte-exact; real cross-device SSIM 0.9616 (> 0.90 gated; whole-model cross-arch ceiling 0.7774 measured as the control); slower at tiny geometry (35.7 vs 22.4 s) — the win case is long sequences on balanced links.
- **Collectives**: AllReduce bit-exact cross-device; AllGather **4.79 GB/s** host-staged/SHM on this no-P2P box.
- **Oasis** `VaeDevice` overlap: 5.20 → **3.85 s** warm, SSIM 0.9999, both GPUs concurrently busy.
- **YuE Stage-1 bf16**: 8.7 + 4.3 GB pooled (vs 13.5 GB + activations on one card, or Q4_K crushing); full pipeline sings supplied lyrics near-verbatim per Whisper STT at both precisions.
- **VLM split**: mllama + Qwen2.5-VL exact text parity sharded vs unsharded; mllama per-token decode slower (10.6 vs 14.8 tok/s, no-P2P vision-state copies).
- **SDXL CFG-parallel**: correct (SSIM 0.9984) but 2.6× slower denoise on this box — the F32-staged ~10 GB UNet replica strangles the 12 GB card.
- **Same-device split bit-exactness**: Flux same-device DiT split is bit-exact over 262k output values; Llama-3.2-1B layer split has exact token parity. Cross-device runs are SSIM/tolerance-gated instead only because mismatched SMs (8.6 vs 8.9) legitimately take different fp8/GEMM paths.


Large Wan CP geometry (832×480×25 frames) also lost: 4m09s versus 1m12s single-card. Longer sequences alone therefore do not establish a win on the heterogeneous no-P2P pair. Qwen matched-regime testing remains necessary; never dismiss cross-device corruption as hardware drift without a control.
