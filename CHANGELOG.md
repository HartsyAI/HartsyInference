# Changelog

All notable changes to HartsyInference are recorded here. Versions follow `2.0.0-alpha.N`. The single source of truth is
`<VersionPrefix>`/`<VersionSuffix>` in `Directory.Build.props`. Dates are UTC.

## alpha.583

- Save and resume MAGI-2 video and audio after each step, and decode a preview of saved progress.
- Profile MAGI-2 stages and optionally reserve expert RAM for sequential reads of compressed weights.

## alpha.582

- Run Inkling 2 Mini GGUF and safetensors checkpoints with text and image inputs, reasoning effort, tools and configurable loop counts.

## alpha.581

- Refresh the packaged README with the project story, model catalog, integrations and dependency documentation.

## alpha.580

- Add local CPU image input and reasoning effort controls for Mistral 5 Nano.

## alpha.579

- Add local GroovaMusic Producer inference for noncommercial academic research with user-supplied weights.

## alpha.578

- Generate and edit images with ByteDance DreamLite2 Base and Mobile, including quantized checkpoints.

## alpha.577

- Accelerate MAGI-2 expert decoding and keep streamed W4A8 weights packed until CUDA expands them.

## alpha.576

- Add experimental local MAGI-2 W4A8 audio and video generation on CUDA with bounded expert caches and SSD streaming.

## alpha.575

- Protect image and video models from eviction during memory recovery or device resets while a generation or session still needs them.

## alpha.574

- Recheck idle mapped Qwen4 expert pages before prefill on Windows when available RAM drops between messages.

## alpha.573

- On Windows, idle Qwen4 models can release mapped expert pages when the next turn needs more RAM.
- Auto can keep a dense CUDA model loaded for longer prompts by releasing redundant copies of fused projections.

## alpha.572

- Added automatic GPU expert cache reduction so longer Qwen4 prompts can fit while the mapped model stays loaded.

## alpha.571

- Added local CPU text generation for Mistral 5 Flash with bounded memory-mapped projections.

## alpha.570

- Added request-sized prefill memory planning for short Qwen4 chats with mapped experts on CUDA.

## alpha.569

- Added on-demand expert and embedding reads for Qwen4 GGUF text when a single CUDA GPU and host RAM cannot hold the full model.

## alpha.568

- Added local CPU text generation for Mistral 5 Nano from indexed or consolidated safetensors.

## alpha.567

- Added local Muse Glimmer 1.5 GGUF text and image inference, including memory-mapped Q4_K CPU execution.

## alpha.566

- Added local WearAct garment editing with driving video and garment references.

## alpha.565

- Video tools now resolve together, with optional verified FFmpeg installation on Windows x64 and shared output formats.

## alpha.564

- PixRenderer accepts a single streaming checkpoint with both encoders, the transformer and readout. The original directory layout still works.

## alpha.563

- Added model-aware memory planning with GPU selection, RAM and VRAM limits, and CPU and storage offload controls in the engine, CLI and HTTP API.

## alpha.562

- Fixed exact context limits and removed an unused decode pass for CPU streaming in Hy4 Flash, Ling-3.3-flash and GLM-5.4.

## alpha.561

- Added opt-in GLM-5.4 CPU text generation for local MXFP8 checkpoints with a host memory budget and a 512-token limit.

## alpha.560

- Added opt-in Ling-3.3-flash text generation on CPU with streamed layers and routed experts.

## alpha.559

- Added opt-in Hy4.1 Flash text generation on CPU with layer streaming and a host memory budget.

## alpha.558

- Added PixRenderer streaming video rendering from RGB structure frames and text on CUDA.

## alpha.557

- Added Hy4.1 Flash BF16 and INT4 checkpoint support. The host reference reads selected INT4 experts on demand and still limits models to 1 GiB.

## alpha.556

- JiT-World recordings reuse rotary tables during tiled attention and can keep streamed weights in host RAM with `vram.streamHostCopyMb`.

## alpha.555

- Added support for transcription with the four-layer Distil-Whisper Small.en decoder.

## alpha.554

- JiT-World supports opt-in BF16 attention for tiled recording blocks with `numerics.jitWorldBf16`.

## alpha.553

- DeFormer S and M accept verified single-file FP32 safetensors exports for local twelve-stem separation.

## alpha.552

- SheetSage2 corrects octave-high instrumental scores when the recording confirms the lower octave throughout.

## alpha.551

- All CUDA kernels now build from source and ship precompiled in the CUDA package.

## alpha.550

- JiT-World can reuse attention masks across layers when host and device memory allow.

## alpha.549

- JiT-World reuses time projections and streams layer weights across attention tiles during recorded renders.

## alpha.548

- JiT-World can continue a scene when masked attention exceeds the CUDA score index limit.

## alpha.547

- CUDA packages now ship kernels rebuilt from source, including the Blackwell fix for very small NVFP4 activations.

## alpha.546

- LongCat Avatar now responds to cancellation between transformer blocks, including while it builds the conditioning cache.

## alpha.545

- Added recorded JiT-World scenes to the engine's world service.

## alpha.544

- Added JiT-World continuation with a previous clean block and up to two older scene references.

## alpha.543

- Added four-step sampling and batched object label encoding for the first JiT-World block.

## alpha.542

- Wake word detection now loads the mel and speech embedding models from safetensors.

## alpha.541

- Added region-aware H3 denoising for the first JiT-World block.

## alpha.540

- Added JiT-World box controls, regional attention masks and sampled H3 video conditioning.

## alpha.539

- Added local memory-mapped loading for Realtime1-Mini Thinker speech replies.

## alpha.538

- Added optional pre-call warm-up for Fish Realtime1-Mini turn detection.

## alpha.537

- Added offline Loxi-Edit character replacement through the engine service.

## alpha.536

- Added offline phoneme peak timing for 16 kHz speech using the local Wav2Vec2 LV-60 eSpeak checkpoint.

## alpha.535

- Added lazy loading and native H3 projection mapping for the JiT-World student adapter.

## alpha.534

- Added dense 360-JEPA panorama features with patch alignment across rotations for the three local ViT-L/16 checkpoints.

## alpha.533

- Added local Dust 2B generation of editable Sand3D source from a description or up to four reference images.

## alpha.532

- Added internal WearAct sampling across Wan layers for encoded garments and source clips.

## alpha.531

- Added internal WearAct attention history for garment references and rolling video blocks. Trained editing remains pending.

## alpha.530

- Fish turn detection now falls back to the speech detector while its decisions are late.

## alpha.529

- Added internal WearAct frame grouping and F32 block sampling. Trained garment editing remains pending.

## alpha.528

- Added internal Loxi-Edit checks for offline requests, artifact identities, usable frames and attention cache size.

## alpha.527

- Connected the streaming Wan 2.1 codec to Loxi-Edit and added a count of unused trailing frames. Trained editing remains pending.

## alpha.526

- Connected both Wan experts to Loxi-Edit sampling with clip-scoped attention history. Trained video generation is pending.

## alpha.525

- Added the four-step Loxi-Edit chunk sampler. Trained video generation is still pending.

## alpha.524

- Wan video blocks can retain unrotated Loxi-Edit keys across chunks and apply the new window positions on read.
  This is a cache component only. End-to-end Loxi-Edit generation is pending.

## alpha.523

- Piper 1.5 voices now use their configured vowel clusters without replacing the ids of individual vowels.

## alpha.522

- Voice sessions can send a recognized microphone turn to a host-managed audio responder while keeping typed replies on the existing text service.

## alpha.521

- Fish Thinker can answer a spoken question using tool results returned by the host.

## alpha.520

- World can select two earlier video blocks from a camera path using JiT-World’s history policy.

## alpha.519

- Wan 2.1 VAE encoders and decoders can retain temporal context across separately submitted frame groups.

## alpha.518

- Fish Realtime1-Mini Thinker can stream text and speech from microphone audio and return separate tool proposals.

## alpha.517

- Fish Realtime1-Mini Thinker can combine streaming audio and text in a shared language context.

## alpha.516

- Fish Realtime1-Mini Thinker accepts 16 kHz microphone audio, including the final partial block.

## alpha.515

- Audio can stream Fish Realtime1-Mini Thinker mel blocks into language-model embeddings.

## alpha.514

- Voice can score streaming Fish Realtime1-Mini ATD windows with a caller-provided checkpoint.

## alpha.513

- Audio can encode Fish Realtime1-Mini ATD mel windows into four language-model embeddings.

## alpha.512

- Audio can stream calibrated mel windows for Fish Realtime1-Mini turn detection across cache resets.

## alpha.511

- Voice can decode Fish Realtime1-Mini ATD scores and ignore acknowledgements during replies with a caller-supplied scorer.

## alpha.510

- Voice sessions can use a streaming interruption classifier while microphone capture and speech endpointing continue.

## alpha.509

## alpha.508

- Improved Tatami height and roughness maps by giving the autoencoder the same wrapped border as ComfyUI.

## alpha.507

- Added VRM 1.0 export for rigged GLBs with user-assigned humanoid joints and optional expression bindings.

## alpha.506

- UniRig keeps the input GLB's primitive boundaries, UVs, vertex colors and supported embedded materials when adding a skeleton. OBJ input keeps UV seams and normals.

## alpha.505

- Add local DeFormer-S and DeFormer-M separation for 12 stereo sources. The upstream checkpoints require a separate noncommercial license and are never downloaded or bundled.

## alpha.504

- List local stem separators with their sample rates, checkpoint names and ordered sources. Separate stereo float samples with an installed Demucs checkpoint without downloading weights or converting to PCM16.

## alpha.503

- Generate base color, roughness, ambient occlusion, 16-bit height and normal maps from a texture with Comfy Tatami.

## alpha.502

- Bernini-R can edit a selected video range with reference images while preserving the source timeline and optional audio.

## alpha.501

- MiniMax Music 3 can split its autoregressive model across GPUs when it does not fit on one device.

## alpha.500

- ControlFoley accepts converted safetensors for its VAE and vocoder at their original cache paths.

## alpha.499

- MiniMax-Music3 and Fish Audio S2 Pro now use the built-in Qwen3 vocabulary for offline prompts.

## alpha.498

- Added MiniMax-Music3 prefetch. Offline loading now recognizes single-file components under either supported filename.

## alpha.497

- Added VibeVoice prefetch and support for single-file VibeVoice 1.5B checkpoints.

## alpha.496

- Added support for self-contained Bark voice packages with `vocab.txt` beside the checkpoint.

## alpha.495

- Speaker verification and diarization can share the CAM++ safetensors checkpoint installed for IndexTTS, even when its cache name ends in `.bin`.

## alpha.494

- IndexTTS 2.0 and 2.5 load both standalone and wrapped BigVGAN weights. Their emotion classifier can run offline with the packaged weights, configuration and tokenizer.

## alpha.493

- Piper supports resolved safetensors voices, checks both weights and voice configuration during prefetch, and honors speaking speed in regular and streaming speech.

## alpha.492

- Offline audio installs now load MusicGen Medium and SheetSage2, fix Qwen3-TTS 0.6B voice cloning and CSM on CUDA, and include a donated Kyutai voice with room for the last word of slower speech.

## alpha.491

- ACE Music V1 Flash offers optional cleanup of its decoder's repeating pattern and hiss in quiet moments; hiss reduction is unproven and can darken soft treble.

## alpha.490

- Added local-only model resolution for individual host operations and streaming audio conversion across chunk boundaries.

## alpha.489

- Model series merged since alpha.488: Dexter-1 (parts 4 and 5), YuE2 (parts 5 to 7: score tools, covers and instrumentals, staged resume, decoder choice, batch) and its int8 RmsNorm NaN fix, PixVid 14B video, Grog3D texture and pipeline, Qwen-VL bicubic resize, the sampler seed fix, the Maxwell CUDA test gate, and the supported-model table in `docs/SUPPORTED_MODELS.md`.

## alpha.488

- Magenta RealTime 3 (`magenta-rt3`, Google, CC-BY-4.0: credit "Magenta RealTime by Google") streams 48 kHz stereo music: text-to-music with live style changes; audio input and audio style prompts are not part of this version. `hartsy live-music "disco funk" --seconds 60 --then 30:"a jazz piano trio"` writes a WAV, the engine's LiveMusic service opens a stream, and `GET /v1/native/live-music/ws` streams it over a WebSocket that takes style and sampling changes while it plays. On an RTX 3060 with the F32 checkpoint a 60 s stream took 84.4 ms per 40 ms frame (real-time factor 2.11, 11.22 of 12.9 GB at the peak), so the 3060 does not reach real time; nobody has listened to the output yet. Vulkan, the 4090 and a BF16 checkpoint were not run.

## alpha.487

- Cohere Transcribe 2 (`coheretranscribe`, 2B, and `coheretranscribe:nano`, Apache-2.0, 14 languages) transcribes through `hartsy transcribe -m coheretranscribe`, the Transcribe service and the OpenAI-style endpoint; `--timestamps` gives one start and end per word from the model's two alignment heads, `--align-text` times a script or lyrics you already have (it assumes the text is in the audio, and the clip fits one 35 s chunk), and audio over 35 s is cut at the quietest point and joined. On an RTX 3060 28 test clips in 14 languages gave 56 of 56 transcripts and every word time equal to the official code's except 5 Japanese and Chinese words one frame (0.01 s) off (word error rate 9.25 %, 0.078 real-time factor, peak card use 6.2 GB), and a 62 s clip through two chunks matched it to the word and the hundredth of a second. The nano is built and matches stage by stage, but its own word times were not compared.

## alpha.486

- ACE Music V1 Flash (`acemusicflash`) writes songs with vocals, or instrumentals, up to ten minutes at 48 kHz stereo: `hartsy music "<lyrics or [Instrumental]>" -m acemusicflash -g "<description>"`, and the music routes of the API. On an RTX 3060 a 30 s instrumental and one-minute vocal songs took about 1.1 to 1.7 minutes each, loading not counted, with 4.4 GiB of card memory in use at the peak. Every stage matches upstream on the released weights (BF16 and ComfyUI's INT8 file). The ABC score is an option, off by default (`--cot full`). Licence: show the credit "ACE Music" with a link to https://acemusic.ai; a service whose main purpose is making music from its users' prompts needs a separate written licence. Covers, a given score, LoRAs, streaming playback and songs on Vulkan are not supported; cleanup of generated music is parked.

## alpha.485

- A reply cut off inside a tool call by `max_tokens` now comes back as partial text with a warning (Qwen4 and the shared control-token parser) instead of an empty reply.

## alpha.484

- Universal Brain base (Meta FAIR, research use, CC-BY-NC-4.0: non-commercial, not for a hosted service, not a medical device) turns an EEG recording into one 768-wide token per channel and half second: `hartsy signal eeg.npy --sample-rate 160 --positions positions.npy`, `POST /v1/native/signal/embed`. EEG only: MEG, iEEG, fMRI and fNIRS are refused by name. Filtering, resampling and scaling follow the release's preprocessing (checked against MNE), every encoder stage and all 8 windows of a real 61 s recording match the upstream modules at F32 on the CPU, and on an RTX 3060 the recording's tokens match the CPU's to 7.2e-4 relative RMS (TF32), 55-103 ms per 8 s window at 1.3 GB of device memory; upstream's BF16 flash attention was not compared.

## alpha.483

- Unlimited-SVG (`unlimited-svg`, Baidu, MIT) turns one picture into SVG text: `hartsy text -m unlimited-svg --image pic.png` writes a `.svg`, and `POST /v1/chat/completions` takes one `image_url` part. On an RTX 3060 a picture took about 30 s and peaked at 8.34 GiB; shapes and large text come out close to exact, but circles in logos can bend, "&" can become "S" and a shape can take its neighbour's colour. Against a float32 reference its 263-token reply matched at every position; speed against upstream and Vulkan end to end were not run. The SVG is text and is never run.

## alpha.482

- A Qwen4-35B-A3B (`qwen4exp`) follow-up turn that outgrows the reserved context (`vram.textContextTokens`, or the context planned for the request) now grows the attention caches in place and keeps the retained conversation, so it prefills only its new tokens; before, the whole conversation was prefilled again, one full prefill each time it crossed the reservation. On two A40s a 28,154-token conversation growing from 32,768 to 45,056 tokens reached its first token in 1.5 s against 7.0 s for the full prefill. Growth is all or nothing per stage and passes the same memory check as a new context; with no room the conversation is dropped by name, with the numbers, and the turn prefills in full. Each growth or drop writes one `[Qwen4] Conversation reuse:` log line. Switching the thinking mode inside a conversation (high to off) still costs one full prefill, because the template renders the reasoning effort as the first message.

## alpha.481

- Qwen4-35B-A3B (`qwen4exp`) gives its host memory back on an unload, and decodes and prefills faster. After a load, answer and unload cycle on an A40 the process held 5.3 GB, then 8.4 GB after the third unload, and a reload could be refused; it now holds 0.8 to 1.0 GB. `max_tokens` below 1 is a 400, and a reply limit past the context is cut to what fits after the prompt. Decode steps past the 2,048-token selection budget now replay from the step graph: on two RTX 4090s a step takes 7.0 to 7.8 ms on means at 512 to 32k tokens, 1 to 11 percent behind llama.cpp (the 11 is the 2k prompt, whose mean carries the indexer's go-live), and 2.4 percent or less on medians; split prefill at 8k and 32k tokens takes 1,107 and 3,368 ms (6 and 11 percent faster, 2k unchanged at 386 ms), and `numerics.qwen4SplitPasses` with `numerics.qwen4DensePaged` brings it to llama.cpp's rate (280, 894 and 3,108 ms) at some cost in accuracy. alpha.478 already carried these but did not list them: a request that does not say whether to think thinks (send `enable_thinking: false` to turn it off), and the route takes `stop` sequences, presence and frequency penalties, tool calls, and tools with image input. `--profile old-routes` turns the series' routes that round differently (selection and paged attention, the staged DeltaNet scan, the device n-gram layer, step graphs, prefix reuse) back off.

## alpha.480

- FLUX.3 Klein (distilled and Base; FLUX Kommunity License: non-commercial, with limited commercial use of outputs) runs text-to-image and edits with reference images (one and two were run; the upsampler reads up to ten) through `hartsy image -m flux3` / `-m flux3-klein-base`, in int8 and BF16, on an RTX 3060 and an RTX 4090; `--prompt-upsampler default` first rewrites a short prompt with BFL's caption model (`hartsy pull flux3-klein-upsampler`). An edit with one reference on a GPU keeps its reference, and a held pipeline keeps its activations when an idle one is released.

## alpha.479

- Ideogram 4.6 dev (gated weights, Ideogram 4.6 Non-Commercial licence: serving the model to others needs an agreement with Ideogram) runs text-to-image and editing with reference images through `hartsy image -m ideogram4.6-dev` (`--reference-image`, optional `--magic-prompt`), with 512x512 edits that match Ideogram's own code at 45 to 49 dB; a 1024x1024 image takes about 15 s on an RTX 4090 once the files are in memory, and it streams on a 12 GB card.

## alpha.478

- Qwen4-35B-A3B (`qwen4exp`) prefills, decodes and continues conversations faster. Prompt processing is 2.2 to 2.5 times faster (8,192 tokens: 7.3 s to 3.0 s on an RTX A6000): the MoE experts are read straight from the quantized stacks, and the Gated DeltaNet scan, the n-gram layer and the gated reads run on the device for many rows. Past the 2,048-token selection budget, the prefill attention takes 16 rows at a time against their shared pages, another 8 to 10 percent at 8k and 32k tokens. Decode through the API server on an A40 goes from 53 to 70 tokens a second at a 448-token prompt and from 59 to 61 at 6,500 tokens: step graphs are on by default (`numerics.qwen4StepGraph=false` turns them off), and the n-gram layer, lm_head and the grouped Q8_0 projections run on the device. A follow-up turn keeps the conversation's state and prefills only its new tokens, and the same prompt sent again goes back to a mark 16 tokens before its end (time to first token on a 6,500-token conversation on an A40: 2.0 s to 0.08 s); `vram.textPrefixReuse=false` turns that off.

## alpha.477

- Bernini-R 1.3B (ByteDance, Apache-2.0) generates and edits video and pictures on Wan 2.1 weights through `hartsy video -m bernini-r-1.3b` and `/v1/native/video/stream`: text to video, video edits (`--ref-video`), picture edits (`--init-image --frames 1`) and reference pictures (`--ref-image`). It matches ByteDance's transformer on real weights, and an 848x480, 81-frame clip takes about 21 minutes on an RTX 3060. The Wan 2.2 expert pair (`-m bernini-r-a14b`) takes about 22 minutes for the same clip on an RTX 4090; it has not been compared with ByteDance's code.

## alpha.476

- BiRefNet foreground mattes now cover 20 checkpoints through `hartsy vision -m birefnet` (and `birefnet-lucida`, `birefnet-lite`, `birefnet-hr`, `birefnet-dynamic`, `birefnet-v2-dis5k` and more), the API and `VisionService`: 16 of v1 (Swin, MIT) and 4 of v2 (DINOv3 backbone, DINOv3 License). Ten of them match the upstream PyTorch code on real weights on CPU and CUDA; the other ten are checked by file header only. On an RTX 3060 a v1 image takes about 0.6 s instead of 19 s, and Depth Anything, MoGe and Grounding DINO gain from the same device resizes and window moves with byte-identical output.

## alpha.475

- FLUX.2 Klein 9B and the undistilled Klein Base 9B (Black Forest Labs, FLUX Non-Commercial License: no commercial hosting) run text-to-image and one-photo editing on a 12 GB card through `hartsy image -m flux2-klein-9b` / `-m flux2-klein-base-9b`, matching the official transformer more closely than its own bf16 run; unlike Klein 4B they have no strength-based image-to-image, inpaint, regions or refiner.

## alpha.473

- Stable Audio Open 1.0 (Stability AI Community License) turns a prompt into up to 47 s of 44.1 kHz stereo music or sound effects through `hartsy music -m stable-audio-open-1.0` and `/v1/native/music`: it matches the official code on CPU, CUDA and Vulkan, and a 30 s clip at 100 steps takes about 26 s on an RTX 3060.

## alpha.472

- Depth Anything 3 mono and metric large (ByteDance-Seed, Apache-2.0) run one image through `hartsy vision -m da3-mono-l` (relative depth and a sky mask, no camera) and `-m da3-metric-l --focal-px <px>` (depth in metres from the image's focal length), and through the API and `VisionService` as `Depth` and `MetricDepth`; both match the official model on CPU (every stage within 3e-6) on the shared DINOv2 and DPT code, and the CUDA run on an RTX 3060 is recorded in the parity table.

## alpha.471

- `hartsy video --preset h3-splat-orbit` runs ring 1 of H3-Image-to-Splat: the subject matted onto grey, a 124-frame MiniMax-H3 FL2VA orbit that starts and ends on it, and a BiRefNet matte per frame (no splat yet); the H3 DiT now stays resident or streams per request from that request's own memory need and honours `--vram-mode`, so the full orbit runs on a 24 GB RTX 4090 (992x992, 20 steps, about 2 hours with the DiT streamed).

## alpha.470

- LongCat-Image (Meituan, Apache-2.0) runs text-to-image and instruction editing (`hartsy image -m longcat-image`, `longcat-image-edit`, `longcat-image-edit-turbo`) on the engine's Flux blocks, Qwen2.5-VL encoder and Flux VAE, block-streamed on a 12 GB card (1024², 20 steps in about 4.7 minutes on an RTX 3060); the text-encoder path is not yet compared with the Python reference.

## alpha.469

- Duo v1 conversations now run end to end on the released weights on a 24 GB + 12 GB pair of cards, not in real time (about 267 s per 0.708 s chunk in the demo run); history eviction and video decode now match upstream, the video decoder stays resident when it fits (a 20-block clip in 13:47 instead of 24:16), and conversations that cannot fit are refused with the memory figures.

## alpha.468

- Depth Anything 3 (ByteDance-Seed, SMALL and BASE, Apache-2.0) through `hartsy vision -m da3-s` / `da3-b`: relative depth and a camera (intrinsics and pose) for one image or the views of one scene (a folder is one scene), matching the official model on CPU and, for SMALL, on CUDA

## alpha.467

- Qwen-Image-Layered (Qwen, Apache-2.0) splits an input image into RGBA layers through `hartsy image -m qwen-image --init-image` with `--layers` and `--layer-resolution`, writing each layer as a `layer-NN.png` next to the composite; it ran on a 12 GB RTX 3060 for one 4-step probe only (about 330 s per step), and an empty prompt is encoded as is because the engine cannot caption the image the way upstream does.

## alpha.466

- Ovis-Image (AIDC-AI, 7B, Apache-2.0) text-to-image through `hartsy image -m ovis-image`: the Flux transformer now takes gated MLPs, a text RMSNorm, no pooled vector and text position ids, with a Qwen3-1.7B text encoder and the Flux.1 VAE; one 512x512 4-step image on the RTX 3060 (block-streamed), full-size run and reference image comparison still open.

## alpha.465

- SenseNova-Loop-9B (Q4_K_M) tokenizes like the Hugging Face reference, no longer makes a 4 GB F32 copy of its embedding table, runs its hyper-connections and graph decode on the device (about 18.5 to 24.4 tok/s on a 12 GB RTX 3060) and sizes its KV cache to the request; Qwen3.5-family GGUFs no longer fall to 1.3 tok/s when the embedding table is not resident (Qwen3.5-9B Q4_K_M: 47.2 tok/s).

## alpha.464

- LongCat-Video-Avatar 1.6 is up to 4 times faster at 832x480 (F16 attention by default on CUDA, host copies of streamed blocks) and makes 133- and 241-frame talking clips in a chain on a 24 GB card; SwarmUI gets clip-length and vocal-separation options.

## alpha.463

- RMBG 3.0 background removal draws its matte noise the way torch does on your card (`hartsy vision --seed N`), and on identical noise it agrees with the diffusers reference (Pearson 0.998).

## alpha.462

- Depth Pro 2 metric depth: F16 fused attention and an exact-F32 cuDNN convolution route make a warm S or B image about as fast as the official Python on a 12 GB RTX 3060 (S 103 ms, B 202 ms); SwarmUI gets a one-image depth route.

## alpha.461

- MovieRoll's long clips no longer show dark patches (the text rows no longer read the video history) and MovieRoll uses F16 attention on CUDA by default, about 5 times faster at 864x480; checked through SwarmUI.

## alpha.460

- MovieRoll now decodes long clips in chunks and plans its memory from the clip, so the default 81-frame 864x480 clip runs on a 24 GB card.

## alpha.459

- Amazon Ergo (1.1T MoE) is wired into the engine and checked against transformers on a tiny checkpoint (CPU, CUDA, Vulkan) and on three real MXFP4 layers, with a byte-weighted layer-split planner and a refusal by name for what does not fit; the full model has not been run yet.

## alpha.458

- FastFrames L generates an 81-frame clip in about 7 minutes on a 24 GB RTX 4090 (about 15 minutes before) and uses host memory more carefully.

## alpha.457

- RMBG 3.0 background removal now matches the diffusers reference on a 12 GB card: the cutout no longer comes out slightly translucent, and images are prepared the way diffusers does.

## alpha.456

- FastFrames S is about 3x faster per frame on an RTX 4090 and uses about 33% less VRAM, and FastFrames L now runs on a 24 GB card.

## alpha.455

- FLUX.2 Klein 9B and Open Vision Banana 9B default to an FP8 Qwen3-8B text encoder (`nvidia/Qwen3-8B-FP8`, Apache-2.0, two shards, 9.44 GB) in place of the fp4-mixed file, whose NVFP4 weights are 9.5% from bf16: on 40 COCO images the 9B's mIoU rises from 0.683 to 0.736 (diffusers with the bf16 encoder: 0.725). `numerics.flux2Qwen8bEncoder` selects `fp8`, `fp8-l6bf16` or `fp4mixed`; an install that already has the fp4-mixed file keeps using it, with a notice, until the setting names another build. An FP8 text-encoder weight with a scale companion the loader does not recognise is now refused instead of loaded unscaled.

## alpha.454

- Open Vision Banana 4B and 9B (FLUX.2 Klein fine-tunes that answer a task prompt with a painted segmentation, depth or normal map) are verified on real weights and fixed: LLM-style text encoders no longer take the native FP8 GEMM on SM 8.9+ cards, where rounding every activation to E4M3 corrupted the prompt features (wrong output on RTX 40-series for any model with an FP8 Qwen3, Mistral, Llama or Gemma text encoder); prompt padding rows take their reference's rotary positions on the FLUX.2 Klein edit path and Iris-Z small; the edit path streams DiT blocks so the 9B runs on a 12 GB card; instance segmentation (GrabCut), a FLUX.2 LoRA mapper, release-folder detection by merge manifest, flow-match sigmas bit-equal to diffusers, and release of the source checkpoint mapping after a cast load are added. The 9B still runs on its fp4-mixed text encoder, whose precision limits it; a replacement follows.

## alpha.453

- Fixed the Fibo 2.0 int8 loader rejecting ComfyUI's `layers.N.attention.comfy_attention.config` hints (U8 `{"attention": "comfy_kitchen_int8"}`): they are checked, logged (the engine runs float attention by default; INT8 attention is an opt-in knob, numerically unverified against Comfy), and dropped. A malformed hint is refused; any backend name is accepted with a warning. A file at a pinned side-model path whose SHA-256 differs is refused by `ModelFileLocator.RequireOrEnsure`, which also serves Flux3, Krea2, MossImage and the reference adapter.

## alpha.452

- Depth Pro 2 B, L and H+ run on real weights and match the reference on CPU and CUDA, and Depth Pro 2 now computes in plain F32 on CUDA by default (the engine TF32 default was up to 1e-3 off).

## alpha.451

- Added Maxwell-V1.0-Flash (`maxwell-v1-flash`, 35B total / 3B active, Apache-2.0) to the Text path: the official FP8 checkpoint runs through the engine's Text service on CUDA, with a device expert cache, and gave a coherent answer on an RTX 4090; not CLI-drivable yet, and no Vulkan or split-device placement.

## alpha.450

- Added Apple FastFrames S (1.3B, `fastframes-s`) to the video path: frame-wise causal text-to-video at 832x480, 81 frames at 16 fps, with a KV-cached rollout, a KV refiner and a pixel decoder; L (14B, `fastframes-l`) is wired but not CLI-drivable until block streaming lands.

## alpha.449

- Added Hy4 Flash (Tencent, 220B MoE with 12B active; `hy4-flash`, `-fp8`, `-base`) to the Text path as a host reference model on CPU: text chat with its chat template, thinking off or low effort selecting the no_think template, a size check and a tokenizer.json presence check before any model is unloaded, and tiny-config parity with the HF classes; the released checkpoints are refused by size, and the device path, image chat and the reasoning split are not built.

## alpha.448

- Added Sage S2.1 Flash (320B scientific multimodal MoE, `internlm/Sage-S2.1-Flash`) to the Text path as a host reference model: text chat with its own chat template on one device, a catalog row for the BF16 and FP8 checkpoints, and the vision tower and scientific-data projectors as engine pieces; checked against transformers on a tiny random model only, no real weights have run.

## alpha.447

- Added support for Depth Pro 2 S (`hartsy vision -m depthpro2-s`): metric depth in metres with an estimated or given focal length, for one image,
  several views of one scene and video frames, on CPU, CUDA and Vulkan.

## alpha.446

- Added Bria RMBG 3.0 background removal (`rmbg3`, `rmbg3-int8`; CC BY-NC 4.0): `hartsy vision removebg` and matting draw the alpha matte with the Fibo 2.0 editor. `--remove-background-model rmbg3` also uses it as the cutout step of an image generation (RMBG-1.4 stays the default). Not yet run on real weights.

## alpha.445

- Added a `prompt` block to the recipe descriptors (`GET /v1/native/recipes`, `POST /v1/native/recipes/describe`) saying what shapes each model's
  prompt text: format, negative handling, boxes and encoder kinds. `hartsy merge --model` writes the same facts as `modelspec.prompt_*`.

## alpha.444

- The voice session takes a typed message as a turn (`SubmitUserTextAsync`), can run transcribe-only for command use (`TranscribeOnly`), and hears a chosen language (`Language`).

## alpha.443

- MiniMax Music 3 loads the Hartsy repack the Audio Backend card installs and other flow-transformer files: the official diffusers
  weights (file, shards or index), fp16 copies, Comfy-Org fp32/fp16/int8, and GGUF builds that keep the diffusers names.

## alpha.442

- Added support for Haru-4B, a full-duplex speech-to-speech model that listens and speaks at once: `hartsy duplex <recording> -m haru:q8`
  answers a recording (`--reference` for a voice, `--card` for a character, `--tail-seconds` to let it finish), `POST /v1/native/duplex/respond`
  does the same over HTTP, and `GET /v1/native/duplex/ws` is a live WebSocket conversation held to real time. It runs on CUDA, with `q8` fitting
  a 12 GB card; the other quantizations load but do not answer intelligibly. A base model: no instructions or tools, and no echo cancellation.

## alpha.441

- Added word-level timestamps to Whisper (and distil-whisper): `WordTimestamps` now returns one span per word, and
  `AudioRequest.AlignText` times a script or lyrics you already have instead of transcribing.

## alpha.440

- Added Idol, Idol-turbo and Budget3D: one picture of an object to up to a million 3D Gaussians (a PLY), with `hartsy 3d <image> -m idol`,
  `idol-turbo` (5 guidance-free steps), `budget3d-idol` and `budget3d-idol-turbo` (a token budget, `--budget 0.0625` to `1`, API
  `MeshRequest.TokenBudget`); also `--splats`, `--guidance` and `--framing`. DINOv3 ViT-H+ and a shared head norm, flow sampler and splat
  activations came with it. The files are Comfy-Org's Idol repack, akhaliq's turbo LoRAs and BudgetAny's checkpoints.

## alpha.439

- Hunyuan3D Paint lets a side picture paint the surfaces the front picture sees only obliquely, so the front
  picture's collar is no longer baked onto the side of a head, cut off in a straight line where the collar ends.

## alpha.438

- Hunyuan3D Paint keeps the front picture where it and a side picture both see a surface squarely, instead of blending
  them, so a side picture no longer lays its own features over the face (a doubled ear and tusk on the Orc's cheeks).

## alpha.437

- Added optional left, back and right pictures to image-to-3D (`MeshRequest.Views`, API `viewPngs`, CLI `--view`):
  Hunyuan3D-2mv (`hunyuan3d-mv`) builds the shape from all of them, and Hunyuan3D Paint bakes each onto its own side.

## alpha.436

- Hunyuan3D Paint 2.1's reference projection no longer paints the face onto a hat brim the shape model put lower than
  drawn: the brim takes the picture's own brim and outline, and the face under it stays in place.

## alpha.435

- Hunyuan3D Paint 2.1 bakes the reference picture itself onto the surfaces the front camera sees, so a face looks like the picture.

## alpha.434

- Hunyuan3D Paint 2.1 textures match upstream's: the reference projection is off and the Real-ESRGAN view upscaler is on (and downloads with the model) by default.

## alpha.433

- Hunyuan3D Paint 2.1 views match upstream's, and 3D shape runs stop promptly when cancelled.

## alpha.432

- **Fixed: the second background removal after a free memory no longer fails.** `FreeMemory` disposed the vision service's weight mappings
  but kept its model caches, so the next RMBG cutout (or any cached vision model) reused a model whose weights were closed and threw
  "Cannot access a disposed object: MmapHandle". In SwarmUI's 3D tab this failed every texturing run after the first one that needed a
  cutout. The caches are now emptied with the weights, and the next request loads afresh.

## alpha.431

- **Fixed: Hunyuan3D Paint no longer streaks surfaces that no view sees.** The engine filled unpainted texels from their UV chart alone, so a
  surface hidden from all six views (a forehead under a hat brim, seen when looking up at the model) came out as coloured vertical streaks.
  It now runs upstream's mesh-vertex inpaint first (`PaintVertexInpaint`, a port of `meshVerticeInpaint`): unpainted vertices take the
  colour of the mesh around them, and those seed the 2D fill.
- **Fixed: the reference picture is only baked onto surfaces that face the front.** It was also pasted onto surfaces turned far from the
  front camera (a brim's underside), where the front picture has almost no pixels and stretched into a strip of face on the hat. It now
  applies fully up to about 50 degrees off the view direction and fades out by about 70; the painted views cover the rest.

## alpha.430

- **Fixed: `MeshCleaner.RemoveFlatComponents` sees a flat piece whatever way it is turned.** Thickness was the thinnest side of the
  piece's axis-aligned box, so a sheet tilted 45 degrees about two axes measured 0.71 of its width and stayed. It is now the spread of
  the piece's vertices along the normal of their best-fitting plane (or the thinnest axis, if smaller).

## alpha.429

- **Added: Hunyuan3D Paint bakes the reference picture into the front of the texture.** Paint repaints each view at 512 px, so on a full
  figure a face is a few dozen pixels wide and comes out without eyes or brows; upstream's Python pipeline loses it the same way. When the
  reference carries alpha, the picture's outline is fitted to the mesh's front silhouette, the picture is moved locally (up to 10 px at
  512, smoothed) onto the generated front view, which follows the mesh's own geometry, and then, at its own resolution, replaces that
  view's albedo except where the two still show different surfaces. On the Old Sage test character the face went from a melted blur to
  the picture's glasses, brows, nose and beard lines (2026-11-14, RTX 3060, 2048 texture; the bake took 15 s, as before). A poor fit
  (under 80 percent overlap) falls back to the generated view with a warning. **Behaviour change:** any caller that sends a transparent PNG now gets this by default; the knob
  `numerics.paintProjectReference` (or `HunyuanPaintOptions.ProjectReference`) turns it off. Send the reference square and as large as it
  comes: the diffusion still sees it resized to the view size.
- **Added: `MeshCleanOptions.FlatComponentThicknessRatio` and `MeshCleaner.RemoveFlatComponents`.** Drops loose pieces thinner than a share
  of the mesh's diagonal whatever their area, such as the flat sheets image-to-3D models leave beside a figure. Off by default.

## alpha.428

- **Added: a stall warning for the TRELLIS.2 and Pixal3D flow stages.** When no step finishes for ten times the median step (never under
  two minutes), the engine logs one `[Stall]` warning naming the stage, the free device memory and what to try, and the next finished step throws
  `StageStalledException`. On Windows the memory plan also says when a recorded peak is past the roughly 8 GiB Windows gives one process.
- **Added: `MeshRequest.Quality` presets (`Default`, `High`, `Max`) for the 3D models that have them.** An explicit field still wins; the plan
  says which values the preset filled.
- **Added: an opt-in `Remesh` for textured TRELLIS.2 and Pixal3D (`MeshRequest.Remesh`, CLI `--remesh`).** It rebuilds the surface with a CPU
  port of CuMesh's narrow-band remesh before unwrapping, at a grid of 512 or 1024.

## alpha.426

- **Fixed: a sharded checkpoint loads without its index file.** Picking any `name-00001-of-0000N.safetensors` shard now loads
  its siblings by name when the folder has no `*.safetensors.index.json`, as after a download that fetched only the weights.

## alpha.425

- **Added: Iris-Z image and depth generation (real weights not run).** Sperid Labs' FLUX.2 fine-tunes Iris-Z-small and Iris-Z-big load as
  variants of the Flux.2 recipe: prompt to image, prompt to image + depth, image to depth and depth to image, chosen with `irisz.task`
  (`--iris-task`). Depth comes back in `ImageResult.Depth`. Tested on tiny random weights on the CPU only. FLUX non-commercial licence.

## alpha.424

- **Added: Vulkan support for grouped and depthwise `ConvTranspose1d`, so Kokoro and StyleTTS 2 run on Vulkan.**

## alpha.423

- **Added: Kimi K3.1 decoder on CUDA and Vulkan, synthetic checkpoints only (real weights not run).** `KimiK31Model` runs KDA and NoPE
  multi-head latent attention with the DSA indexer, a dense SiTU first layer, latent SiTU MoE layers, and block attention residuals. The KDA
  recurrence is a new per-key-channel delta op (`IBackend.SsmChannelDecayPrefill`, with CUDA and Vulkan kernels). The row softmax
  (`SoftmaxRows`) and the attention residual (`AttentionResidual`) are shared. ERNIE's multimax head, dense GLU FFN and hyper-connection
  sublayer moved to shared owners. A synthetic decoder matches the CPU on CUDA and Vulkan. The config reader, the checkpoint loader and packed MXFP4 routed experts (CUDA and Vulkan packed linear) are in, tested on synthetic
  checkpoints; the real checkpoint has not been run.

## Unreleased

- **Changed: ERNIE-5.5 stage preload reads each layer's weights ahead with parallel readers, and the host linear behind the
  hyper-connection mixes and the DeepSeek-V4.1 host weights is vectorized (CPU-tested; no speed measured on hardware).** The decode parity
  tools compare the argmax at every position the engine produced logits for (`choices.json`, `compare.py --choice-margin`).

- **Added: Kimi K3.1 Pro on the Text path (`kimi_k31`), text and images (no real-weight run).** A checkpoint directory loads as `KimiK31TextModel` on the
  requested CPU, CUDA or Vulkan device (GPU paths not run), from its `tiktoken.model` with the built-in XTML chat template when `tokenizer.json` is
  absent. Images on the last user turn go through the MoonViT-V2 tower and are spliced at the checkpoint's media placeholder. The tower loads on the
  first image request, so a text load reads none of its tensors; a checkpoint whose tower or placeholder id does not load, and video, are refused by
  name. Multi-GPU placement shards the decoder over the requested devices, one rank per device, and each rank reads only its own share of the
  checkpoint (NCCL or host-staged collective); a placement the decoder does not run is refused by name. Image input and sharded placement are tested
  on CPU only (synthetic checkpoints and CPU virtual ranks; GPU not run). The `kimi-k3.1-pro` catalog row is Structural and not CLI-drivable.

- **Added: ERNIE-5.5 real-dimension checks and the real-weight run harness (no real weights run yet).** A synthetic checkpoint at the real
  checkpoint's dimensions (hidden 4096, 64 heads of 512, FP8 128-blocks, BF16 routers, LM head and indexer projections, split-feature routing)
  matches the CPU on CUDA and Vulkan. The real index maps every key, and the multimax matches the reference. `Ernie5RealCheckpointTests` runs
  on `ERNIE_REAL_DIR` (skipped otherwise), and `docs/Checklists/ERNIE55_REAL_WEIGHTS.md` is the runbook. The indexer ReLU stays unverified.
- **Added: ERNIE-5.5 one-pod run runbook and `scripts/ernie55_pod_run.sh`, which checks the pinned checkpoint and the GPU before the real-weight test.**
  The synthetic checkpoint writer can emit the sharded index layout that the real checkpoint ships.

- **Added: `hartsy 3d -m pixal3d`, Pixal3D shape-only image to mesh (🔧, parity pending).** `Pixal3DImageTo3DPipeline` runs the cascade with the
  projection-mode flows: DINOv3 tokens split into global tokens and a patch map sampled at each voxel's projected position (NAF-upsampled for the
  shape flows), the structure flow and decoder, the 512 shape flow, the upsample, the rounding quantizer, the 1024 flow at 1024 or 1536, the shape VAE
  and dual-grid meshing; `MeshService` routes the new `pixal3d` id, with a catalog entry for the `TencentARC/Pixal3D` files. `--grid` is the final
  dual-grid resolution, 1024 (default) or 1536; `--fov <radians>` sets the camera (upstream estimates it with MoGe, which is not ported; its default
  0.8576 rad is used otherwise). `naf_release.pth` must be placed in `3D/pixal3d` by hand (a GitHub release asset the catalog cannot fetch).
  Not verified on real weights end to end; texture, multi-view and MoGe are not implemented. `Trellis2Runtime` and the new `Pixal3DRuntime` now
  share one matter-and-gate lifecycle (`MatterGatedRuntime<TPipeline>`); a field of view on any other model is rejected before it dispatches.

- **Added: Pixal3D shape-only pipeline (not yet a model id).** `Pixal3DImageTo3DPipeline` runs the cascade over stub-testable stages
  (`IPixal3DConditioner`, `IPixal3DStructureStage`, `IPixal3DShapeFlowStage`): the structure flow at 16, the 512 shape flow on the pooled voxels with
  NAF-upsampled features, the shape VAE upsample, Pixal3D's rounding quantizer (`Trellis2CascadeQuantizer.RoundToCorners`) and token cap, the 1024
  flow on 64 or 96 cells, decode and dual-grid meshing. The grid is 1024 (default) or 1536 and the camera a field of view. `Pixal3DModelFiles`
  finds the flows and NAF in `3D/pixal3d` and the shared decoders and DINOv3 beside it; `ShapeVaeDecoderStage.LoadNextDcF16C32` and the
  `Trellis2ModelFiles` candidate lists are now shared with TRELLIS.2. Orchestration is tested over stubs; the stages have not been run on real
  weights end to end.

- **Added: NAF feature upsampler for Pixal3D (not yet a model id).** `Pixal3DNaf` loads `naf_release.pth` with the safe-subset pickle reader (37 F32
  tensors, nothing executed) and runs the guide-image conv encoder and axial RoPE on the backend, then evaluates NAF's neighbourhood attention only
  at the pixels the projection samples. It does not use `natten`: keys and values are constant inside each low-resolution cell, so the dilated
  window is the 9 x 9 block of feature cells around the pixel's own cell. The query map and upsampled features match upstream's own NAF modules on the
  real weights (worst absolute difference 1.1e-5, test bound 3e-5; `tests/python-reference/dump_pixal3d_naf.py`; `natten` replaced by a brute-force transcription of its dilated definition).
  `Pixal3DConditionerStage` can append the NAF samples after the patch-map samples, giving the 2048-channel features the shape flows read.

- **Added: Pixal3D structure stage building blocks (not yet a model id).** `Pixal3DView` and `Pixal3DProjection` reproduce
  Pixal3D's camera (distance from the field of view) and view-aligned feature lookup: grid cells projected through the pinhole and read from
  the DINOv3 patch map with a bilinear, border-clamped `grid_sample` (`GridSampler.GridSampleRowsBorder`). The coordinates and the sampler
  match values produced by upstream's own `ProjGrid` and `sample_features` code (torch 2.6, fixture and dump script in `tests/`).
  `Pixal3DConditionerStage` builds the (global tokens, per-cell features) pair from the shared DINOv3 conditioner and
  `Pixal3DStructureStage` samples the projection-mode structure flow and decodes it with the TRELLIS.2 decoder, now shared through
  `Trellis2StructureDecoder` (TRELLIS.2 behaviour unchanged). `Trellis2ImagePreprocessor.Prepare` gains a `cropScale` overload for
  Pixal3D's 1.1 crop margin.

- **Added: projection mode for the TRELLIS.2 flows (groundwork for Pixal3D, not yet runnable end to end).** `Trellis2FlowConfig` now
  reads `image_attn_mode` and `proj_in_channels` and accepts the `ElasticSLatFlowModel` sidecar name; a projection flow's blocks add a
  per-block `proj_linear` of per-token features to the cross-attention output and read the cross-attention tensors under
  `cross_attn.cross_attn_block`. `Trellis2SparseStructureFlow` and `Trellis2SlatFlow` gain `Forward` overloads that take the features;
  the existing overloads and TRELLIS.2 results are unchanged. Safetensors headers may now declare `C64`, which can be listed but not
  materialised, so the Pixal3D structure flow (which saves its RoPE table) opens; `Trellis2FlowWeights.Load` leaves that buffer unread.
  Header-checked against the real Pixal3D flows (700 F32 tensors each); nothing has been run with them yet.

## alpha.422

- **Added: the ERNIE-5.5 host model runs on the CUDA and Vulkan backends, with its FP8 weights kept packed (synthetic checkpoint only).** `Ernie5Model` accepts a GPU backend instead of refusing it, and every op dispatches through `IBackend`. A block-scaled FP8 weight now carries its F32 `weight_scale_inv` grid on `Tensor.QuantInfo`, and every backend's `Linear` routes it to `Fp8BlockLinear` (`Fp8BlockDispatch`), so the linears and MoE experts of an FP8 checkpoint run without dequantizing to F32. The residual stream and layer glue stay host arrays, so each op still round-trips through the host. Residency is not improved: on CUDA each packed weight is uploaded on every call, so a forward is PCIe-bound, and on the CPU each FP8 linear decodes its weight into a transient F32 copy first. No real-checkpoint GPU run has been done. `Ernie5ModelGpuParityTests` checks the synthetic F32 and FP8 checkpoints' logits against the CPU on CUDA and Vulkan, and `Ernie5Fp8ReferenceTests` checks the FP8 path against its dequantized F32 twin.
- **Fixed: Windows processes exited at CUDA start when cuDNN was in the engine cache.** NVIDIA's `cudnn64_9.dll` loads
  `cudnn_graph64_9.dll` and its other sub-libraries by bare name through the normal Windows search, which skips its own folder,
  and calls `exit()` when one is missing ("Invalid handle. Cannot load symbol cudnnGetCudartVersion", exit code 9). The engine
  loaded the dispatcher by full path from `~/.cache/hartsyinference/cudnn/cuda<N>/lib`, so every CUDA backend start died in
  `CudnnRuntime.LogStatus`. Machines with no system CUDA toolkit hit it from alpha.407, when the cached cuBLAS made CUDA usable.
  The resolver now puts the cuDNN folder first on the process `PATH` before loading it, and skips a folder that lacks any
  sub-library the dispatcher needs.
- **Added: Hunyuan3D-2.1 shape (validation-pending).** `Hunyuan3DShapePipeline.LoadFromPath` runs a repacked `tencent/Hunyuan3D-2.1` checkpoint: a new 21-block DiT with U-skips, a time token and a mixture of experts (`Hunyuan3DPlainDit`), DINOv2-large conditioning and the existing VAE and mesher; the config reader understands the 2.1 yaml. The DiT matches the Python reference at fp32 rounding level for one forward (block outputs and final velocity correlation 1.0, relative L2 at most 6e-5; VAE occupancy 0.99999) and a 10-step mesh renders on an RTX 3060 in 34 s. There is no catalog id yet because the upstream checkpoint is a pickle; see the status doc.
- **Added: Hunyuan3D-2 Fast, Turbo, mini and multiview builds.** `hartsy 3d -m hunyuan3d-fast|hunyuan3d-turbo|hunyuan3d-mini` (each its own catalog id and download set; `hunyuan3d-mv` downloads but has no CLI path yet because a request carries one image). The checkpoint's own `config.yaml` sets the architecture: Fast and Turbo embed the guidance scale and run one forward per step, Turbo samples sigmas from its consistency table (5 steps by default), mini has 8+16 blocks and 512 latents, and Turbo decodes with FlashVDM (turbo VAE, hierarchical grid with adaptive KV selection). Against the upstream Python the DiT velocity correlates 1.00000000 for every build (relative L2 4e-6 to 4e-5) and the FlashVDM field 0.99999979. `Hunyuan3DShapePipeline.GenerateMultiView` takes one to four views for 2mv checkpoints. mini-turbo (DINO at 1022) is refused. See the status doc.
- **Fixed: Hunyuan3D-2 meshes were melted blobs facing inward.** The sampler passed the DiT `sigma*1000` where it expects `sigma`, so the DiT saw a time 1000 times too large at every step (velocity correlation with upstream 0.53 to 0.73, now 1.00000000), and the marching-cubes triangles faced inward. On the same image and seed a 20-step, grid-128 mesh goes from 228k triangles in 101 pieces to 77k triangles in one watertight piece, matching the upstream Python mesh. The schedule now starts at sigma 0 as upstream does and skips the final zero-width step. Hunyuan3D-2 stays in the validation-pending table: one image checked, see the status doc.
- **Added: Hunyuan3D architecture dossier** with the Tencent Hunyuan 3D 2.0 Community License terms (territory excludes the EU, UK and South Korea; no training other models on outputs) and a real-weight reference dump script.
- **Added: UniRig skeleton generation (stage 1 of the auto-rigger), validation-pending.** `HartsyInference.ThreeD.Models.UniRig`
  ports the `VAST-AI/UniRig` articulation-xl skeleton stage: the Michelangelo-style point encoder (65,536 points with normals, 1,024
  farthest-point queries), the OPT decoder hosted on `GenericTransformer` with the checkpoint's keys remapped, the 256-bin
  skeleton-tree tokenizer and its grammar as a sampler step, and mesh preparation (welding, normalization, upstream's `mix` point
  sampler) in pure C#. The `.ckpt` is read with the safe-subset pickle loader. Not yet wired to `hartsy 3d` or `MeshService`; skinning
  and rigged-GLB export follow in later PRs. Deviations from upstream: one sampled sequence instead of 15-beam sampling, a seeded
  Fisher-Yates point subset instead of numpy's stream, no decimation, retry with the next seed when a draw does not decode.
  `HartsyInference.ThreeD` now references `HartsyInference.LLM`. On the real checkpoint, an Xbot humanoid yields a 52-joint body with
  fingers and a horse a 32-joint quadruped (CUDA, RTX 3060, about 2 s per generation after load); no Python reference was run.
- **Added: UniRig skinning (stage 2), validation-pending.** The skin network of `VAST-AI/UniRig` in pure C#: UniRig's point
  transformer (k=5 sparse-conv stem with BatchNorm, QK-norm patch attention, no pooling; `UtoniaEncoder` was checked and does not
  fit), the global point encoder shared with stage 1, bone encoder, mesh-to-bone cross-attention and the per-bone scoring head, the
  geometric voxel prior (grid 196, geodesic distances over mesh edges and interior voxels, no pyrender), and upstream's `reskin`
  (nearest-sample median, one diffusion step, small-weight cut-off). Weights are non-negative and each row sums to 1. Runs on the CPU
  backend in minutes (Horse, 494 vertices, 32 joints: 400 s); GPU timing is not measured.
- **Added: `hartsy 3d -m unirig`, mesh in, rigged GLB out.** `MeshService` routes the new `unirig` id (`MeshModelIds.RigMesh`) through
  the existing `MeshRequest.SceneMesh` input and the GLB `MeshResult`; no request or result field changed. The pipeline reads one stage's
  checkpoint at a time (1.4 GB skeleton, 4.4 GB skin, F32), writes bones named `bone_0…`, tails in node `extras`, inverse bind matrices
  and the top four influences per vertex (`SkinnedGlbWriter`, separate from the hair-card writer). Pass the folder holding
  `skeleton/articulation-xl_quantization_256/model.ckpt` and `skin/articulation-xl/model.ckpt` with `--model-path`; `--steps` and
  `--grid` are rejected. Validation-pending: no Python reference was run, so parity is not claimed.
- **Added: TRELLIS.2 shape-only image to mesh.** `hartsy 3d <image.png> -m trellis2` and `POST /v1/native/mesh` (model `trellis2`) turn one
  image into a GLB with positions and computed normals (no texture, no UVs). The chain is foreground preprocessing, DINOv3 conditioning,
  the 1.3B dense structure flow and decoder, the sparse shape flow (once at 512, or the 512 to 1024 cascade), the shape VAE decode and
  dual-grid meshing, all in C#. `--grid` is the final dual-grid resolution for this model: 512, 1024 (default, `1024_cascade`) or 1536
  (`1536_cascade`); other values are rejected before any weight loads. `--grid` keeps its meaning for the other models. An image with an alpha
  channel is used as the cutout; one without needs the BiRefNet-matting checkpoint (a stand-in for upstream's RMBG-2.0, which is not used).
- **Fixed: TRELLIS.2 and HairDeck now find their Vision-folder checkpoints (DINOv3, BiRefNet-matting) through the configured Vision folder, and a matting checkpoint installed after the first TRELLIS.2 load is used without a restart.**
- **Added: config-driven TRELLIS.2 flow classes** (`Trellis2SparseStructureFlow`, `Trellis2SlatFlow`: shared adaLN with a per-block
  modulation, QK RMS norm, 3D RoPE), the guidance-interval FlowEuler sampler with CFG rescale, `pipeline.json` parsing, cascade
  token-cap logic, and `ShapeVaeDecoder.Upsample` (the decoder's first levels, returning coordinates). The existing full decode is unchanged.
- **Fixed: TRELLIS.2 meshes shaded with dark vertical streaks and speckle.** A dual-grid quad is wound the same way whichever side of the surface
  is inside, so about half of a raw mesh's triangles faced inward and the vertex normals averaged across them were wrong. The pipeline now
  unifies the winding (`FaceOrientation.Unify`, as upstream's `unify_face_orientations` does) before computing normals. CoLa3D shares the
  dual-grid mesher and is unchanged.
- Parity: the DINOv3 conditioning, the 512 shape flow forward and the guided sampler match the upstream Python on the CPU (correlation 0.99993 or better); the structure stage is not checked. The catalog entry is Structural and the status row is 🔧.
- **Added: a model-independent mesh post-processing and PBR baking toolkit in `HartsyInference.ThreeD`.** `MeshDecimator`
  (quadric edge collapse with the upstream 3x-then-target schedule), `MeshCleaner`, `TriangleBvh`, `UvUnwrapper` (chart
  segmentation, planar projection, atlas packing), `Rasterizer`, `SparseAttributeVolume` with `SparseAttributeSampler`,
  `TextureBaker`, `Inpainter` (Telea) and `PbrGlbWriter` (embedded PNG textures, glTF metallic-roughness packing, optional Z-up
  to Y-up). `PbrMeshPostProcessor` chains them for a mesh plus a sparse attribute volume. Pure C#, no model dependency, and
  `GlbWriter` and `HairCardGlbWriter` are unchanged. Differences from upstream `to_glb` are listed in
  [MESH_POSTPROCESS.md](docs/Research/MESH_POSTPROCESS.md).

## alpha.421

- **Added: Vulkan `LeakyRelu` and `AdaInstanceNorm1d`.** Both threw "not yet implemented" on the Vulkan backend, which stopped
  Kokoro, StyleTTS 2 and CosyVoice 2 from running there. The same stubs also blocked the CAM++ speaker encoder, the AuK VAE
  encoder, Silero VAD and other callers on Vulkan. `LeakyRelu` is an elementwise op; `AdaInstanceNorm1d` is a new two-pass kernel
  that matches the CPU and CUDA semantics.

## alpha.420

- **Added: host APIs for MOSS-VL-Realtime**, so an app that lists and drives local models (the SwarmUI LLMAssistant extension)
  needs no model-family knowledge. `TextService.InputCapabilities(path)` answers whether a GGUF or checkpoint folder takes images,
  video and live sessions from its header or `config.json` alone (MOSS-VL has no `mmproj` sidecar, so the old sidecar test called it
  text-only); it loads nothing and never throws. `TextService.LoadedPlacements` now lists a loaded MOSS-VL model with a
  single-device placement, so "loaded, and where" works for it.
- **Added: the NF4 and FP8 releases, and the BF16 folder, are catalog variants you can download.** `ModelDownloader.DownloadVariantAsync`,
  `hartsy pull moss-vl-realtime --variant nf4|fp8|bf16` and `POST /admin/models/pull` with `variant` fetch a folder at its pinned
  revision into `LLM/moss-vl-realtime-<variant>/`, verify every file's SHA-256, and check that every shard the index names is on
  disk. The BF16 variant moved from the GGUF's folder to its own, because a folder holding both a GGUF and a shard index is ambiguous.
- **Added: `paths.ffmpegDir`.** Video decode and encode now look for `ffmpeg` and `ffprobe` in that folder before `PATH`, and the
  error for a missing ffmpeg names the setting.

## alpha.419

- **Added: a live window for world models, `hartsy world --view`.** It plays frames at the plan's frame rate as the session generates
  them, and steers the run from held keys: hold a key to move, release it to stop. Esc or Q, or closing the window, ends the run the
  way `q` does, so the PNGs and the MP4 are still written. The window needs a display and cannot be combined with `--interactive`. It is
  built on Avalonia 11.3.22, the version already in the local NuGet cache; the rest of the engine has no window dependency.
- **Added: control schemes for world models.** `IWorldControlScheme` maps held keys to the action a session takes, and a model declares
  one with `WorldCapabilities.LiveControls`. Built in: the SANA-WM camera (`wasd`, `ijkl`), Oasis (WASD, space, shift, ctrl, arrows
  for the camera) and DIAMOND (fire and left or right). A model with no live control (SANA-WM stage 1) plays its clip when the run
  completes. A new world model adds a scheme and nothing else; `docs/Research/WORLD_LIVE_VIEWER.md` has the steps.
- **Changed: streamed frames are written by background PNG writers.** PNG encoding took about 110 ms per 1280x704 frame on the consumer
  thread, so a 24-frame chunk spent 2.7 s writing and the model waited on it. Four writers now encode in parallel behind a queue of
  32 frames, and the stream waits only when that queue is full. The frames and the MP4 are byte-identical to before.
- **Fixed: a live window closes on every exit, and a failed run says so.** A failed stream is reported to the window, which stays up
  with the error until it is closed. Ctrl+C on an unbounded run keeps its files and reports the run, not "Cancelled.". Oasis and
  DIAMOND take one action per step, so their window buffers two frames rather than two seconds, and they stop after `--frames`.
- **Added: a where-the-time-went breakdown** printed at the end of every `--view` run, and under `diagnostics.stageProfile`.
>
## alpha.418

- **Added: ERNIE-5.5-Flash-Base multi-token-prediction layer on the host reference.** With `Ernie5LoadOptions.Mtp`,
  `Ernie5Model` loads layer 43 and drafts the token after next: `ForwardStream` returns the target's pre-head stream,
  `MtpForward` runs the MTP layer on it (chained steps feed its output back), and `MtpHidden` plus `Logits` read the draft through
  the shared LM head. Verified on a synthetic checkpoint only; the Text path does not draft yet. A checkpoint is no longer refused
  for having MTP layers.

## alpha.417

- **Fixed: a SANA-WM stream over HTTP ran its whole job outside the long-running queue.** Opening a batch or chunked world session
  reserves nothing, so its stream loads the model and runs it; it now takes a long-running slot like any other generation (or gets
  a 429 when the queue is full), where before it could share the GPU with an image or video job and run out of memory. An
  interactive session is unchanged. `IWorldSession` gains `DefersDeviceWork` (default false) for this.
- **Fixed: a world stream that failed left nothing in the server log, and a client that disconnected made the error handler throw a
  second time.** Failures are logged and sent to the client as an error event; a disconnect ends the stream quietly. An action sent
  to a session closed a moment earlier now returns 404, not 500, and `hartsy world --actions ","` is refused with a message.
- **Fixed: a SANA-WM DiT whose weight upload ran out of memory partway kept the weights it had already put on the GPU.** On the
  12 GB card a failed load now frees them.
- **Fixed: `Conv2dDepthwise` accepted an output with another batch than its input and wrote past the end of it.** The shared shape
  contract now refuses it.
- **Fixed: `DepthwiseConvGlu` failed to launch on an input with more than 65,535 frame rows.** The vectorized kernel puts them on the
  grid's y axis, and the general kernel now takes over past the cap. The frame scan refuses more than 65,535 heads with a clear
  message.
- **Changed: the frame scan's GEMMs ignore `numerics.gemmF16`.** Its Gram errors compound over the recurrence, so it keeps TF32
  (or plain F32) whatever that setting says. Default settings are unchanged.
- **Changed: the model stage timer has its own setting, `diagnostics.stageProfile`.** `diagnostics.profile` no longer adds the
  device syncs around every stage, and the SANA-WM softmax blocks report one row each, as the GDN blocks do.
- **Fixed: `HartsyInference.Engine.Tests` did not compile** against the Cuda project, which now grants it access to
  `CudaRedistProvisioner`'s internal override.

## alpha.416

- **Added: SANA-WM stage 1 (`sana-wm`).** `hartsy world -m sana-wm --image <png> --prompt-file <txt> --intrinsics fx,fy,cx,cy
  (--actions "w-80,dw-40,aw-40" | --camera poses.npy)` renders up to 161 frames at 704x1280 and 16 fps from one image, a prompt
  and a camera path (per-frame poses, or an action script over `wasdijkl`). It matches NVIDIA's stage-1 reference on an RTX 4090
  and on a 12 GB RTX 3060, where the upstream code does not fit: a 161-frame clip takes about 3 minutes on the 4090 and 14.5
  minutes on the 3060. The refiner, FP8/FP4 and Pi3X intrinsics are refused when the request is planned. The weights are
  non-commercial (the LTX-2 VAE is under the LTX-2 community licence).
- **Added: SANA-WM streaming (`sana-wm-streaming`).** The same model distilled to be chunk-causal. It generates 24 video frames
  at a time and decodes each chunk as soon as it is done, and the camera can change while it runs: `--actions "w-24,d-24,s-24"`
  drives it, `--interactive` steers it from the keyboard (`wasdijkl`, space to release, `q` to stop), and `--unbounded` runs
  until stopped. Each frame is written to disk as it arrives, and `q` or Ctrl+C saves what was generated and muxes the MP4. A
  chunk takes 1.75 s on the 4090 and 7.7 s on the 12 GB 3060; every frame matches upstream's streaming sampler at PSNR 44.9 dB
  or better on both. The refiner (`--refiner`) is written and off by default; it has not run on a GPU.
- **Added: new backend ops for SANA-WM.** `FrameDeltaScan` (with an optional carried state), `DepthwiseConvGlu`,
  `UcpeTransform`, `DepthwiseConvFrames` and `RmsNormRelu`, each with a host reference and a CUDA kernel, plus `Exp` and
  `Reciprocal`. A SANA-WM step takes 2.59 s on the 4090 against 3.05 s for upstream PyTorch. Existing ops are unchanged.
- **Added: streaming building blocks.** `ChunkPlanner`, `RollingTokenWindow`, `FrameTailCache`, `CausalStreamCache` and
  `SelfForcingFlowSchedule` (Diffusion), `LiveCameraPath` and `ICameraIntegrator` (World), `ChunkedWorldSession` and
  `StreamingFrameWriter` (Engine). Another chunk-causal world model can reuse them. `vram.sanaWmStreamState` (default `auto`)
  holds the carried state in BF16 on cards of 16 GiB or less, as upstream does, and in F32 on larger ones.
- **Added: shared pieces for SANA-WM.** `VideoTemporalTiling` for decoding a long video latent in overlapping tiles, `CameraRayFrame`,
  `CoverCropMapping` and a `PluckerLayout` option on `PluckerEmbedding` (the existing overload is byte-identical), and a
  `World.Tests` project.
- **Fixed: CUDA `BatchedMatMul` wrote F32 into a BF16 output buffer.** The cuBLAS output type now follows the output tensor's
  dtype. `Conv2dDepthwise` also takes a BF16 output on CUDA.
- **Changed: Gemma-2 text encoders apply the attention-logit softcap (50).** Lumina-2 uses Gemma-2-2B, so its images change; this
  was a deliberate fix. Gemma-2 also encodes right-padded batches and can return the post-final-norm hidden state.
- **Changed: `CausalConv3d` holds one weight form** instead of both: the per-tap slices are cut on first use, and a convolution
  the native 3-D op keeps declining releases its 5-D form. SANA-WM's decoder drops from 1762 to 999 MB of weights after its first
  decode with byte-identical frames, and an LTX-2.5 clip is byte-identical too. The first decode in a process pays the slicing,
  about 1.7 s.
- **Changed: world planning.** `hartsy world --frames` below 2 is refused, random seeds are drawn and recorded, and an unknown
  world model id throws instead of loading Oasis.

## alpha.415

- **Fixed: multi-image and video prefill no longer grows with frames squared.** The gated cross-attention layer (MOSS-VL)
  ran every prompt row's attention once per image group, projected each, and masked away all but one group's rows. Groups whose
  rows are one contiguous range (every MOSS-VL group) now attend only their own rows over their key prefix, the results are
  stitched in row order and projected once, and their `[1, T, hidden]` row masks are no longer built. Same results (segmented and
  single forwards agree within 1.2e-3; the video reply is unchanged). MOSS-VL GGUF prefill on Vulkan (RTX 3060):

  | frames | before | after |
  |---|---|---|
  | 16 | 5.2 s | 0.9 s |
  | 32 | 35.0 s | 2.3–3.4 s |
  | 64 | 378 s | 10.2 s |

  Decode with 64 frames held went from 12.1 to 20.4 tok/s; up to 32 frames it stays at 30.5 to 31.8 tok/s (28.4 before at 32
  frames). Groups without a range keep the masked path, with the output projection now applied once to the summed groups.
- **Added: `MossVlProfileTests`** (`Category=GpuBenchmark`, opt-in `HARTSY_MOSS_VL_PROFILE=1`): vision tower per frame (about
  325 ms for a 256×256 frame on Vulkan), prefill and decode by frame count.

## alpha.414

- **Added: the MOSS-VL NF4 and FP8 releases load from their folders.** `hartsy text --model-path <MOSS-VL-Realtime-NF4> --precision
  q8_0 -i photo.png "…"` names a red circle and a blue square on Vulkan at 28.8 tok/s; the FP8 release with `--precision q4_k` does
  too at 9.7 tok/s. The first load converts once into `_gguf-cache` inside the folder (about 3 minutes); later loads map it.
- **Added: quantized Hugging Face checkpoints load through one shared path.** `HfQuantWeightCache` (ModelAssets) reads any
  checkpoint `HfQuantCheckpoint` indexes (NF4, FP8 block or per-channel, GPTQ, MXFP4, NVFP4, MLX), borrows the weights used as
  stored, and caches the converted ones as GGUF; FishAudio Drama 3 uses it too. `DenseTextWeightPolicy` (LLM) picks each weight's
  load type: 4-bit sources as Q4_K (else Q4_0), 8-bit ones as Q8_0, where the backend keeps them packed.
- **Added: compressed-tensors FP8 with per-row or per-tensor scales** (llm-compressor `FP8_DYNAMIC`), the layout of the MOSS-VL FP8
  release. Decoded against BF16: 2.7% relative RMS.
- **Added: `--precision` / `TextRequest.WeightPrecision`.** Re-quantizes a checkpoint folder's plain BF16 projections (q8_0, q6_k,
  q5_k, q4_k, q4_0) so a model too large in BF16 fits a smaller card.
- **Changed: the GGUF quant cache converts several tensors at once** (`GgufWriter.ProduceAhead`), still writing them in order.
- **Fixed: the MOSS-VL vision tower of a quantized folder reads only its own weights**, instead of folding the text model's FP8
  scales and failing.

## alpha.413

- **Added: live MOSS-VL sessions over HTTP.** `POST /v1/native/realtime/sessions` opens one (the model loads through the
  long-running queue). `POST …/{id}/frame` takes a base64 PNG and its timestamp, `POST …/{id}/prompt` a prompt, and
  `GET …/{id}/stream` is server-sent events (`round_start`, `text`, `silence`, `control`, `frames_dropped`, `error`) with a
  keep-alive comment while the model is silent. `GET …/{id}` returns the counters and `DELETE …/{id}` closes the session and frees
  its device slot. Sessions idle longer than `RealtimeSessionIdleTimeoutMinutes` (10) are closed. Checked end to end on Vulkan
  against the GGUF: open, three frames, a prompt, the stream, stats, close, then 404.
- **Added: `video_url` content parts on `/v1/chat/completions`.** A `data:video/…;base64,` part becomes the message's video for
  video-capable models (128 MiB at most, one per message); a remote URL or a non-`video/` type is refused. Chat completions now
  takes bodies up to `MaxVideoRequestBodyBytes` (256 MiB), as native video does, instead of Kestrel's 30 MB default.
- **Changed: live-session streams.** One stream per session (a second gets 409); a session whose loop failed reports its `error`
  event and is closed, freeing its device slot, and later input to it is a 404; closing a session never reports a failure for one
  already removed.
- **Changed: world and realtime sessions share `SessionRegistry<TSession>`.**
- **Added: `tests/HartsyInference.API.Tests`.** It also runs `SeedVr2ModelLayoutTests`, which had no project before; its one
  Windows path-separator bug is fixed.

## alpha.412

- **Added: live MOSS-VL-Realtime sessions.** `hartsy text --realtime -m moss-vl-realtime --video clip.mp4 "…"` (or `--frames-dir`)
  replays the frames at their own pace into a running session, takes further prompts from stdin, and prints the reply as it
  streams. The engine side is `ITextService.OpenRealtimeAsync`, which returns an `IRealtimeVlmSession` (push frames and prompts,
  stream round-start, text, silence, control and dropped-frame events). A session holds its device's text slot until disposed and
  takes the device gate per forward. On Vulkan, frames of a red disc with "What color is the circle?" give "The circle is red."
- **Added: `RealtimeVlmSession`, a model-free live loop.** It follows the reference realtime sampler: after each token it splices
  pending prompts and frames into the stream, idles on the silence token with a 20 ms poll, inserts the protocol's silence when a
  cycle brings both prompts and frames, drops the oldest frame from a full queue, flushes text on whole characters, and paces the
  token rate. A model plugs in through `IRealtimeVlmProtocol`, `IStreamingVlmDecoder` and `IStreamingFrameEncoder`;
  `MossVlStreamingDecoder` adapts the MOSS decode session. Control tokens other than silence (MOSS: `<|response|>`) are reported
  apart from the reply text.

## alpha.411

- **Added: video input for MOSS-VL-Realtime.** `hartsy text -m moss-vl-realtime --video clip.mp4 "…"` samples the clip with ffmpeg
  per the model's video settings (1 fps, up to 256 frames, `--video-fps`/`--video-max-frames` to change). `--frames-dir` takes a
  folder of PNG frames instead and needs no ffmpeg. The API takes `TextMessage.Video` or `TextMessage.VideoFrames`. The frames share
  one size (the reference's video smart-resize, now `SmartResize.Qwen2VlVideo`) and go into one timed `<|vision_start|>…<|vision_end|>`
  block. On Vulkan a five-frame clip of a red disc crossing the frame is described as "A red circle … moves from the left side of the
  frame to the right side". Other models refuse a request with video by name.
- **Changed: the MOSS-VL decode session appends.** `MossVlDecodeSession.Forward` adds a segment of text and images to a running
  stream. Positions continue from the last segment, each row sees every earlier image, and each image's vision keys and values are
  projected once into a growing `CrossKvCache`. A stream built in two segments gives the same logits as one forward (max diff 0 on
  Vulkan). This is the base for the realtime session. A cancelled segment leaves the session usable.
- **Fixed: MOSS-VL still images use the checkpoint's prompt layout.** The chat template renders an image as a bare `<|image_pad|>`;
  the engine had wrapped it in `<|vision_start|>`/`<|vision_end|>`. Asked whether two copies of one image are the same, the model
  now answers "Yes, they are the same."
- **Added: `IRealtimeVlmProtocol`** (prompt layouts and control tokens of a streaming VLM) with MOSS-VL's implementation, and a shared
  `VlmDecodeOps.DecodeLoop` (stop tokens, streaming deltas, cancellation) for VLM generators.

## alpha.410

- **Added: MOSS-VL-Realtime runs from `hartsy text` and the text API.** `hartsy text -m moss-vl-realtime -i photo.png "…"` (or
  `--model-path` to the GGUF or the checkpoint folder) loads the decoder and vision tower on one backend, preprocesses every
  image of the last user message, and streams the reply. Catalog id `moss-vl-realtime`: the community Q4_K GGUF (vision inside)
  plus the tokenizer and JSON configs from the official repo, all hash-pinned; variant `bf16` is the official checkpoint.
  A request without an image is refused by name. On Vulkan (RTX 3060) a synthetic red disc and blue square are named correctly at
  about 29 tok/s decode.
- **Added: a MOSS-VL GGUF needs no `config.json`.** `MossVlConfig.FromGguf` reads the `moss_vl.*` metadata and matches the
  checkpoint's config. The released GGUF embeds no tokenizer, so a GGUF without `tokenizer.json` beside it is refused, with the
  file and repo named.
- **Changed: `MossVlGenerator` streams.** A new overload reports each decoded piece and honours cancellation, and returns the token
  counts and whether the limit was hit.

## alpha.409

- **Added: shared VLM image preprocessing in Core (`HartsyInference.Core.Imaging`).** `SmartResize.Qwen2Vl` is an exact port of
  `transformers`' `smart_resize`. `SmartResize.ShareBudget` splits a batch pixel budget by area. `VisionPatchPreprocessor` turns
  8-bit RGB into merge-block patch rows for any patch, merge and temporal geometry. `ResampleOptions.PilBicubic` matches Hugging
  Face's fast Qwen-VL processors. `Resample` moved here from `HartsyInference.Vision.Codec`, so LLM and Diffusion code can use
  it. Qwen3-VL's processor now delegates its smart-resize and patchify to these types, with unchanged output.
- **Added: MOSS-VL reads raw pixels.** `MossVlImageProcessor` applies the checkpoint's `preprocessor_config.json`, including
  `multi_image_max_pixels` shared across the images of one request. Against `transformers` on four committed cases the grids
  are identical, and 0.2–0.3% of values differ, each by one 8-bit level. A synthetic red-disc and blue-square image run
  through the processor, the GGUF tower and the 48-layer decoder on Vulkan is described correctly.
- **Added: video frame sampling.** `VideoFrameSampling.Plan` and `FrameSize` implement the Qwen/MOSS video rule (fps, frame
  bounds, numpy `linspace` indices, a shared pixel budget). `VideoTimestampText.Seconds1` formats like Python's `f"{t:.1f}"`.
  `FfmpegFrameSource` keeps only the sampled frames while ffmpeg streams a file, and can replay it at its timestamps.
  `FfmpegProcessDecoder` gains `ProbeStreamAsync` (frame count) and `StreamFramesAsync`.

## alpha.408

- **Added: MOSS-VL loads in stored precision for the backend that runs it.** `MossVlTextDecoder.Open`/`OpenGguf` and
  `MossVlVisionTower.Open` take the backend (`MossVlLoadOptions.Backend`). BF16 projections stay BF16 on CUDA (Ampere or newer)
  and are cast once to F16 on Vulkan, which refuses by name any weight F16 cannot hold. GGUF quants stay packed where the backend
  has a kernel and widen to F16 elsewhere. CPU, and a load with no backend, keep the old F32 path. The rule lives in the shared
  `DenseWeightCasts`, so any model can use it.
- **Added: the MOSS-VL vision tower loads from the GGUF.** `MossVlVisionTower.OpenGguf` reads the `v.*`/`mm.*` blocks the MOSS-VL
  GGUF carries, with the shape from its `moss_vl.vision.*` metadata, so a GGUF user no longer needs the 22.7 GB safetensors
  checkpoint for vision. The converter pads the fused qkv (q and k per rotary half, 36 to 40 rows; v per head, 72 to 80);
  `UnpadQkv` restores the checkpoint layout. On CPU the GGUF tower matches the reference at 1.9e-6 relative.
- **Added: `GgufMetadata.GetInteger`/`GetIntegerArray`** read an integer stored as any GGUF integer type; converters differ.

## alpha.407

- **Added: cuBLAS auto-provisioning.** A machine with only the NVIDIA driver can now run the CUDA backend. When no cuBLAS is
  installed, the first CUDA backend construction, an explicit `cuda` device, or `auto` on a card the kernels support
  downloads NVIDIA's cuBLAS redist for the driver's CUDA version once (13.10.0.20 for CUDA 13, 12.9.2.10 for CUDA 12), checks
  its sha256 and unpacks it into `~/.cache/hartsyinference/cublas/cudaN/lib`. A cuBLAS built for a newer CUDA than the driver is
  never loaded. Probes such as `CudaContext.IsAvailable` stay download-free. Settings: `paths.cublasAutofetch` (default on),
  `paths.cublasDir`, `paths.cublasUrl` (a mirror URL or a local archive), `paths.cublasVersion`.
- **Changed: the cuDNN download shares the new provisioner.** It now logs progress, and on Linux it keeps one copy of each
  library and recreates the soname links instead of copying the file once per name.
- **Fixed: a CUDA request on a machine without cuBLAS said only that the device was not found.** The message now names the
  folders searched and the setting that enables the download.

## alpha.406

- **Added: CoLa3D scene decomposition.** `hartsy 3d <scene.obj|glb> -m cola3d --model-path <Models>` and `POST /v1/native/mesh`
  (model `cola3d`, `sceneMesh = {data, format}`) split a triangle scene into one mesh node per object and return one GLB. The
  chain is dual-grid voxelization, the shape VAE encoder, Utonia point features, the CoLa3D decomposer, then per-object shape VAE
  decoding and dual-grid meshing. The grid defaults to 256 and is capped at 1024 (`--grid`, dual-grid voxels per axis, a
  multiple of 16).
- **Added: OBJ and GLB scene readers.** `ObjReader` splits fields on any whitespace and warns once per record type it does not
  read. `GlbReader` places each primitive by its node transform, so objects positioned by their nodes come out in world space.
  It refuses malformed, sparse and buffer-less accessors with a domain error. `GlbWriter` writes several meshes into one scene.
- **Fixed: a CoLa3D run that is cancelled or fails releases every object latent it has not decoded yet.**

## alpha.405

- Kimi K3.1 Pro (`kimi_k31`): CPU reference for the KDA forget gate, the KDA recurrence and output, the latent MoE
  order, the routing rule, and attention residuals, with the SiTU activation shared with the GLU reference.
- Expert-parallel dispatch host reference (`ExpertParallelDispatch`): contiguous expert ownership, route planning,
  send counts, and a combine that matches a single-device evaluation.
- MXFP4 checkpoint branch in `HfQuantCheckpoint` for the `mxfp4-pack-quantized` routed-expert tensors.
