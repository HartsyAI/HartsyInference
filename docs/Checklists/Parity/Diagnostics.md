# Model-specific diagnostics

Use [the relevant comparison](../PARITY_VERIFICATION.md) to identify the first divergent stage.
These checks explain prior failures. Current implementation details live in source.

## Shared boundaries

- Check array strides before comparing outputs. ArcFace and MeloTTS needed `np.ascontiguousarray`
  before both execution and export. Fortran-order NPY and a transposed view can produce false failures.
- Rank-2 causal masks broadcast across heads. `WhisperOps.ProjectLinear` expects rank 3.
  Check dtype before CPU linear kernels, host `float*` reads and fused CUDA bias inputs.
  BF16 affine data caused black Krea2 frames, bad Wan normalization and bad ERNIE VAE statistics.
- Root mmap handles for the full tensor lifetime. On CUDA keep the actual output object across
  reshape boundaries. A captured Flux preview freed a graph-owned activation on readback.
  Repeat generations when testing graph replay.
- Close a download before hashing it. Follow links for VRAM planning. A 33.29 GB MovieRoll
  checkpoint appeared to be 83 bytes on a 24 GB Vulkan card.
- For GGUF relabel rank-2 weights to PyTorch order before conversion (Flux.2, Qwen-Image).
  Test the more specific HunyuanImage keys before generic Flux heuristics.

## Audio

- Kyutai TTS cross-attention omits RoPE. Use interleaved self-attention, RMSNorm ε 1e-5,
  gating width 5632, `alpha` norms and scheduled slices of packed `in_proj_weight [33792,1024]`.
  Ignore warmup code -1 and demultiplex out1/out2 text tokens. DSM Mimi also ships composed conv weights.
- GPT-SoVITS HuBERT needs dim-2 positional weight norm, rank-4 GroupNorm and exact GELU.
  Recheck the reference when s1 logits disagree. Qwen3-TTS needs split-half RoPE and leading spaces.
- Piper/VITS needs zero-padded relative attention and `exp(-logs)`. MeloTTS duration prediction
  uses conv → ReLU → norm. Spark-TTS BiCodec uses factorized 8-D codes, channel-major FSQ [128,32],
  DAC kernels [16,11,8,4] and dim-0 transpose weight norm. Global/semantic bases are 151665/155761.
- F5-TTS masks filler before and after each ConvNeXt block, uses exact GELU there and tanh GELU
  in the FFN, scales time by 1000, anchors CFG on conditioned predictions and replaces reference audio last.
- FishSpeech uses fused QKV, interleaved RoPE and config-dependent codebook scaling. Check whether
  the fast path receives pre-norm slow hidden states. Dia flattens and transposes DenseGeneral weights,
  uses split-half RoPE and unit attention scale. Advance decoder KV length after append.
- MusicGen T5 v1.0 uses single-projection ReLU and scale 1. Decoder positions are cosine first.
  EnCodec uses reflect padding. Identify transpose convs by decoder structure rather than `weight_g` shape.
- HeartMuLa uses width 3072 for both networks, 3 decoder layers, 8 query / 4 KV heads, FFN 8192,
  interleaved Llama3 RoPE factor 32 and a fused audio embedding. Project the full decoder sequence.
  HeartCodec keeps SiLU [B,1,D] and mutates blocks in place.
- YuE stage 1 uses four KV heads, vocabulary 83968 and marker IDs 32001/32002/32013.
  Check SoundStream EMA-VQ keys before assuming DAC. RNNoise lag is 640 samples at 16 kHz,
  960 at 48 kHz. Vulkan grouped transpose conv weights are [C_in,C_out/groups,K].

## Images and video

- Anima uses exact GELU. SeedVR2 needs antialiased cubic a=−0.5 with F32 tap math. Inspect
  both final-layer `vid_only` branches. Dispose VAE intermediates promptly and match affine dtype.
- AutoencoderKL stride-2 encode uses right/bottom padding then a zero-padding convolution.
  Round trips can hide a shifted grid. Real-ESRGAN x2 reflects odd sides, except one-pixel sides.
- IP-Adapter order is down → up → mid. SDXL Plus uses 1280/20 heads.
  `image_proj.norm.weight` alone cannot identify Plus. FaceID LoRA alpha can be I64/I32.
- Check Lumina2 layout and tokenizer path explicitly. AuraFlow uses Pile-T5's own SentencePiece
  and attention scale 1. For Qwen-Image strip 34 ChatML prefix tokens and keep the real length.
  Continuous final norm takes scale before shift in Qwen-Image and Lens.
- Lens requires the full Harmony wrapper (2026-05-23, 97 tokens), o200k added tokens,
  split regex and byte remap. Compare IDs before removing the prefix. Mask batch padding.
- LTX-2.5 text KV modulators use timestep ×1000. Check precision through HunyuanImage
  and compare the first divergent layer before changing the schedule.

## World and 3D

- DIAMOND uses `upsamples[idx]` in decoder order. Oasis unpatchifies [py,px,c].
- TripoSR DINOv1 uses HF ViT keys, bicubic A=−0.75 and scale `src/(dst+0.1f)`.
  Triplane sampling uses zero padding and `align_corners=False`. Check the CUDA GroupNorm
  destination identity before transpose.

## Text

- Compare real Jinja renders including Qwen3 boolean identity tests, Qwen3.5 reverse slicing and
  chained filters. Check compile and render warnings when thinking flags give identical results.
- RWKV GGUF may store a template name as literal text. Compare different prompts.
  Check directory resolution versus the actual GGUF file and the VLM repetition penalty (1.1).
