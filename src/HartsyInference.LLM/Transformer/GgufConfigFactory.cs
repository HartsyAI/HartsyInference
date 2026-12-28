using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Transformer;

/// <summary>Builds a <see cref="TransformerConfig"/> from a loaded GGUF model's metadata + remapped weight dict: reads the llama.cpp architecture kv and infers the three Qwen variation axes structurally from the weights (QKV bias / per-head q-norm presence, tied vs separate lm_head). Covers the Qwen2/Qwen3/Llama family decoder LLMs that <see cref="GenericTransformer"/> runs; throws on missing required metadata.</summary>
public static class GgufConfigFactory
{
    /// <summary>Architectures whose top-k expert weights are not renormalized when the GGUF omits <c>expert_weights_norm</c>.</summary>
    private static readonly HashSet<string> NoTopKRenormByDefault = ["olmoe", "qwen2moe", "deepseek2"];

    /// <summary>The top-k renormalization default for an architecture whose GGUF omits <c>expert_weights_norm</c>.</summary>
    internal static bool DefaultNormTopK(string arch) => !NoTopKRenormByDefault.Contains(arch);

    /// <summary>The routed-expert activation of a GGUF MoE architecture. Placement planning reads it too, so both agree.</summary>
    public static ActivationKind MoeExpertActivation(string arch) => arch switch
    {
        "gemma4" => ActivationKind.GeluTanh,
        "minimax-m3" => ActivationKind.SwigluOai,
        _ => ActivationKind.Silu,
    };

    /// <summary>True for a GGUF architecture whose layers run more than once per token on <see cref="GenericTransformer"/> (<see cref="TransformerConfig.LoopCount"/>), whatever a file says.</summary>
    public static bool RunsLayersInLoops(string architecture) => architecture == "nanbeige";

    /// <summary>Derives a <see cref="TransformerConfig"/> from <paramref name="metadata"/> and the HF-remapped <paramref name="weights"/> (the dict returned by <c>GgufModelLoader.Load(...).Weights</c>).</summary>
    public static TransformerConfig FromGguf(GgufMetadata metadata, IReadOnlyDictionary<string, Tensor> weights, bool lowVramQuant = false)
    {
        string arch = metadata.GetString("general.architecture") ?? "";
        if (arch.Length == 0) throw new ArgumentException("GGUF metadata has no general.architecture.", nameof(metadata));

        int layers = RequireUInt(metadata, $"{arch}.block_count");
        // A checkpoint that runs its layers more than once per token (llama.cpp's nanbeige: num_loops 2) says so here; the count must reach the config so no path runs the stack once.
        int loopCount = metadata.GetInteger($"{arch}.num_loops", 1);
        // The architecture name says the layers loop, so a file that does not say how often is refused: reading it as a plain stack would run the layers once and write
        // garbage with no error (a conversion without the key, or from a converter older than llama.cpp's nanbeige support).
        if (RunsLayersInLoops(arch) && !metadata.ContainsKey($"{arch}.num_loops"))
            throw new InvalidDataException($"GGUF architecture '{arch}' runs its layers in loops, but the file has no {arch}.num_loops; reconvert it with a llama.cpp that supports {arch}, or use the Hugging Face checkpoint.");
        if (loopCount < 1) throw new InvalidDataException($"{arch}.num_loops is {loopCount}; it must be at least 1.");
        // Multi-Token-Prediction: DeepSeek-V3 / GLM-4-MoE / bailingmoe2 store nextn_predict_layers extra trailing
        // layers used only as speculative-draft heads. They are NOT part of the main decode path (running them as
        // normal decoder layers corrupts the output), so exclude them from the layer count. 0 for everything else.
        int nextn = (int)metadata.GetUInt32($"{arch}.nextn_predict_layers", 0u);
        int decoderLayers = layers - nextn;
        int hidden = RequireUInt(metadata, $"{arch}.embedding_length");
        int heads = RequireUInt(metadata, $"{arch}.attention.head_count");
        int kvHeads = (int)metadata.GetUInt32($"{arch}.attention.head_count_kv", (uint)heads);
        // Kolibri-1 is all-MoE: its converter emits only the expert FFN lengths, no dense feed_forward_length.
        int intermediate = arch == "kolibri1" && !metadata.ContainsKey($"{arch}.feed_forward_length")
            ? KolibriDenseFfnFallback(metadata, arch)
            : RequireUInt(metadata, $"{arch}.feed_forward_length");

        // head_dim: GGUF key_length when present, else hidden / heads (coupled).
        int headDim = (int)metadata.GetUInt32($"{arch}.attention.key_length", 0u);
        if (headDim == 0) headDim = hidden / heads;

        // Partial rotary: rope.dimension_count < head_dim (Phi-4-mini 96<128, StableLM). 0 → full rotary.
        int ropeDimCount = (int)metadata.GetUInt32($"{arch}.rope.dimension_count", 0u);
        int rotaryDim = ropeDimCount > 0 && ropeDimCount < headDim ? ropeDimCount : 0;

        int maxPos = (int)metadata.GetUInt32($"{arch}.context_length", 32_768u);
        float ropeTheta = metadata.GetFloat32($"{arch}.rope.freq_base", 1_000_000f);
        // RMSNorm models use layer_norm_rms_epsilon; the LayerNorm models (Cohere) use layer_norm_epsilon.
        float rmsEps = metadata.ContainsKey($"{arch}.attention.layer_norm_rms_epsilon")
            ? metadata.GetFloat32($"{arch}.attention.layer_norm_rms_epsilon")
            : metadata.GetFloat32($"{arch}.attention.layer_norm_epsilon", 1e-6f);
        if (rmsEps <= 0f) rmsEps = 1e-6f;   // some DeepSeek GGUFs store 0.0 → use a sane default

        // Vocab is the logit width: an untied head's rows, which can be fewer than the table's (mllama's table adds 8 image-token
        // rows). GGUF stores both as [hidden, vocab] (reverse of safetensors), so count elements to stay order-agnostic.
        if (!weights.TryGetValue("model.embed_tokens.weight", out Tensor? embed))
            throw new ArgumentException("GGUF weights missing model.embed_tokens.weight (cannot infer vocab).", nameof(weights));
        int vocab = (int)((weights.TryGetValue("lm_head.weight", out Tensor? head) ? head : embed).ElementCount / hidden);

        // Structural feature detection from the remapped layer-0 keys.
        bool attentionBias = weights.ContainsKey("model.layers.0.self_attn.q_proj.bias");
        bool qkNorm = weights.TryGetValue("model.layers.0.self_attn.q_norm.weight", out Tensor? qNormW);
        // Q/K norm width: head_dim (Qwen3 per-head) vs the full Q dim heads·head_dim (OLMoE whole-vector norm).
        // Gemma-4 is always per-head like Gemma-3 — skip the structural check, which assumes a single global
        // head_dim and would misfire on a layer-0 that happens to be local/SWA-width (256 vs the global 512).
        bool qkNormFull = qkNorm && qNormW!.ElementCount == (long)heads * headDim && arch != "gemma4";
        bool tied = !weights.ContainsKey("lm_head.weight");

        // Gemma family knobs. Most are architectural constants (GeGLU, (1+w) norm, embedding scale, sandwich
        // norm) plus a couple of values llama.cpp hardcodes rather than storing (Gemma-3 local RoPE base 10000,
        // sliding-window pattern 6). Gemma-2 adds attn/final logit soft-cap; Gemma-3 adds dual-RoPE + Q/K norm.
        bool isGemma = arch.StartsWith("gemma", StringComparison.Ordinal);
        bool isGemma2 = arch == "gemma2";
        bool isGemma3 = arch == "gemma3";
        // Gemma-4 (Apr 2026): Gemma-3n-lineage per-layer embeddings (PLE) on every variant, hybrid local/global
        // SWA (own key names, not gemma3's), constant (non-scaled) attention, a weightless V RMSNorm, an optional
        // per-layer learned output scale, and — only on the 26B-A4B MoE checkpoint — a routed-expert branch that
        // runs IN PARALLEL WITH (not instead of) the dense FFN, each with its own pre/post norm, summed together.
        // Ported directly from llama.cpp's src/models/gemma4.cpp (no local reference model existed to diff
        // against at implementation time — verify empirically against a real checkpoint before trusting output).
        bool isGemma4 = arch == "gemma4";
        bool isKolibri1 = arch == "kolibri1";
        // Muse Spark (Meta Muse Spark Open, llama.cpp muse-spark): sandwich norms with a weightless post-attention norm and an
        // input-scaled post-FFN norm, gated attention output, residual gates, NoPE full-attention layers, and a latent MoE.
        bool isMuseSpark = arch == "muse-spark";
        bool isMuseGlimmer = arch == "muse-glimmer";
        int perLayerEmbedDim = isGemma4 ? (int)metadata.GetUInt32($"{arch}.embedding_length_per_layer_input", 0u) : 0;
        // Gemma-4's mobile-oriented E2B/E4B variants (Gemma-3n lineage) skip computing K/V on their last N
        // layers entirely, reusing an earlier "donor" layer's cache slot instead (see TransformerConfig.KvDonorLayer
        // / llama.cpp's reuse callback in llama-model.cpp). 0 (absent, or on the 31B/26B-A4B variants) = every
        // layer owns its KV, unchanged from every other architecture.
        uint sharedKvLayers = isGemma4 ? metadata.GetUInt32($"{arch}.attention.shared_kv_layers", 0u) : 0u;
        int kvSharedFromLayer = sharedKvLayers > 0 ? decoderLayers - (int)sharedKvLayers : 0;
        if (isGemma4 && !weights.ContainsKey("model.layers.0.self_attn.v_proj.weight"))
            throw new NotSupportedException(
                "Gemma-4 checkpoint has no layer-0 v_proj weight (\"alternative attention\", V reusing K) — not implemented (this looks like an MTP draft/assistant checkpoint, not a base chat model).");
        // Gemma-4's local/SWA layers use a NARROWER head dimension than global layers (E2B: 256 vs 512) — not
        // just a different RoPE base. `headDim`/`rotaryDim` above (read from the generic, non-_swa keys) already
        // capture the GLOBAL-layer values correctly since gemma4 ships both under the same key names every other
        // arch uses; these are the local-layer counterparts.
        int headDimSwa = isGemma4 ? (int)metadata.GetUInt32($"{arch}.attention.key_length_swa", 0u) : 0;
        int ropeDimCountSwa = isGemma4 ? (int)metadata.GetUInt32($"{arch}.rope.dimension_count_swa", 0u) : 0;
        int rotaryDimSwa = ropeDimCountSwa > 0 && headDimSwa > 0 && ropeDimCountSwa < headDimSwa ? ropeDimCountSwa : 0;
        // GGUF stores this as a genuine per-layer bool array (is_swa[i] = true means LOCAL), not the broadcast
        // period every other sliding-window architecture here uses — read it directly rather than guessing a
        // period from a single scalar (a bool array silently misread as a scalar UINT32 defaults to 0, which
        // made every layer read back as "global" and corrupted per-layer head-dim sizing).
        bool[]? swaArray = isGemma4 || isKolibri1 || isMuseSpark || isMuseGlimmer || arch == "flint"
            ? metadata.GetBoolArray($"{arch}.attention.sliding_window_pattern") : null;
        if (isMuseGlimmer && swaArray is not null && swaArray.Length != decoderLayers)
            throw new InvalidDataException($"Muse Glimmer has {swaArray.Length} window settings for {decoderLayers} layers.");
        bool[]? globalLayers = swaArray is { Length: > 0 } ? new bool[decoderLayers] : null;
        if (globalLayers is not null)
            for (int i = 0; i < decoderLayers; i++) globalLayers[i] = !swaArray![i];   // is_swa=true -> local -> NOT global
        // GLM-4 (LLM_ARCH_GLM4, 0414 lineage): Gemma-style sandwich norm but RMSNorm + QKV biases + fused gate/up
        // FFN + partial RoPE + NORM (interleaved) rope. The fused gate/up is split in GgufLanguageModel.
        bool isGlm4 = arch == "glm4";
        bool sandwich = (isGemma || isGlm4 || isKolibri1 || isMuseSpark || isMuseGlimmer)
            && weights.ContainsKey("model.layers.0.post_feedforward_layernorm.weight");
        float embScale = isGemma ? (float)Math.Sqrt(hidden) : 1f;
        // Gemma-4 hardcodes attention scaling to 1.0 (no query_pre_attn_scalar) — forcing QueryPreAttnScalar=1
        // makes the existing AttnScale property (1/sqrt(QueryPreAttnScalar)) come out to the desired constant 1.
        float queryPreAttn = isGemma4 ? 1f : metadata.GetFloat32($"{arch}.attention.query_pre_attn_scalar", 0f);
        // Gemma-3's local (SWA) RoPE base is `rope.local_freq_base`; Gemma-4 renamed the key to `rope.freq_base_swa`.
        float localTheta = isGemma3 ? metadata.GetFloat32($"{arch}.rope.local_freq_base", 10_000f)
            : isGemma4 || isMuseSpark || isMuseGlimmer ? metadata.GetFloat32($"{arch}.rope.freq_base_swa", ropeTheta) : 0f;
        int swWindow = (int)metadata.GetUInt32($"{arch}.attention.sliding_window", 0u);
        // Sliding-window layer cadence. GPT-OSS alternates SWA every other layer (period 2); Gemma-3 = 5 local : 1
        // global (6); Gemma-2 alternates (2); Cohere2 = 3 local : 1 global (4). 0 = all-global. Gemma-4 always
        // ships this key explicitly (its hybrid design is central to the architecture) so no arch-specific default
        // is needed for it here.
        int swPattern = (int)metadata.GetUInt32($"{arch}.attention.sliding_window_pattern",
            isGemma3 ? 6u : isGemma2 ? 2u : isMuseGlimmer || arch == "cohere2" ? 4u : arch is "gpt-oss" or "gptoss" ? 2u : 0u);
        float attnCap = isGemma2 ? metadata.GetFloat32($"{arch}.attn_logit_softcapping", 0f) : 0f;
        float finalCap = isGemma2 || isGemma4 || isMuseSpark || isMuseGlimmer ? metadata.GetFloat32($"{arch}.final_logit_softcapping", 0f) : 0f;
        // Muse Spark's post-attention, post-FFN and per-expert norms use their own epsilon (1e-8 on the released checkpoint).
        float postNormEps = isMuseGlimmer ? 1e-8f : isMuseSpark ? metadata.GetFloat32($"{arch}.post_norm_epsilon", rmsEps) : 0f;

        // Granite: scalar multipliers (embedding/attention/residual/logit). Granite shares the llama tensor
        // dialect; these knobs are all no-ops (1/standard) for other archs.
        bool isGranite = arch.StartsWith("granite", StringComparison.Ordinal);
        bool isMinicpm = arch == "minicpm";
        bool isGraniteLike = isGranite || isMinicpm;
        float graniteEmbScale = isGraniteLike ? metadata.GetFloat32($"{arch}.embedding_scale", 1f) : embScale;
        float attnMultiplier = isGranite ? metadata.GetFloat32($"{arch}.attention.scale", 0f) : 0f;
        float residualMul = isGraniteLike ? metadata.GetFloat32($"{arch}.residual_scale", 1f) : 1f;

        // Cohere (Command-R / cohere2): LayerNorm + parallel residual + a logit MULTIPLIER (so divide by its
        // reciprocal). Granite's logit_scale is a divisor; Cohere's is a multiplier — hence the inverse here.
        bool isCohere = arch == "cohere2" || arch == "command-r";
        // StableLM uses LayerNorm (weight + bias) for all norms — including its optional per-head q/k norm — but a
        // standard *sequential* pre-norm residual (not Cohere's parallel residual). Partial rotary and QKV bias are
        // detected structurally above.
        bool isStablelm = arch == "stablelm";
        // OLMo-2: post-norm residual (attn/FFN read the raw residual, output normed before the add — no input or
        // pre-FFN norm), whole-vector q/k RMSNorm (auto-detected), SwiGLU, untied. Otherwise llama-dialect.
        bool isOlmo2 = arch == "olmo2";
        // GPT-2 lineage: LayerNorm (with bias) everywhere, learned absolute position embeddings (no RoPE),
        // non-gated GELU FFN with biases, biased attention (QKV + output). Fused QKV is split before this runs.
        bool isGpt2 = arch == "gpt2";
        // BLOOM: the GPT-2 dialect but with ALiBi (no positions) + a word-embedding LayerNorm (token_embd_norm).
        bool isBloom = arch == "bloom";
        // ALiBi slopes (max_alibi_bias, default 8 for BLOOM/MPT/Falcon-classic/Jais). 0 → no ALiBi.
        float alibiMaxBias = isBloom ? metadata.GetFloat32($"{arch}.attention.max_alibi_bias", 8f) : 0f;
        // Nemotron: LayerNorm (the GGUF bakes its LayerNorm1p +1 offset into the stored weight, like Gemma) +
        // non-gated squared-ReLU FFN + partial rotary (auto-detected). No projection biases.
        bool isNemotron = arch == "nemotron";
        // StarCoder2: LayerNorm (with bias) + RoPE + GQA + biased attention (QKV + output) + non-gated GELU FFN
        // with biases. Like GPT-2 but RoPE instead of absolute positions and separate (not fused) q/k/v.
        bool isStarcoder2 = arch == "starcoder2";
        // GPT-NeoX (Pythia / Dolly / RedPajama-INCITE / StableLM-base-alpha): LayerNorm (with bias) everywhere,
        // fused QKV (+bias) split [Q|K|V]-contiguous, attn-output + FFN biases, non-gated GELU FFN, NEOX rope
        // (split-half) with PARTIAL rotary (Pythia: 16/64), and optional parallel residual (attn+FFN both read the
        // raw residual through SEPARATE norms — distinct from Cohere's single-norm parallel residual).
        bool isGptneox = arch == "gptneox";
        bool gptneoxParallel = isGptneox && metadata.GetBool($"{arch}.use_parallel_residual", true);
        // MiniCPM: llama dialect (separate q/k/v, SwiGLU, RMSNorm, NORM rope) + Granite-style scalar multipliers
        // (embedding_scale=12, residual_scale, logit_scale as a divisor). isMinicpm/isGraniteLike declared above.

        // GPT-OSS: MoE decoder with learned per-head attention sinks (a logit in the softmax denominator that
        // carries no value). Sigmoid routing + the o200k tokenizer come from the existing MoE/tokenizer paths.
        bool isGptOss = arch is "gpt-oss" or "gptoss";

        // MiniMax-M3: the clamped alpha-SwiGLU in every FFN, sigmoid routing with a selection bias, and block-sparse attention selected by a small per-layer indexer.
        bool isMiniMaxM3 = arch == "minimax-m3";
        float swigluAlpha = isMiniMaxM3 ? metadata.GetFloat32($"{arch}.swiglu_alpha", 0f) : 0f;
        float swigluLimit = isMiniMaxM3 ? metadata.GetFloat32($"{arch}.swiglu_limit", 0f) : 0f;
        IndexerConfig? indexer = isMiniMaxM3
            ? new IndexerConfig
            {
                Heads = (int)metadata.GetUInt32($"{arch}.attention.indexer.head_count", 0u),
                KeyLength = (int)metadata.GetUInt32($"{arch}.attention.indexer.key_length", 0u),
                BlockSize = (int)metadata.GetUInt32($"{arch}.attention.indexer.block_size", 0u),
                TopKBlocks = (int)metadata.GetUInt32($"{arch}.attention.indexer.top_k_blocks", 0u),
                LocalBlocks = (int)metadata.GetUInt32($"{arch}.attention.indexer.local_blocks", 0u),
            }
            : null;
        if (isMiniMaxM3 && (swigluAlpha <= 0f || swigluLimit <= 0f))
        {
            throw new InvalidDataException($"minimax-m3 needs positive {arch}.swiglu_alpha and {arch}.swiglu_limit metadata.");
        }
        if (indexer is not null && (indexer.Heads <= 0 || indexer.KeyLength != headDim || indexer.BlockSize <= 0 || indexer.TopKBlocks <= 0 || heads % indexer.Heads != 0))
        {
            throw new NotSupportedException($"minimax-m3 needs attention.indexer keys with a key_length equal to the head dimension ({headDim}) and head_count dividing the {heads} attention heads.");
        }

        // mllama (Llama-3.2-Vision): some decoder layers are gated cross-attention (read vision features) instead
        // of causal self-attention. Detect them by tensor presence (robust to the Ollama-converter metadata
        // naming) — any layer carrying a cross_attn q-projection is a cross-attention layer.
        System.Collections.Immutable.ImmutableHashSet<int> crossAttnLayers =
            System.Collections.Immutable.ImmutableHashSet<int>.Empty;
        if (arch == "mllama")
        {
            System.Collections.Immutable.ImmutableHashSet<int>.Builder b = System.Collections.Immutable.ImmutableHashSet.CreateBuilder<int>();
            for (int i = 0; i < layers; i++)
                if (weights.ContainsKey($"model.layers.{i}.cross_attn.q_proj.weight")) b.Add(i);
            crossAttnLayers = b.ToImmutable();
        }
        float logitScale = isGraniteLike ? metadata.GetFloat32($"{arch}.logit_scale", 1f)
            : isCohere || isMuseSpark || isMuseGlimmer ? 1f / metadata.GetFloat32($"{arch}.logit_scale", 1f)
            : 1f;

        // DeepSeek-V2/V3 (deepseek2) Multi-head Latent Attention: head_dim (key_length) is the full qk dim
        // (nope + rope); the rope part is rope.dimension_count; value/output use value_length. q_lora_rank=0
        // means a direct query projection (V2-Lite).
        bool isDeepseek = arch == "deepseek2";
        MlaConfig? mla = null;
        if (isDeepseek)
        {
            int kvLora = (int)metadata.GetUInt32($"{arch}.attention.kv_lora_rank");
            int qkRope = (int)metadata.GetUInt32($"{arch}.rope.dimension_count");
            int qLora = (int)metadata.GetUInt32($"{arch}.attention.q_lora_rank", 0u);
            // DeepSeek-V2/V3 carry separate MLA head dims (key_length_mla=192 / value_length_mla=128) distinct
            // from the non-MLA key_length/value_length. Prefer the *_mla keys when present (llama.cpp uses
            // n_embd_head_k_mla / _v_mla for the MLA path), else fall back to the standard head dims.
            int qkHead = (int)metadata.GetUInt32($"{arch}.attention.key_length_mla", 0u);
            if (qkHead == 0) qkHead = headDim;
            int vDim = (int)metadata.GetUInt32($"{arch}.attention.value_length_mla", 0u);
            if (vDim == 0) vDim = (int)metadata.GetUInt32($"{arch}.attention.value_length");
            // DeepSeek YaRN folds mscale² into the attention score scale: kq_scale = mscale²/√qkHead,
            // mscale = 1 + yarn_log_multiplier·ln(factor). The cos/sin mscale is left neutral (attn_factor=1 in
            // BuildRopeScaling). 0 → GenericTransformer uses the plain 1/√qkHead.
            float mlaScale = 0f;
            if ((metadata.GetString($"{arch}.rope.scaling.type") ?? "").ToLowerInvariant() == "yarn")
            {
                double f = metadata.GetFloat32($"{arch}.rope.scaling.factor", 1f);
                double logMul = metadata.GetFloat32($"{arch}.rope.scaling.yarn_log_multiplier", 0f);
                if (f > 1.0 && logMul != 0.0)
                {
                    double mscale = 1.0 + logMul * Math.Log(f);
                    mlaScale = (float)(mscale * mscale / Math.Sqrt(qkHead));
                }
            }
            mla = new MlaConfig
            {
                KvLoraRank = kvLora, QLoraRank = qLora,
                QkNopeHeadDim = qkHead - qkRope, QkRopeHeadDim = qkRope, VHeadDim = vDim,
                AttnScale = mlaScale,
            };
        }
        float expertWeightsScale = isDeepseek || isMuseSpark || isMiniMaxM3 ? metadata.GetFloat32($"{arch}.expert_weights_scale", 1f) : 1f;

        // Mixture-of-Experts: the spine already implements the routed FFN; wire it from the GGUF expert metadata.
        // The stacked per-expert tensors are split downstream (GgufLanguageModel). Covers Mixtral / Qwen-MoE /
        // OLMoE (softmax routing, optional shared expert). DeepSeek's sigmoid+MLA routing is a later phase.
        int expertCount = (int)metadata.GetUInt32($"{arch}.expert_count", 0u);
        MoeConfig? moe = null;
        if (expertCount > 0)
        {
            int expertUsed = (int)metadata.GetUInt32($"{arch}.expert_used_count", 2u);
            // Routed-expert FFN width. Some GGUFs (e.g. older Qwen1.5-MoE imatrix quants) omit
            // expert_feed_forward_length; the dense feed_forward_length (the shared-expert size) is then WRONG for
            // the routed experts. The stacked expert tensor is authoritative: its ggml shape is [hidden, expert_ff,
            // E], so derive expert_ff from dim 1 of any layer's up_exps/gate_exps when present.
            int expertFfn = (int)metadata.GetUInt32($"{arch}.expert_feed_forward_length", (uint)intermediate);
            for (int li = 0; li < layers; li++)
            {
                if (weights.TryGetValue($"model.layers.{li}.mlp.up_exps.weight", out Tensor? upx)
                    || weights.TryGetValue($"model.layers.{li}.mlp.gate_exps.weight", out upx))
                {
                    if (upx.Shape.Rank == 3) expertFfn = (int)upx.Shape[1];
                    break;
                }
            }
            // Shared-expert size: explicit key, else (DeepSeek) expert_shared_count fused experts of expertFfn each.
            int sharedFfn = (int)metadata.GetUInt32($"{arch}.expert_shared_feed_forward_length", 0u);
            if (sharedFfn == 0)
                sharedFfn = (int)metadata.GetUInt32($"{arch}.expert_shared_count", 0u) * expertFfn;
            // expert_gating_func: 1 = softmax, 2 = sigmoid, 5 = Kolibri's biased-logit selection with
            // unbiased sigmoid routing weights.
            uint expertGating = metadata.GetUInt32($"{arch}.expert_gating_func", 1u);
            MoeScoring scoring = expertGating switch
            {
                2u => MoeScoring.Sigmoid,
                5u => MoeScoring.SigmoidLogitAdd,
                _ => MoeScoring.Softmax,
            };
            int firstDense = (int)metadata.GetUInt32($"{arch}.leading_dense_block_count", 0u);
            // DeepSeek-V3 / Kimi-K2 node-limited routing: experts partitioned into expert_group_count groups, the
            // top expert_group_used_count groups eligible per token. 0 = flat top-k (V2-Lite, Mixtral, Qwen-MoE).
            int groupCount = (int)metadata.GetUInt32($"{arch}.expert_group_count", 0u);
            int groupUsed = (int)metadata.GetUInt32($"{arch}.expert_group_used_count", 0u);
            // Top-k weight renormalization (llama.cpp's per-arch `norm_w` passed to build_moe_ffn): Mixtral
            // (llama arch) and Qwen3-MoE renormalize the selected experts' weights to sum to 1; OLMoE and
            // *Qwen2-MoE* do NOT (qwen2moe is build_moe_ffn(..., false) upstream). Honor an explicit GGUF flag
            // when present, else default per arch. DeepSeek-V2 (V2-Lite: norm_topk_prob=false) omits the key, and
            // llama.cpp then reads false; DeepSeek-V3 writes it true. So an absent key on deepseek2 means no renorm.
            bool hasNormKey = metadata.ContainsKey($"{arch}.expert_weights_norm");
            bool normTopK = hasNormKey ? metadata.GetBool($"{arch}.expert_weights_norm") : DefaultNormTopK(arch);
            // Info, not Warning: V2-Lite is a valid checkpoint that omits the key, so a warning would fire on every load.
            if (arch == "deepseek2" && !hasNormKey)
                HartsyInference.Core.Logging.Logs.Info("[GgufConfigFactory] deepseek2 GGUF has no expert_weights_norm: top-k expert weights are not renormalized (the V2-Lite default). A DeepSeek-V3 GGUF should write the key.");
            moe = new MoeConfig
            {
                NumExperts = expertCount,
                NumExpertsPerTok = expertUsed,
                MoeIntermediateSize = expertFfn,
                SharedExpertIntermediateSize = sharedFfn,
                Scoring = scoring,
                NormTopKProb = normTopK,
                FirstDenseLayers = firstDense,
                ExpertGroupCount = groupCount,
                ExpertGroupUsedCount = groupUsed,
                // DeepSeek's routed_scaling_factor is GGUF's expert_weights_scale (applied to the routed weights).
                // llama.cpp scales the routed-expert weights unconditionally (not only under group routing), so
                // honor the scale whenever it is set — dots1 / bailingmoe / deepseek-v1 scale without grouping.
                RoutedScalingFactor = expertWeightsScale,
                // Gemma-4's MoE branch uses GeGLU (tanh-GELU), matching its dense FFN; every other MoE arch here
                // (Mixtral/Qwen-MoE/OLMoE/DeepSeek) uses SwiGLU (the record default).
                Activation = MoeExpertActivation(arch),
                SwigluAlpha = swigluAlpha,
                SwigluLimit = swigluLimit,
                // Muse Spark runs its experts in a narrower latent space entered through ffn_latent_down/ffn_pre_exp_norm.
                LatentSize = (int)metadata.GetUInt32($"{arch}.moe_latent_size", 0u),
                LatentNormEps = rmsEps,
                // Read from the first sparse layer: leading dense layers carry no expert norm.
                ExpertOutputNorm = weights.ContainsKey($"model.layers.{firstDense}.mlp.post_expert_norm.weight") ? ExpertOutputNorm.ScaleThenRms : ExpertOutputNorm.None,
                PostExpertNormEps = postNormEps > 0f ? postNormEps : rmsEps,
            };
        }

        return new TransformerConfig
        {
            HiddenSize = hidden,
            NumLayers = decoderLayers,
            LoopCount = loopCount,
            SkipLoopFinalNorm = loopCount > 1 && metadata.GetBool($"{arch}.skip_loop_final_norm"),
            NumHeads = heads,
            NumKvHeads = kvHeads,
            HeadDim = headDim,
            // MLA ropes only its decoupled rope-part itself, so the standard partial-rotary path is off for it.
            RotaryDim = isDeepseek ? 0 : rotaryDim,
            Mla = mla,
            ExpertWeightsScale = expertWeightsScale,
            IntermediateSize = intermediate,
            VocabSize = vocab,
            MaxPositionEmbeddings = maxPos,
            RopeTheta = ropeTheta,
            RmsNormEps = rmsEps,
            AttentionBias = attentionBias,
            QkNorm = qkNorm,
            QkNormFullDim = qkNormFull,
            TieWordEmbeddings = tied,
            // RoPE pairing depends on how llama.cpp's converter laid out the Q/K weights for this arch:
            //   - llama family (incl. Mistral): convert_hf_to_gguf.py PERMUTES wq/wk so that ggml NORM rope
            //     (interleaved adjacent pairs 2i,2i+1) reproduces HF rotate_half → we must apply Interleaved.
            //   - qwen2/qwen3: no permute, ggml uses NEOX rope (split-half pairs i,i+half) → SplitHalf.
            // Using the wrong pairing leaves attention rotating mismatched dimensions → coherent-looking garbage.
            Rope = arch is "llama" or "nanbeige" or "cohere2" or "command-r" or "mllama" or "internlm2" or "minicpm" or "glm4" or "granite" or "granitemoe"
                or "muse-spark" or "muse-glimmer" ? RopeStyle.Interleaved : RopeStyle.SplitHalf,
            RopeScaling = BuildRopeScaling(metadata, arch, weights, headDim),
            LowVramQuant = lowVramQuant,
            // Activation: Gemma/GPT-2/BLOOM = tanh-approx GELU; Nemotron = squared ReLU; everything else SwiGLU SiLU.
            Activation = isNemotron ? ActivationKind.ReluSquared
                : isMiniMaxM3 ? ActivationKind.SwigluOai
                : isGemma || isGpt2 || isBloom || isStarcoder2 || isGptneox ? ActivationKind.GeluTanh : ActivationKind.Silu,
            SandwichNorm = sandwich,
            // llama.cpp's GGUF converter already bakes Gemma's (1+w) offset into the stored norm weights, so the
            // GGUF path uses them directly. RmsNormAddOne is only for loading raw (centered) HF safetensors.
            RmsNormAddOne = false,
            EmbeddingScale = graniteEmbScale,
            QueryPreAttnScalar = queryPreAttn,
            AttentionMultiplier = attnMultiplier,
            ResidualMultiplier = residualMul,
            LogitScale = logitScale,
            UseLayerNorm = isCohere || isStablelm || isGpt2 || isBloom || isNemotron || isStarcoder2 || isGptneox,
            NormPlacement = isOlmo2 ? NormPlacement.PostNorm : NormPlacement.PreNorm,
            GatedFfn = !(isGpt2 || isBloom || isNemotron || isStarcoder2 || isGptneox),
            FfnBias = isGpt2 || isBloom || isStarcoder2 || isGptneox,
            AbsolutePositionEmbeddings = isGpt2,
            EmbeddingLayerNorm = isBloom,
            AlibiMaxBias = alibiMaxBias,
            AlibiSlopes = alibiMaxBias > 0f ? TransformerConfig.ComputeAlibiSlopes(heads, alibiMaxBias) : System.Array.Empty<float>(),
            ParallelResidual = isCohere || gptneoxParallel,
            // cohere2 = sliding-window+RoPE on 3 of every 4 layers, full-attention+NoPE on the 4th.
            NoRopeOnGlobalLayers = arch is "cohere2" or "kolibri1" or "muse-spark" or "muse-glimmer" or "flint",
            RopeLocalTheta = localTheta,
            Architecture = arch,
            SlidingWindow = swWindow,
            SlidingWindowPattern = swPattern,
            AttnLogitSoftcap = attnCap,
            FinalLogitSoftcap = finalCap,
            AttnSink = isGptOss || arch == "flint",
            SwigluAlpha = swigluAlpha,
            SwigluLimit = swigluLimit,
            Indexer = indexer,
            CrossAttnLayers = crossAttnLayers,
            Moe = moe,
            VNorm = isGemma4,
            PerLayerEmbeddingDim = perLayerEmbedDim,
            ParallelDenseMoeBranch = isGemma4,
            KvSharedFromLayer = kvSharedFromLayer,
            HeadDimSwa = headDimSwa,
            RotaryDimSwa = rotaryDimSwa,
            GlobalLayers = globalLayers,
            EmbeddingRmsNorm = isMuseSpark || isMuseGlimmer,
            AttnHeadOutputNorm = isMuseSpark,
            AttnOutputGate = (isMuseSpark || isMuseGlimmer) && weights.ContainsKey("model.layers.0.self_attn.gate_proj.weight"),
            PostAttnNormWeightless = isMuseSpark,
            PostFfnNormScalesInput = isMuseSpark,
            PostNormEps = postNormEps,
            ResidualGates = isMuseSpark && weights.ContainsKey("model.layers.0.post_attention_residual_gate.alpha"),
        };
    }

    /// <summary>RoPE scaling from GGUF: the precomputed <c>rope_freqs.weight</c> per-frequency multiplier when present (llama.cpp bakes Llama-3 scaling there), else the <c>{arch}.rope.scaling.*</c> metadata (yarn/linear); returns <see cref="RopeScaling.None"/> for standard RoPE (Qwen/Mistral).</summary>
    private static unsafe RopeScaling BuildRopeScaling(GgufMetadata metadata, string arch,
        IReadOnlyDictionary<string, Tensor> weights, int headDim)
    {
        if (weights.TryGetValue("model.rope_freqs.weight", out Tensor? rf))
        {
            Tensor f32 = rf.DType == DType.F32 ? rf : rf.CastTo(DType.F32);
            int n = Math.Min(headDim / 2, (int)f32.ElementCount);
            float[] factors = new float[n];
            float* p = (float*)f32.DataPointer;
            for (int i = 0; i < n; i++) factors[i] = p[i];
            return new RopeScaling { Type = RopeScalingType.Llama3, InvFreqFactors = factors };
        }

        // Phi-3 LongRope: per-dimension short/long factor tables (the rope_factors_short/long tensors) plus the
        // pre-extension context length and an explicit attention factor (mscale). Short table is used at
        // seqLen ≤ original context, long table above it.
        if (weights.TryGetValue("model.rope_factors_long.weight", out Tensor? rfl)
            && weights.TryGetValue("model.rope_factors_short.weight", out Tensor? rfs))
        {
            double[] longF = ReadF32Factors(rfl, headDim / 2);
            double[] shortF = ReadF32Factors(rfs, headDim / 2);
            double origCtxLr = metadata.GetUInt32($"{arch}.rope.scaling.original_context_length", 4096u);
            double attnLr = metadata.ContainsKey($"{arch}.rope.scaling.attn_factor")
                ? metadata.GetFloat32($"{arch}.rope.scaling.attn_factor") : double.NaN;
            return new RopeScaling
            {
                Type = RopeScalingType.LongRope, ShortFactor = shortF, LongFactor = longF,
                OriginalContextLength = origCtxLr, AttentionFactor = attnLr,
            };
        }

        string type = (metadata.GetString($"{arch}.rope.scaling.type") ?? "").ToLowerInvariant();
        if (type.Length == 0 || type == "none") return RopeScaling.None;

        double factor = metadata.GetFloat32($"{arch}.rope.scaling.factor", 1f);
        double origCtx = metadata.GetUInt32($"{arch}.rope.scaling.original_context_length", 0u);
        double attn = metadata.ContainsKey($"{arch}.rope.scaling.attn_factor")
            ? metadata.GetFloat32($"{arch}.rope.scaling.attn_factor") : double.NaN;
        // YaRN NTK-by-parts boundaries + DeepSeek's mscale_all_dim — honor GGUF overrides (else the record
        // defaults 32 / 1 / 0). DeepSeek folds the mscale into the attention score scale (see the deepseek2
        // branch in FromGguf), so here we leave the cos/sin mscale neutral (attn_factor = 1) for it.
        double betaFast = metadata.GetFloat32($"{arch}.rope.scaling.yarn_beta_fast", 32f);
        double betaSlow = metadata.GetFloat32($"{arch}.rope.scaling.yarn_beta_slow", 1f);
        bool isDeepseek = arch == "deepseek2";
        return type switch
        {
            "linear" => new RopeScaling { Type = RopeScalingType.Linear, Factor = factor },
            "yarn" => new RopeScaling
            {
                Type = RopeScalingType.Yarn, Factor = factor, OriginalContextLength = origCtx,
                BetaFast = betaFast, BetaSlow = betaSlow,
                AttentionFactor = isDeepseek ? 1.0 : attn,
                TruncateYarnCorrectionRange = isDeepseek,
            },
            _ => RopeScaling.None,
        };
    }

    /// <summary>Reads up to <paramref name="count"/> F32 values from a (possibly half/quantized) rope-factor tensor.</summary>
    private static unsafe double[] ReadF32Factors(Tensor t, int count)
    {
        Tensor f32 = t.DType == DType.F32 ? t : t.CastTo(DType.F32);
        int n = Math.Min(count, (int)f32.ElementCount);
        double[] factors = new double[n];
        float* p = (float*)f32.DataPointer;
        for (int i = 0; i < n; i++) factors[i] = p[i];
        return factors;
    }

    private static int KolibriDenseFfnFallback(GgufMetadata metadata, string arch)
    {
        foreach (string key in new[] { $"{arch}.expert_feed_forward_length", $"{arch}.expert_shared_feed_forward_length" })
            if (metadata.ContainsKey(key)) return (int)metadata.GetUInt32(key);
        throw new ArgumentException(
            $"GGUF metadata has neither '{arch}.feed_forward_length' nor an expert FFN length for Kolibri-1.", nameof(metadata));
    }

    private static int RequireUInt(GgufMetadata metadata, string key)
    {
        if (!metadata.ContainsKey(key))
            throw new ArgumentException($"GGUF metadata missing required key '{key}'.", nameof(metadata));
        return (int)metadata.GetUInt32(key);
    }
}
