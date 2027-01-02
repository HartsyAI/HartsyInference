using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Physical layers, loop schedule and tensor dimensions of Inkling 2 Mini.</summary>
public sealed record Inkling2Config
{
    public const string Architecture = "inkling2_loop";

    public int HiddenSize { get; init; }
    public int NumHeads { get; init; }
    public int KvHeads { get; init; }
    public int HeadDim { get; init; }
    public int VocabSize { get; init; }
    public int PaddedVocabSize { get; init; }
    public int MaxContext { get; init; }
    public int ExpertCount { get; init; }
    public int ExpertsUsed { get; init; }
    public int ExpertSize { get; init; }
    public float GateCap { get; init; }
    public float UpCap { get; init; }
    public float RouteScale { get; init; }
    public float LogitCap { get; init; }
    public int CoreStart { get; init; }
    public int CoreEnd { get; init; }
    public int Passes { get; init; }
    public bool VariableLoops { get; init; }
    public int GateRank { get; init; }
    public int BlockSize { get; init; }
    public int ConvSize { get; init; }
    public int Window { get; init; }
    public bool[] Sliding { get; init; } = [];
    public int RelativeDim { get; init; }
    public int Extent { get; init; }
    public float QkClip { get; init; }
    public float RelativeClip { get; init; }
    public float Epsilon { get; init; }
    public int ScaleFloor { get; init; }
    public float ScaleAlpha { get; init; }

    internal int KvWidth => checked(KvHeads * HeadDim);
    internal int QueryWidth => checked(NumHeads * HeadDim);
    internal int Visits(int passes) => checked(Sliding.Length + (passes - 1) * (CoreEnd - CoreStart));

    /// <summary>Reads mainline GGUF metadata. Head counts may be scalars or one value per physical layer.</summary>
    public static Inkling2Config FromGguf(GgufMetadata metadata)
    {
        ArgumentNullException.ThrowIfNull(metadata);
        if (metadata.GetString("general.architecture") != Architecture)
            throw new NotSupportedException("Expected a mainline inkling2_loop GGUF.");
        const string prefix = Architecture + ".";
        int layers = metadata.GetInteger(prefix + "block_count");
        int Read(string name)
        {
            string key = prefix + name;
            if (metadata.GetIntegerArray(key) is not { } values) return metadata.GetInteger(key);
            if (values.Length != layers || values.Length == 0 || values.Any(x => x != values[0]))
                throw new NotSupportedException($"Inkling 2 requires uniform {key} across {layers} layers.");
            return values[0];
        }
        float Number(string name) => metadata.GetFloat32(prefix + name, float.NaN);
        Inkling2Config config = new()
        {
            HiddenSize = Read("embedding_length"), NumHeads = Read("attention.head_count"), KvHeads = Read("attention.head_count_kv"),
            HeadDim = Read("attention.key_length"), VocabSize = Read("vocab_size_unpadded"), PaddedVocabSize = Read("vocab_size"),
            MaxContext = Read("context_length"), ExpertCount = Read("expert_count"), ExpertsUsed = Read("expert_used_count"),
            ExpertSize = Read("expert_feed_forward_length"), GateCap = Number("activation.situ_beta"),
            UpCap = Number("activation.situ_linear_beta"), RouteScale = metadata.GetFloat32(prefix + "expert_weights_scale", 1f),
            LogitCap = metadata.GetFloat32(prefix + "final_logit_softcapping"), CoreStart = Read("loop.start"), CoreEnd = Read("loop.end"),
            Passes = Read("loop.count"), GateRank = Read("loop.gate_rank"), VariableLoops = metadata.GetBool(prefix + "loop.varying"),
            BlockSize = Read("attn_res.block_size"), ConvSize = Read("shortconv.l_cache"), Window = Read("attention.sliding_window"),
            Sliding = metadata.GetBoolArray(prefix + "attention.sliding_window_pattern") ?? [],
            RelativeDim = Read("attention.relative_length"), Extent = Read("attention.relative_extent"),
            QkClip = Number("attention.qk_clip"), RelativeClip = Number("attention.relative_clip"),
            Epsilon = Number("attention.layer_norm_rms_epsilon"), ScaleFloor = Read("attention.log_scale_floor"),
            ScaleAlpha = Number("attention.log_scale_alpha"),
        };
        if (config.Sliding.Length != layers || config.HeadDim != Read("attention.value_length") ||
            metadata.GetInteger(prefix + "attention.key_length_swa", config.HeadDim) != config.HeadDim ||
            metadata.GetInteger(prefix + "attention.value_length_swa", config.HeadDim) != config.HeadDim ||
            metadata.GetStringArray("tokenizer.ggml.tokens")?.Length != config.VocabSize)
            throw new InvalidDataException("Inkling 2 layer pattern, attention dimensions or unpadded vocabulary disagree with the header.");
        config.Validate();
        return config;
    }

    internal void Validate()
    {
        if (BlockSize <= 0 || CoreStart <= 0 || CoreStart >= CoreEnd || CoreEnd > Sliding.Length ||
            CoreStart % BlockSize != 0 || CoreEnd % BlockSize != 0 || GateRank < 1 || Passes < (VariableLoops ? 1 : 2) ||
            Visits(Passes) > 4096)
            throw new InvalidDataException("Invalid Inkling 2 loop schedule or block size.");
        if (VocabSize < 1 || PaddedVocabSize < VocabSize || HiddenSize < 1 || MaxContext < 1 || HeadDim < 1 ||
            KvHeads < 1 || NumHeads < 1 || NumHeads % KvHeads != 0 || Window < 1 || Extent < 1 || RelativeDim < 1 ||
            ConvSize is < 2 or > 64 || ScaleFloor < 1 || ExpertSize < 1 || ExpertsUsed < 1 || ExpertsUsed > ExpertCount)
            throw new InvalidDataException("Invalid Inkling 2 vocabulary, attention or expert dimensions.");
        foreach (float scale in new[] { QkClip, RelativeClip, Epsilon, GateCap, UpCap, RouteScale })
            if (!float.IsFinite(scale) || scale <= 0) throw new InvalidDataException("Invalid Inkling 2 clip, norm or routing scale.");
        if (!float.IsFinite(ScaleAlpha) || ScaleAlpha < 0 || !float.IsFinite(LogitCap) || LogitCap < 0)
            throw new InvalidDataException("Invalid Inkling 2 position scale or logit cap.");
    }

    internal int ResolveLoops(int requested)
    {
        if (requested == 0 || requested == Passes) return Passes;
        if (!VariableLoops)
            throw new ArgumentException($"This Inkling 2 checkpoint has a fixed {Passes}-pass core. Use the variable-loop release to change it.");
        if (requested < 1 || Visits(requested) > 4096) throw new ArgumentOutOfRangeException(nameof(requested));
        return requested;
    }
}
