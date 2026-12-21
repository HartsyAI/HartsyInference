using HartsyInference.Audio.Sampling;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>The per-frame input ids of Magenta RT 3 (upstream <c>MagentaRTSystemA2AMlxfn._build_mlxfn_args</c> plus the exported
/// graph's guidance binning): the style levels, the input-audio levels, the role, then the style, audio and role guidance
/// tokens.</summary>
/// <remarks>Text-to-music masks every input-audio level. Style levels at and above the kept count are masked too
/// (upstream's <c>style_rvq_levels</c>, 6 by default).</remarks>
public static class MagentaRtConditioning
{
    /// <summary>Style levels upstream keeps by default; the finer levels are masked.</summary>
    public const int DefaultStyleLevels = 6;

    /// <summary>Style guidance tokens: <c>-1 + 0.2 · bin</c>, 26 bins.</summary>
    public static GuidanceScaleBins StyleGuidance { get; } = new(-1.0, 0.2, 26, 6);

    /// <summary>Input-audio guidance tokens: <c>0 + 0.1 · bin</c>, 21 bins.</summary>
    public static GuidanceScaleBins AudioGuidance { get; } = new(0.0, 0.1, 21, 6);

    /// <summary>Role guidance tokens: <c>-1 + 0.2 · bin</c>, 26 bins.</summary>
    public static GuidanceScaleBins RoleGuidance { get; } = new(-1.0, 0.2, 26, 6);

    /// <summary>The roles, by id (upstream <c>ROLE_NAMES</c>).</summary>
    public static IReadOnlyList<string> RoleNames { get; } =
        ["bass", "drums", "other", "bass+drums", "bass+other", "drums+other", "bass+drums+other"];

    /// <summary>Writes one frame's <see cref="MagentaDepthformerConfig.InputChannels"/> input ids into <paramref name="ids"/>.</summary>
    /// <param name="config">The model's shape.</param>
    /// <param name="style">Style tokens in <c>[0, codebook)</c> (fewer than the style levels are padded masked), or null to mask
    /// every level; a negative token masks its level.</param>
    /// <param name="keptStyleLevels">Leading style levels kept; the rest are masked.</param>
    /// <param name="role">Role id (see <see cref="RoleNames"/>), or null to mask it.</param>
    /// <param name="guidance">The guidance scales.</param>
    /// <param name="ids">Receives the input ids.</param>
    public static void Build(MagentaDepthformerConfig config, IReadOnlyList<int>? style, int keptStyleLevels, int? role,
        MagentaRtGuidance guidance, Span<int> ids)
    {
        ArgumentNullException.ThrowIfNull(config);
        Validate(config);
        if (ids.Length != config.InputChannels)
            throw new ArgumentException($"A frame has {config.InputChannels} input ids; the span holds {ids.Length}.", nameof(ids));
        ArgumentOutOfRangeException.ThrowIfNegative(keptStyleLevels);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(keptStyleLevels, config.StyleLevels);
        int styleCodes = config.StyleVocab - config.ReservedTokens - 1;
        if (style is not null && style.Count > config.StyleLevels)
            throw new ArgumentException($"The style has {style.Count} tokens; the model reads {config.StyleLevels}.", nameof(style));
        for (int level = 0; level < config.StyleLevels; level++)
        {
            int token = style is not null && level < style.Count && level < keptStyleLevels ? style[level] : -1;
            if (token >= styleCodes)
                throw new ArgumentOutOfRangeException(nameof(style), token, $"Style level {level} has {styleCodes} codes.");
            ids[level] = config.DataInputId(token);
        }
        int audio = config.StyleLevels;
        for (int level = 0; level < config.AudioInputLevels; level++)
            ids[audio + level] = config.MaskedInputId;
        int roleChannel = config.AudioInputLevels;
        int roles = RoleCount(config);
        if (role is int r && (uint)r >= (uint)roles)
            throw new ArgumentOutOfRangeException(nameof(role), r, $"The model has {roles} roles.");
        int at = config.StyleLevels + roleChannel;
        ids[at] = config.DataInputId(role ?? -1);
        ids[at + 1] = StyleGuidance.Token(guidance.Style);
        ids[at + 2] = AudioGuidance.Token(guidance.Audio);
        ids[at + 3] = RoleGuidance.Token(guidance.Role);
    }

    /// <summary>Roles the model's role channel holds.</summary>
    public static int RoleCount(MagentaDepthformerConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        return config.RegularVocab[config.AudioInputLevels] - config.ReservedTokens - 1;
    }

    /// <summary>Checks that the model's channels are input audio, role and the three guidance channels in that order, each
    /// guidance channel as wide as its bins.</summary>
    public static void Validate(MagentaDepthformerConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        IReadOnlyList<int> vocab = config.RegularVocab;
        int guidance = config.AudioInputLevels + 1;
        if (vocab.Count != guidance + 3 || vocab[guidance] != StyleGuidance.Vocabulary
            || vocab[guidance + 1] != AudioGuidance.Vocabulary || vocab[guidance + 2] != RoleGuidance.Vocabulary)
            throw new ArgumentException("The model's regular channels are not input audio, role, then style, audio and role "
                + "guidance of " + StyleGuidance.Vocabulary + ", " + AudioGuidance.Vocabulary + " and " + RoleGuidance.Vocabulary
                + " ids.", nameof(config));
        if (RoleCount(config) < 1)
            throw new ArgumentException("The model's role channel holds no role.", nameof(config));
    }
}
