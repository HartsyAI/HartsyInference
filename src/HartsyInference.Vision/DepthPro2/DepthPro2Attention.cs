using HartsyInference.Core.Configuration;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Vision.DepthPro2;

/// <summary>The attention precision Depth Pro 2's backbone and focal trunk run in, from <c>numerics.depthPro2Attention</c>.</summary>
internal static class DepthPro2Attention
{
    /// <summary>The knob's precision: <c>f32</c> (also unset), <c>f16</c> or <c>bf16</c>.</summary>
    /// <exception cref="ArgumentException">The knob holds anything else.</exception>
    internal static Dinov3AttentionPrecision FromKnob() => Parse(EngineKnobs.DepthPro2Attention.Value);

    /// <summary>Whether Depth Pro 2's GEMMs run exact F32 (the default); <c>numerics.depthPro2Tf32</c> lets the backend's TF32 default apply.</summary>
    internal static bool ExactGemms => !EngineKnobs.DepthPro2Tf32.Value;

    internal static Dinov3AttentionPrecision Parse(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        null or "" or "f32" => Dinov3AttentionPrecision.Exact,
        "f16" => Dinov3AttentionPrecision.F16,
        "bf16" => Dinov3AttentionPrecision.Bf16,
        _ => throw new ArgumentException($"numerics.depthPro2Attention must be f32, f16 or bf16; got '{value}'."),
    };
}
