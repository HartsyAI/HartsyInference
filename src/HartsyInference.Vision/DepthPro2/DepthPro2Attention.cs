using HartsyInference.Core.Configuration;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Vision.DepthPro2;

/// <summary>The attention precision Depth Pro 2's backbone and focal trunk run in, from <c>numerics.depthPro2Attention</c>: F16 unless the knob says <c>f32</c> (a decision of
/// 2026-12-03, replacing the exact F32 default of 2026-11-26: on the RTX 3060 it takes S from 175 to 129 ms and B from 316 to about 240 ms at a median metric-depth error of
/// 0.01 to 0.04%, p95 0.08 to 0.24%, a single pixel up to 2 to 6%, against an exact arm that equals the official Python to 0.01%). Backends without a fused 16-bit attention
/// row (the CPU, and Vulkan) run it in F32 whatever the setting.</summary>
internal static class DepthPro2Attention
{
    /// <summary>The knob's precision: <c>f16</c> (also unset), <c>f32</c> (exact) or <c>bf16</c>.</summary>
    /// <exception cref="ArgumentException">The knob holds anything else.</exception>
    internal static Dinov3AttentionPrecision FromKnob() => Parse(EngineKnobs.DepthPro2Attention.Value);

    /// <summary>Whether Depth Pro 2's GEMMs run exact F32 (the default); <c>numerics.depthPro2Tf32</c> lets the backend's TF32 default apply.</summary>
    internal static bool ExactGemms => !EngineKnobs.DepthPro2Tf32.Value;

    internal static Dinov3AttentionPrecision Parse(string? value) => value?.Trim().ToLowerInvariant() switch
    {
        "f32" => Dinov3AttentionPrecision.Exact,
        null or "" or "f16" => Dinov3AttentionPrecision.F16,
        "bf16" => Dinov3AttentionPrecision.Bf16,
        _ => throw new ArgumentException($"numerics.depthPro2Attention must be f32, f16 or bf16; got '{value}'."),
    };
}
