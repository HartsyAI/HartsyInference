using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Music;

/// <summary>The tensors of the loop boundary of ACE Music V1 Flash. The release stores the two per-channel vectors as <c>dt_bias</c> and <c>log_a</c> and makes the initial state
/// from a fixed seed; the ComfyUI file stores all four as the model uses them.</summary>
/// <remarks>The formulas are those of github.com/ACE-Music/ACE-Music-V1-Flash at commit 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).
/// </remarks>
/// <param name="Projection"><c>[hidden, hidden]</c>.</param>
/// <param name="Scale"><c>[hidden]</c>.</param>
/// <param name="Decay"><c>[hidden]</c>.</param>
/// <param name="InitialState"><c>[positions, hidden]</c>.</param>
public sealed record AceFlashLoopWeights(Tensor Projection, Tensor Scale, Tensor Decay, Tensor InitialState)
{
    /// <summary>The boundary as the ComfyUI file holds it, under the language model's prefix.</summary>
    public static AceFlashLoopWeights FromComfy(IReadOnlyDictionary<string, Tensor> weights, string prefix = "text_encoders.lm")
    {
        ArgumentNullException.ThrowIfNull(weights);
        Tensor Get(string name) => weights.TryGetValue($"{prefix}.{name}", out Tensor? t) ? t : throw new KeyNotFoundException($"The ACE Music V1 Flash checkpoint has no tensor '{prefix}.{name}'.");
        return new AceFlashLoopWeights(Get("projection.weight"), Get("scale"), Get("decay"), Get("initial_state.weight"));
    }

    /// <summary>The boundary from the release's <c>loop/weights.safetensors</c>: <c>scale = softplus(dt_bias)</c> and <c>decay = exp(-scale * exp(log_a))</c>, rounded to BF16 as
    /// upstream rounds them. The caller owns <see cref="Scale"/> and <see cref="Decay"/>.</summary>
    public static AceFlashLoopWeights FromRelease(IReadOnlyDictionary<string, Tensor> loop, Tensor initialState)
    {
        ArgumentNullException.ThrowIfNull(loop);
        ArgumentNullException.ThrowIfNull(initialState);
        Tensor Get(string name) => loop.TryGetValue(name, out Tensor? t) ? t : throw new KeyNotFoundException($"The ACE Music V1 Flash loop weights have no tensor '{name}'.");
        using Tensor step = Get("dt_bias").CastTo(DType.F32), rate = Get("log_a").CastTo(DType.F32);
        ReadOnlySpan<float> bias = step.AsReadOnlySpan<float>(), logA = rate.AsReadOnlySpan<float>();
        using Tensor scale = new(step.Shape, DType.F32), decay = new(step.Shape, DType.F32);
        Span<float> s = scale.AsSpan<float>(), d = decay.AsSpan<float>();
        for (int i = 0; i < s.Length; i++)
        {
            s[i] = MathF.Log(1f + MathF.Exp(bias[i]));
            d[i] = MathF.Exp(-s[i] * MathF.Exp(logA[i]));
        }
        return new AceFlashLoopWeights(Get("projection.weight"), scale.CastTo(DType.BF16), decay.CastTo(DType.BF16), initialState);
    }
}
