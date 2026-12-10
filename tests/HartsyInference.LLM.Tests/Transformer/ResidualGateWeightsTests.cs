using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Tests.Transformer;

/// <summary>The residual-gate resolver shared by Muse Spark and Ergo, against the formulas of both reference implementations.</summary>
public sealed class ResidualGateWeightsTests
{
    private static readonly float[] Gates = [-12f, -7.5f, -1f, 0f, 0.4f, 1f, 7.5f, 12f];

    private static Tensor T(float[] values)
    {
        Tensor t = new(new TensorShape(values.Length), DType.F32);
        values.CopyTo(t.AsSpan<float>());
        return t;
    }

    private static double Softplus(double x) => x > 30 ? x : Math.Log(1.0 + Math.Exp(x));

    [Fact]
    public void ErgoForm_MatchesModelingErgo_AtEveryGateIncludingTheTails()
    {
        using Tensor gate = T(Gates);

        (Tensor alpha, Tensor beta) = ResidualGateWeights.Resolve(gate, temperature: 1f, alphaSquaredFloor: 0f);
        using Tensor a = alpha;
        using Tensor b = beta;

        for (int i = 0; i < Gates.Length; i++)
        {
            double w = Gates[i];
            double branch = 1.0 / (1.0 + Math.Exp(-w));
            double residual = Math.Sqrt(1.0 + branch) * Math.Exp(-0.5 * Softplus(w));
            Assert.Equal(branch, b.AsReadOnlySpan<float>()[i], 6);
            Assert.Equal(residual, a.AsReadOnlySpan<float>()[i], 6);
        }
    }

    [Fact]
    public void MuseSparkForm_FloorsAlphaSquaredAtOneThousandth_WhereErgoDoesNot()
    {
        using Tensor gate = T([12f]);

        (Tensor museAlpha, Tensor museBeta) = ResidualGateWeights.Resolve(gate, 1f, 1e-3f);
        (Tensor ergoAlpha, Tensor ergoBeta) = ResidualGateWeights.Resolve(gate, 1f, 0f);
        using Tensor ma = museAlpha, mb = museBeta, ea = ergoAlpha, eb = ergoBeta;

        Assert.Equal(Math.Sqrt(1e-3), ma.AsReadOnlySpan<float>()[0], 6);
        Assert.True(ea.AsReadOnlySpan<float>()[0] < 0.01f, "Without the floor alpha keeps its tiny value.");
        Assert.Equal(mb.AsReadOnlySpan<float>()[0], eb.AsReadOnlySpan<float>()[0]);
    }

    [Fact]
    public void Temperature_DividesTheGateBeforeTheSigmoid()
    {
        using Tensor gate = T([1.5f]);

        (Tensor alpha, Tensor beta) = ResidualGateWeights.Resolve(gate, temperature: 0.3f, alphaSquaredFloor: 1e-3f);
        using Tensor a = alpha, b = beta;

        double x = 1.5f / 0.3f;
        double branch = 1.0 / (1.0 + Math.Exp(-x));
        Assert.Equal(branch, b.AsReadOnlySpan<float>()[0], 6);
        Assert.Equal(Math.Sqrt(Math.Max(1.0 / (1.0 + Math.Exp(x)) * (1.0 + branch), 1e-3)), a.AsReadOnlySpan<float>()[0], 6);
    }

    [Fact]
    public void ZeroGate_IsTheInitialMixOfBothReferences()
    {
        using Tensor gate = T([0f]);

        (Tensor alpha, Tensor beta) = ResidualGateWeights.Resolve(gate, 1f, 0f);
        using Tensor a = alpha, b = beta;

        Assert.Equal(0.5f, b.AsReadOnlySpan<float>()[0], 6);
        Assert.Equal(Math.Sqrt(0.5 * 1.5), a.AsReadOnlySpan<float>()[0], 6);
    }

    [Fact]
    public void InvalidArguments_AreRefused()
    {
        using Tensor gate = T([0f]);

        Assert.Throws<ArgumentOutOfRangeException>(() => ResidualGateWeights.Resolve(gate, 0f, 0f));
        Assert.Throws<ArgumentOutOfRangeException>(() => ResidualGateWeights.Resolve(gate, 1f, -1f));
    }
}
