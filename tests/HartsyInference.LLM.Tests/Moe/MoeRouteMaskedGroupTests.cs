using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Backends.Routing;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Tests.Moe;

/// <summary>The backend's grouped <c>MoeRoute</c> on the CPU: dropped groups take <see cref="MoeRouteArgs.MaskedGroupValue"/>, whose default is minus
/// infinity (HF <c>masked_fill(-inf)</c>, DeepSeek-V3 and BailingMoeV2). A dropped expert must not beat an eligible one whose selection score is negative.</summary>
[Trait("Category", "Routing")]
public sealed class MoeRouteMaskedGroupTests
{
    private const int E = 8, K = 2, Groups = 4, Kept = 2, T = 3;

    [Fact]
    public void TheDefaultMaskedGroupValueIsMinusInfinity()
    {
        MoeRouteArgs args = new(E, K, MoeRouteScoring.Sigmoid, GroupCount: Groups, GroupsKept: Kept);
        Assert.Equal(float.NegativeInfinity, args.MaskedGroupValue);
    }

    [Fact]
    public void DroppedGroupsNeverWinOverNegativeEligibleScores()
    {
        // Every selection score is sigmoid(logit) - 2, so each eligible expert scores below -1. A dropped group masked with 0 scores 0 and would win.
        float[] logits = [-1.0f, 0.5f, 0.2f, -0.7f, 1.1f, -0.3f, 0.9f, -1.5f,
                          0.0f, 0.4f, -0.2f, 0.8f, -0.9f, 0.6f, 0.1f, -0.4f,
                          1.4f, -1.2f, 0.3f, 0.7f, -0.6f, 0.05f, -0.8f, 1.0f];
        float[] bias = Enumerable.Repeat(-2f, E).ToArray();

        (int[] picks, float[] weights) = Route(logits, bias, new MoeRouteArgs(E, K, MoeRouteScoring.Sigmoid, GroupCount: Groups, GroupsKept: Kept, Renormalize: true,
            RenormEpsilon: 1e-20f));

        for (int t = 0; t < T; t++)
        {
            float[] want = Reference(logits[(t * E)..((t + 1) * E)], bias, out HashSet<int> keptExperts, out int[] wantPicks);
            Assert.Equal(wantPicks.OrderBy(static x => x), picks[(t * K)..((t + 1) * K)].OrderBy(static x => x));
            foreach (int e in picks[(t * K)..((t + 1) * K)]) Assert.Contains(e, keptExperts);
            for (int kk = 0; kk < K; kk++)
                Assert.True(MathF.Abs(want[picks[t * K + kk]] - weights[t * K + kk]) <= 1e-5f, $"token {t}, weight {kk} differs from the reference");
        }
    }

    [Fact]
    public void AMaskOfZeroWouldLetADroppedExpertWin()
    {
        // The same inputs with the old DeepSeek mask of 0 pick an expert from a dropped group: the regression above is not vacuous.
        float[] logits = [-1.0f, 0.5f, 0.2f, -0.7f, 1.1f, -0.3f, 0.9f, -1.5f,
                          0.0f, 0.4f, -0.2f, 0.8f, -0.9f, 0.6f, 0.1f, -0.4f,
                          1.4f, -1.2f, 0.3f, 0.7f, -0.6f, 0.05f, -0.8f, 1.0f];
        float[] bias = Enumerable.Repeat(-2f, E).ToArray();

        (int[] picks, _) = Route(logits, bias, new MoeRouteArgs(E, K, MoeRouteScoring.Sigmoid, GroupCount: Groups, GroupsKept: Kept, MaskedGroupValue: 0f,
            Renormalize: true, RenormEpsilon: 1e-20f));

        bool droppedWon = false;
        for (int t = 0; t < T; t++)
        {
            Reference(logits[(t * E)..((t + 1) * E)], bias, out HashSet<int> keptExperts, out _);
            droppedWon |= picks[(t * K)..((t + 1) * K)].Any(e => !keptExperts.Contains(e));
        }
        Assert.True(droppedWon, "with mask 0 no dropped expert was picked, so the regression does not separate the two masks");
    }

    /// <summary>Runs the CPU backend's grouped route over <c>T</c> rows of <c>E</c> logits with a shared selection bias.</summary>
    private static (int[] Picks, float[] Weights) Route(float[] logits, float[] bias, MoeRouteArgs args)
    {
        using CpuBackend backend = new();
        using Tensor l = new(new TensorShape(T, E), DType.F32);
        using Tensor b = new(new TensorShape(E), DType.F32);
        using Tensor idx = new(new TensorShape(T, K), DType.I32);
        using Tensor w = new(new TensorShape(T, K), DType.F32);
        logits.CopyTo(l.AsSpan<float>());
        bias.CopyTo(b.AsSpan<float>());
        backend.MoeRoute(idx, w, l, args, b);
        return (idx.AsReadOnlySpan<int>().ToArray(), w.AsReadOnlySpan<float>().ToArray());
    }

    /// <summary>Double-precision transcription of HF <c>group_limited_topk</c> for one row: the selection scores (sigmoid plus bias), the kept groups by their
    /// top-2 sums, the kept experts, and the top-<see cref="K"/> picks. Returns each expert's routing weight (renormalised, unscaled).</summary>
    private static float[] Reference(float[] logits, float[] bias, out HashSet<int> keptExperts, out int[] picks)
    {
        int per = E / Groups;
        double[] sig = Enumerable.Range(0, E).Select(i => 1.0 / (1.0 + Math.Exp(-logits[i]))).ToArray();
        double[] sel = Enumerable.Range(0, E).Select(i => sig[i] + bias[i]).ToArray();
        double[] groupScore = Enumerable.Range(0, Groups).Select(g =>
        {
            double[] members = Enumerable.Range(g * per, per).Select(i => sel[i]).OrderByDescending(v => v).ToArray();
            return members[0] + members[1];
        }).ToArray();
        int[] keptGroups = Enumerable.Range(0, Groups).OrderByDescending(g => groupScore[g]).ThenBy(g => g).Take(Kept).ToArray();
        keptExperts = keptGroups.SelectMany(g => Enumerable.Range(g * per, per)).ToHashSet();
        picks = Enumerable.Range(0, E).Where(keptExperts.Contains).OrderByDescending(i => sel[i]).ThenBy(i => i).Take(K).ToArray();
        double sum = picks.Sum(i => sig[i]);
        float[] weights = new float[E];
        foreach (int i in picks) weights[i] = (float)(sig[i] / (sum + 1e-20));
        return weights;
    }
}
