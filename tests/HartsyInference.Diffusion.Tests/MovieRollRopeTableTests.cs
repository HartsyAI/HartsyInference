using HartsyInference.Core.Rope;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The engine's host RoPE table for the MovieRoll grid (axes 16/56/56, theta 256) against upstream's own <c>get_nd_rotary_pos_embed</c> (CPU, float32) at a latent grid of <c>T x H x W</c>, token by token: the
/// grid order, the axis-to-pair map and the angles. Environment: <c>MOVIEROLL_ROPE_REF</c> a safetensors written by <c>dump_rope.py</c> (keys <c>cos_T_H_W</c>, <c>sin_T_H_W</c>, each <c>[T*H*W, 128]</c> with every
/// frequency repeated for both elements of its pair). Skipped when the variable is unset. The engine computes the angle in double and the reference in float32, so the bound is the float32 angle's own rounding.</summary>
public sealed class MovieRollRopeTableTests(ITestOutputHelper output)
{
    private const double Bound = 2e-5;

    [Fact]
    public void TheEngineTableMatchesUpstreamAtEveryDumpedGrid()
    {
        string? path = Environment.GetEnvironmentVariable("MOVIEROLL_ROPE_REF");
        if (string.IsNullOrEmpty(path))
        {
            output.WriteLine("MOVIEROLL_ROPE_REF is not set: skipped.");
            return;
        }
        using SafeTensorsLoader file = new();
        file.Load(path);
        int checkedGrids = 0;
        foreach (string key in file.GetAllTensors().Keys.Where(k => k.StartsWith("cos_", StringComparison.Ordinal)))
        {
            int[] grid = [.. key["cos_".Length..].Split('_').Select(int.Parse)];
            RopeFrequencyPlan plan = RopeFrequencyPlan.Create(new RopeSpec { AxisDims = [16, 56, 56], Theta = 256f });
            int tokens = grid[0] * grid[1] * grid[2];
            float[] cos = new float[tokens * plan.Pairs], sin = new float[tokens * plan.Pairs];
            MultiAxisRopeTables.ComputePairs(plan, HunyuanImagePosEmbed.GridRows(grid), tokens, RopeAngleOrder.MultiplyByInverse, cos, sin);
            ReadOnlySpan<float> upCos = file.GetTensor(key).AsReadOnlySpan<float>(), upSin = file.GetTensor("sin_" + key["cos_".Length..]).AsReadOnlySpan<float>();
            double worst = 0;
            int worstToken = 0;
            for (int s = 0; s < tokens; s++)
                for (int k = 0; k < plan.Pairs; k++)
                {
                    // Upstream repeats every frequency for both elements of its pair: columns 2k and 2k+1 are equal.
                    double dc = Math.Abs(upCos[s * 128 + 2 * k] - cos[s * plan.Pairs + k]), ds = Math.Abs(upSin[s * 128 + 2 * k] - sin[s * plan.Pairs + k]);
                    double pairMismatch = Math.Abs(upCos[s * 128 + 2 * k] - upCos[s * 128 + 2 * k + 1]);
                    double d = Math.Max(Math.Max(dc, ds), pairMismatch);
                    if (d > worst) { worst = d; worstToken = s; }
                }
            output.WriteLine($"ROPE grid {grid[0]}x{grid[1]}x{grid[2]} ({tokens} tokens, {plan.Pairs} pairs): worst abs difference of cos/sin {worst:E3} at token {worstToken}");
            Assert.True(worst <= Bound, $"grid {key}: worst difference {worst:E3} exceeds {Bound:E0}");
            checkedGrids++;
        }
        Assert.True(checkedGrids > 0);
    }
}
