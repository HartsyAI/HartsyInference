using System.Text.Json;
using HartsyInference.Diffusion.Schedulers;
using Xunit;

namespace HartsyInference.Diffusion.Tests.Parity;

/// <summary><see cref="FlowMatchEulerDiscreteScheduler"/> against diffusers' own scheduler, run the way each pipeline runs it
/// (<c>Fixtures/flow_match_sigmas_diffusers.json</c>, written by <c>tests/python-reference/dump_flow_match_sigmas.py</c>; the
/// file names the torch, numpy and diffusers builds). Under dynamic shifting every float32 sigma and timestep must match
/// bit for bit, built through the entry points the engine's pipelines use. A static shift keeps the engine's own arithmetic.</summary>
public sealed class FlowMatchSigmaParityTests
{
    private static readonly string Fixture = Path.Combine(AppContext.BaseDirectory, "Fixtures", "flow_match_sigmas_diffusers.json");

    [Theory]
    [InlineData("flux_dev", 35)]
    [InlineData("flux2_klein", 42)]
    [InlineData("qwen_image", 30)]
    [InlineData("krea2", 30)]
    [InlineData("krea2_distilled", 8)]
    public void DynamicShiftSigmasAndTimestepsAreBitEqualToDiffusers(string family, int expectedCases)
    {
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Fixture));
        List<string> failures = [];
        int cases = 0;
        foreach (JsonElement entry in document.RootElement.GetProperty("cases").EnumerateArray())
        {
            if (entry.GetProperty("family").GetString() != family)
                continue;
            cases++;
            int tokens = entry.GetProperty("tokens").GetInt32();
            int steps = entry.GetProperty("steps").GetInt32();
            string label = $"{family} {tokens} tokens {steps} steps";
            double mu = Mu(family, tokens, steps);
            double expectedMu = entry.GetProperty("mu").GetDouble();
            if (BitConverter.DoubleToInt64Bits(mu) != BitConverter.DoubleToInt64Bits(expectedMu))
                failures.Add($"{label} mu {mu:R}, diffusers {expectedMu:R}");
            JsonElement terminal = entry.GetProperty("shiftTerminal");
            FlowMatchEulerDiscreteScheduler scheduler = FlowMatchEulerDiscreteScheduler.FromMu(mu,
                terminal.ValueKind == JsonValueKind.Null ? null : terminal.GetDouble());
            scheduler.SetTimesteps(steps);
            Compare($"{label} sigma", Bits(entry, "sigmaBits"), scheduler.Sigmas(), failures);
            Compare($"{label} timestep", Bits(entry, "timestepBits"), scheduler.Timesteps.ToArray(), failures);
        }
        Assert.Equal(expectedCases, cases);
        Assert.True(failures.Count == 0, $"{failures.Count} differences in {cases} schedules, first: {string.Join("; ", failures.Take(5))}");
    }

    [Theory]
    [InlineData(1.0f, null)]
    [InlineData(3.0f, null)]
    [InlineData(3.1582f, null)]
    [InlineData(6.93f, null)]
    [InlineData(1.0f, 0.02f)]
    [InlineData(3.0f, 0.02f)]
    public void AStaticShiftKeepsTheEngineArithmetic(float shift, float? terminal)
    {
        foreach (int steps in new[] { 1, 2, 3, 4, 5, 7, 8, 12, 20, 28, 30, 50 })
        {
            float[] expected = EngineStaticSigmas(shift, terminal, steps);
            Assert.Equal(Patterns(expected), Patterns(new FlowMatchEulerDiscreteScheduler(shift, terminal).SigmasFor(steps)));
            // A static override of a dynamic-shift scheduler is a static schedule again.
            Assert.Equal(Patterns(expected), Patterns(FlowMatchEulerDiscreteScheduler.FromMu(0.5, terminal).WithShift(shift).SigmasFor(steps)));
        }
    }

    /// <summary>mu as FluxPipeline, QwenImagePipeline, Krea2Pipeline and the FLUX.2 edit, Iris-Z and Lens pipelines compute it.</summary>
    private static double Mu(string family, int tokens, int steps) => family switch
    {
        "flux_dev" => FlowMatchEulerDiscreteScheduler.DynamicShiftMu(tokens),
        "qwen_image" => FlowMatchEulerDiscreteScheduler.DynamicShiftMu(tokens, baseSeqLen: 256, maxSeqLen: 8192, baseShift: 0.5, maxShift: 0.9),
        "flux2_klein" => FlowMatchEulerDiscreteScheduler.EmpiricalMu(tokens, steps),
        "krea2" => FlowMatchEulerDiscreteScheduler.DynamicShiftMu(tokens, baseSeqLen: 256, maxSeqLen: 6400, baseShift: 0.5, maxShift: 1.15),
        "krea2_distilled" => 1.15,
        _ => throw new ArgumentOutOfRangeException(nameof(family), family, "Unknown fixture family."),
    };

    /// <summary>The static schedule as the engine has always computed it: the grid <c>1 − i/N</c> and
    /// <c>s·t / (1 + (s − 1)·t)</c> in float32, then the terminal stretch.</summary>
    private static float[] EngineStaticSigmas(float shift, float? terminal, int steps)
    {
        float[] sigmas = new float[steps + 1];
        for (int i = 0; i <= steps; i++)
        {
            float t = 1.0f - (float)i / steps;
            sigmas[i] = shift * t / (1.0f + (shift - 1.0f) * t);
        }
        if (terminal is float end)
        {
            float scale = (1.0f - sigmas[steps - 1]) / (1.0f - end);
            for (int i = 0; i < steps; i++)
                sigmas[i] = 1.0f - (1.0f - sigmas[i]) / scale;
        }
        return sigmas;
    }

    private static float[] Bits(JsonElement entry, string name) =>
        entry.GetProperty(name).EnumerateArray().Select(bits => BitConverter.UInt32BitsToSingle(bits.GetUInt32())).ToArray();

    private static int[] Patterns(float[] values) => values.Select(BitConverter.SingleToInt32Bits).ToArray();

    private static void Compare(string label, float[] expected, float[] actual, List<string> failures)
    {
        if (expected.Length != actual.Length)
        {
            failures.Add($"{label} count {actual.Length}, diffusers {expected.Length}");
            return;
        }
        for (int i = 0; i < expected.Length; i++)
        {
            if (BitConverter.SingleToInt32Bits(expected[i]) != BitConverter.SingleToInt32Bits(actual[i]))
                failures.Add($"{label} {i} is {actual[i]:R}, diffusers {expected[i]:R}");
        }
    }
}
