using System.Text.Json;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using HartsyInference.Vulkan;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.AceFlash;

/// <summary>The flow stage of ACE Music V1 Flash against upstream's own code on a tiny random model (<c>tests/python-reference/dump_ace_flash_flow_tiny.py</c>): one model call, the
/// midpoint solver, the seeded noise and the condition texts.</summary>
public sealed class AceFlashFlowParityTests(ITestOutputHelper output)
{
    private static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "AceFlash", name);

    [Theory]
    [InlineData(12)]
    [InlineData(9)]
    public void Flow_OnCpu_MatchesUpstream(int frames)
    {
        using CpuBackend cpu = new();
        Check(cpu, frames, 5e-5);   // upstream's own F32 is 2.5e-5 from its F64 on the 9 frames
    }

    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Flow_OnCuda_MatchesUpstream()
    {
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        Check(cuda, 12, 1e-2);
        Check(cuda, 9, 1e-2);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Flow_OnVulkan_MatchesUpstream()
    {
        using VulkanBackend vulkan = new();
        Check(vulkan, 12, 1e-2);
        Check(vulkan, 9, 1e-2);
    }

    [Fact]
    public void SeededNoise_IsUpstreams()
    {
        using CheckpointSource expected = Open("ace_flash_flow_tiny_expected.safetensors");
        foreach (long seed in (long[])[7, (1L << 40) + 123])
        {
            float[] noise = AceFlashNoise.Draw(6, seed);
            ReadOnlySpan<float> upstream = expected.Weights[$"seeded_{seed}"].AsReadOnlySpan<float>();
            Assert.Equal(upstream.Length, noise.Length);
            for (int i = 0; i < noise.Length; i++) Assert.Equal(upstream[i], noise[i], 2e-6f * (1 + MathF.Abs(upstream[i])));
        }
    }

    [Fact]
    public void ConditionTexts_AreByteForByteUpstreams()
    {
        foreach (JsonElement c in JsonDocument.Parse(File.ReadAllText(Fixture("conditions.json"))).RootElement.EnumerateArray())
        {
            string fields = string.Concat(c.GetProperty("plan").EnumerateObject().Select(p => $"{(p.Name == "vocal_language" ? "language" : p.Name)}: '{p.Value.GetString()}'\n"));
            string lyrics = c.GetProperty("lyrics").GetString()!;
            AceFlashCondition condition = AceFlashCondition.From(AceFlashPlan.Parse($"<think>\n{fields}</think>"), 61.04, "A song", lyrics);
            Assert.Equal(c.GetProperty("prompt").GetString(), condition.Prompt);
            Assert.Equal(c.GetProperty("lyric").GetString(), condition.Lyrics);
        }
        Assert.Equal("en", AceFlashCondition.Language("unknown", "la"));
    }

    private static CheckpointSource Open(string name) => CheckpointSource.Open(Fixture(name), new CheckpointOpenOptions());

    private void Check(IBackend backend, int frames, double bound)
    {
        using CheckpointSource weights = Open("ace_flash_flow_tiny.safetensors"), expected = Open("ace_flash_flow_tiny_expected.safetensors");
        using AceFlashFlowModel model = AceFlashFlowModel.Load(weights.Weights);
        backend.PreloadWeights(model.EnumerateWeights());
        using AceFlashFlowModel.Song song = model.Prepare(backend, expected.Weights[$"codes_{frames}"].AsReadOnlySpan<int>().ToArray(), expected.Weights["prompt"], expected.Weights["lyric"]);
        using Tensor noise = new(new TensorShape(1, frames, AceFlashFlowModel.Channels), DType.F32);
        expected.Weights[$"noise_{frames}"].AsReadOnlySpan<float>().CopyTo(noise.AsSpan<float>());
        using Tensor velocity = song.Velocity(backend, noise, 0.7);
        double once = Distance(backend, velocity, expected.Weights[$"velocity_{frames}"]);
        double second = 0;
        int calls = 0;
        using Tensor latents = AceFlashSolver.Solve(backend, noise, (state, time) =>
        {
            if (++calls == 2) second = Distance(backend, state, expected.Weights[$"second_input_{frames}"]);
            return song.Velocity(backend, state, time);
        }, 3);
        double solved = Distance(backend, latents, expected.Weights[$"latents_{frames}"]);
        output.WriteLine($"{frames} frames: one call {once:E2}, second model input {second:E2}, latents {solved:E2}");
        Assert.Equal(6, calls);
        Assert.True(once < bound && second < bound && solved < bound, $"{frames} frames: one call {once:E2}, second model input {second:E2}, latents {solved:E2}, bound {bound}");
    }

    private static double Distance(IBackend backend, Tensor got, Tensor want)
    {
        backend.Sync();
        ReadOnlySpan<float> a = got.AsReadOnlySpan<float>(), b = want.AsReadOnlySpan<float>();
        Assert.Equal(b.Length, a.Length);
        double error = 0, energy = 0;
        for (int i = 0; i < b.Length; i++)
        {
            error += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
            energy += (double)b[i] * b[i];
        }
        return Math.Sqrt(error / energy);
    }
}
