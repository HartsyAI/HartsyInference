using System.Text.Json;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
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

    [Fact]
    public void Windows_OnCpu_MatchUpstream()
    {
        using CpuBackend cpu = new();
        CheckWindows(cpu, 5e-5);
    }

    /// <summary>The ComfyUI file names the tensors otherwise and stores the output projection turned.</summary>
    [Fact]
    public void ComfyLayout_GivesTheSameModel()
    {
        using CheckpointSource weights = Open("ace_flash_flow_tiny.safetensors");
        Dictionary<string, Tensor> comfy = [];
        foreach ((string key, Tensor tensor) in weights.Weights)
        {
            string name = key.Replace("model.transformer.", "", StringComparison.Ordinal);
            if (name.StartsWith("model.", StringComparison.Ordinal)) name = name[6..];
            name = name.Replace("ace_music_token_embed", "hk_music_token_embed", StringComparison.Ordinal).Replace("ace_music_token_proj", "hk_music_token_pair_proj", StringComparison.Ordinal);
            comfy["model.diffusion_model." + name] = tensor;
        }
        Tensor release = comfy["model.diffusion_model.proj_out.weight"];
        int size = (int)release.Shape[0];
        using Tensor wide = release.CastTo(DType.F32), turned = new(new TensorShape(size, size), DType.F32);
        for (int r = 0; r < size; r++)
        {
            for (int c = 0; c < size; c++) turned.AsSpan<float>()[c * size + r] = wide.AsReadOnlySpan<float>()[r * size + c];
        }
        using Tensor matrix = turned.CastTo(release.DType);
        comfy["model.diffusion_model.proj_out.weight"] = matrix;
        using CpuBackend cpu = new();
        Check(cpu, 12, 5e-5, comfy);
    }

    /// <summary>Exact products show that the model is upstream's. The default products round more, and this random model makes a rounding difference several hundred times larger, so
    /// their bound is wide; on the released weights the default route is nearer to upstream's F32 than upstream's BF16 is (AceFlashFlowRealTests).</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Flow_OnCuda_MatchesUpstream()
    {
        OnCuda(true, 5e-5);   // measured 1.0e-5 to 1.3e-5 on an RTX 3060
        OnCuda(false, 1.5e-1);   // measured up to 6.4e-2
    }

    private void OnCuda(bool exactGemm, double bound)
    {
        KnobProfile knobs = KnobProfile.Create(exactGemm ? "ace-flash-exact" : "ace-flash-default");
        if (exactGemm) knobs = knobs.With(EngineKnobs.NoTf32, true).With(EngineKnobs.SdpaNoTf32, true);
        using IDisposable _ = knobs.Push();   // construction knobs are read when the backend is built
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        using IDisposable? exact = exactGemm ? new ExactGemmScope(cuda) : null;
        Check(cuda, 12, bound);
        Check(cuda, 9, bound);
        CheckWindows(cuda, bound);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void Flow_OnVulkan_MatchesUpstream()
    {
        using VulkanBackend vulkan = new();
        Check(vulkan, 12, 5e-2);
        Check(vulkan, 9, 5e-2);
        CheckWindows(vulkan, 5e-2);
    }

    /// <summary>A sweep drops device copies without reading them back, so what a song and the solver keep between operations has to be pinned. A CPU run cannot show that.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ActivationSweeps_LeaveTheSongAlone_OnCuda()
    {
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        CheckSweeps(cuda);
    }

    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ActivationSweeps_LeaveTheSongAlone_OnVulkan()
    {
        using VulkanBackend vulkan = new();
        CheckSweeps(vulkan);
    }

    private void CheckSweeps(IBackend backend)
    {
        const int frames = 9;
        using CheckpointSource weights = Open("ace_flash_flow_tiny.safetensors"), expected = Open("ace_flash_flow_tiny_expected.safetensors");
        using AceFlashFlowModel model = AceFlashFlowModel.Load(weights.Weights);
        backend.PreloadWeights(model.EnumerateWeights());
        using AceFlashFlowModel.Song song = model.Prepare(backend, expected.Weights[$"codes_{frames}"].AsReadOnlySpan<int>().ToArray(), expected.Weights["prompt"], expected.Weights["lyric"]);
        using Tensor noise = new(new TensorShape(1, frames, AceFlashFlowModel.Channels), DType.F32);
        expected.Weights[$"noise_{frames}"].AsReadOnlySpan<float>().CopyTo(noise.AsSpan<float>());
        using Tensor before = song.Velocity(noise, 0.7);
        backend.Sync();
        _ = before.AsReadOnlySpan<float>();
        backend.FreeActivations();
        using Tensor after = song.Velocity(noise, 0.7);
        double call = Distance(backend, after, before);

        using Tensor plain = AceFlashSolver.Solve(backend, noise, song.Velocity, 3);
        backend.Sync();
        _ = plain.AsReadOnlySpan<float>();
        using Tensor swept = AceFlashSolver.Solve(backend, noise, (state, time) =>
        {
            backend.FreeActivations();
            return song.Velocity(state, time);
        }, 3, progress: _ => backend.FreeActivations());
        double solved = Distance(backend, swept, plain);
        output.WriteLine($"after a sweep: one call {call:E2}, latents {solved:E2}");
        Assert.True(call < 1e-6 && solved < 1e-6, $"after a sweep: one call {call:E2}, latents {solved:E2}");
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

    [Fact]
    public void OtherTokens_AndOtherCheckpoints_AreRefused()
    {
        using CheckpointSource weights = Open("ace_flash_flow_tiny.safetensors"), expected = Open("ace_flash_flow_tiny_expected.safetensors");
        Tensor prompt = expected.Weights["prompt"], lyric = expected.Weights["lyric"];
        using CpuBackend cpu = new();
        using AceFlashFlowModel model = AceFlashFlowModel.Load(weights.Weights);
        int tokens = (int)weights.Weights["model.embeddings.ace_music_token_embed.weight"].Shape[0];
        foreach (int[] codes in (int[][])[[], [0, -1], [tokens, 0], new int[AceFlashFlowModel.MaxFrames + 1]])
            Assert.Throws<ArgumentOutOfRangeException>(() => model.Prepare(cpu, codes, prompt, lyric));

        foreach (string name in weights.Weights.Keys.Where(n => n.EndsWith("_proj.bias", StringComparison.Ordinal) || n.EndsWith("proj_in.bias", StringComparison.Ordinal)))
            Assert.Throws<KeyNotFoundException>(() => AceFlashFlowModel.Load(weights.Weights.Where(w => w.Key != name).ToDictionary()));
        Assert.Throws<InvalidDataException>(() => AceFlashFlowModel.Load(weights.Weights.Where(w => !w.Key.Contains("layers.23.", StringComparison.Ordinal)).ToDictionary()));
        foreach (string projection in (string[])["proj_in.weight", "proj_out.weight"])
        {
            string name = weights.Weights.Keys.Single(n => n.EndsWith(projection, StringComparison.Ordinal));
            using Tensor packed = new(weights.Weights[name].Shape, DType.I8);
            Dictionary<string, Tensor> quantized = weights.Weights.ToDictionary();
            quantized[name] = packed;
            Assert.Throws<NotSupportedException>(() => AceFlashFlowModel.Load(quantized));
        }
    }

    private void CheckWindows(IBackend backend, double bound)
    {
        using CheckpointSource weights = Open("ace_flash_flow_tiny.safetensors"), expected = Open("ace_flash_flow_tiny_expected.safetensors");
        using AceFlashFlowModel model = AceFlashFlowModel.Load(weights.Weights);
        backend.PreloadWeights(model.EnumerateWeights());
        int[] codes = expected.Weights["codes_windows"].AsReadOnlySpan<int>().ToArray();
        List<(int Done, int All)> told = [];
        using Tensor song = AceFlashWindows.Render(backend, model, codes, expected.Weights["prompt"], expected.Weights["lyric"], seed: 7,
            steps: 3, (12, 6, 2), progress: (done, all) => told.Add((done, all)));
        double distance = Distance(backend, song, expected.Weights["latents_windows"]);
        output.WriteLine($"windows: relRMS {distance:E2}");
        Assert.True(distance < bound, $"windows: relRMS {distance:E2}");
        Assert.Equal(Enumerable.Range(1, 9).Select(i => (i, 9)), told);
    }

    private static CheckpointSource Open(string name) => CheckpointSource.Open(Fixture(name), new CheckpointOpenOptions());

    private void Check(IBackend backend, int frames, double bound, IReadOnlyDictionary<string, Tensor>? layout = null)
    {
        using CheckpointSource weights = Open("ace_flash_flow_tiny.safetensors"), expected = Open("ace_flash_flow_tiny_expected.safetensors");
        using AceFlashFlowModel model = AceFlashFlowModel.Load(layout ?? weights.Weights);
        backend.PreloadWeights(model.EnumerateWeights());
        using AceFlashFlowModel.Song song = model.Prepare(backend, expected.Weights[$"codes_{frames}"].AsReadOnlySpan<int>().ToArray(), expected.Weights["prompt"], expected.Weights["lyric"]);
        using Tensor noise = new(new TensorShape(1, frames, AceFlashFlowModel.Channels), DType.F32);
        expected.Weights[$"noise_{frames}"].AsReadOnlySpan<float>().CopyTo(noise.AsSpan<float>());
        using Tensor velocity = song.Velocity(noise, 0.7);
        double once = Distance(backend, velocity, expected.Weights[$"velocity_{frames}"]);
        double second = 0;
        int calls = 0;
        using Tensor latents = AceFlashSolver.Solve(backend, noise, (state, time) =>
        {
            if (++calls == 2) second = Distance(backend, state, expected.Weights[$"second_input_{frames}"]);
            return song.Velocity(state, time);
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
