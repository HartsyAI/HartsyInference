using System.Collections;
using System.Reflection;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>Replacing a loaded YuE2 by one with another LoRA, or none: what the old one leaves on the device. The CPU test asks whether disposing a runner frees every weight it ran on; the card tests
/// load base, adapter A, base, adapter A, adapter B, base in one process and read the residency cache and the pool after each step.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Yue2LoraMemoryTests(ITestOutputHelper output) : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("yue2-lora-memory").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static MusicRequest Request(double seconds = 0.2) => new()
    {
        Prompt = "la", Genre = "pop", Yue2Cot = "off", CfgScale = 1, Seed = 5, Duration = seconds, InferSteps = 2, Yue2MinTokens = 0,
    };

    private static MusicLoadContext Context(IBackend backend, string? lora) => new()
    {
        Backend = backend,
        Loras = lora is null ? null : new LoraStack { Entries = [new LoraEntry { Model = lora, Weight = 0.5f, TextEncoderWeight = 0.5f }] },
    };

    /// <summary>A tiny int8 YuE2 loaded the way the music loader does, with <paramref name="lora"/> merged when one is given.</summary>
    private static IMusicRunner Load(IBackend backend, string? lora)
    {
        Yue2Config config = TinyYue2.Config;
        Dictionary<string, Tensor> ar = TinyYue2.ArWeights(config.Ar), nar = TinyYue2.AcousticWeights(config);
        List<Tensor> owned = [.. Yue2TinyLora.Int8Projections(ar), .. Yue2TinyLora.Int8Projections(nar)];
        Yue2TinyLora.RestToBf16(nar); // the acoustic stack of the released int8 file: BF16 norms, not F32 (the F32 layout gives non-finite latents on the tiny model, see Yue2AcousticNanProbeTests)
        Yue2Weights weights = new(ar, nar, TinyOobleck.Weights(DType.F32, inputChannels: config.LatentDim), TinyYue2.TokenizerJson(), owned);
        using LoadScope scope = new();
        return Yue2MusicModel.Build(Context(backend, lora), scope, null, weights, config, TinyOobleck.ConfigWith(4, config.LatentDim));
    }

    private string Adapter(string name, int layers = 2) => Yue2TinyLora.Write(_folder, name, language: true, acoustic: true, firstLayer: 0, endLayer: layers);

    private static HashSet<Tensor> Set() => new(ReferenceEqualityComparer.Instance);

    /// <summary>Disposing a runner must hand the backend every weight the song ran on, adapter-carrying ones included: the backend frees a weight's adapter factors with it, so a weight missing here is
    /// a device copy left behind. Run for a plain load, two different LoRAs and a plain load again, as a service that swaps models does.</summary>
    [Fact]
    public void DisposingARunnerFreesEveryWeightItRanOn_ForBaseAndEachLora()
    {
        using ResidencyRecorder recorder = ResidencyRecorder.Create();
        recorder.Vram = (1L << 40, 1L << 40);
        using IDisposable mode = recorder.Mode(LowVramMode.Auto);
        HashSet<Tensor> used = Set();
        recorder.OnLinear = weight => used.Add(weight);

        foreach (string? lora in new[] { null, Adapter("a"), Adapter("b", layers: 1), null })
        {
            used.Clear();
            recorder.Clear();
            IMusicRunner runner = Load(recorder.Backend, lora);
            Assert.NotEmpty(runner.Synthesize(recorder.Backend, Request(), null, CancellationToken.None).Left);
            Assert.NotEmpty(used);
            Assert.Equal(lora is null, used.All(w => w.LowRankAdjunct is null));
            recorder.Clear();
            runner.Dispose();

            HashSet<Tensor> freed = Set();
            foreach (ResidencyRecorder.Call call in recorder.Calls.Where(c => c.Kind == "free"))
            {
                freed.UnionWith(call.Tensors);
            }
            Tensor[] missing = [.. used.Where(w => !freed.Contains(w))];
            Assert.True(missing.Length == 0, $"{missing.Length} of {used.Count} weights the song ran on were not handed to FreeWeights when the runner was disposed (e.g. {missing.FirstOrDefault()?.DType} {missing.FirstOrDefault()?.Shape})");
        }
    }

    private static string Line(string step, DeviceMemoryUsage usage, int rowScales) =>
        $"{step,-28} weights+casts {usage.WeightBytes / 1048576.0,9:F1} MiB | pool reserved {usage.PoolReservedBytes / 1048576.0,9:F1} used {usage.PoolUsedBytes / 1048576.0,9:F1} | driver free {usage.FreeBytes / 1048576.0,9:F1} MiB | int8 row scales kept {rowScales}";

    private static int RowScaleBuffers(CudaBackend cuda) =>
        ((IDictionary)typeof(CudaBackend).GetField("_int8RowScaleDevice", BindingFlags.NonPublic | BindingFlags.Instance)!.GetValue(cuda)!).Count;

    /// <summary>The device after each step of a model swap: the residency cache (weights and their casts) must be back where it started once every runner is disposed, and no int8 row-scale buffer may be
    /// kept for a weight that was freed. The pool figures are written out too, since a pool that keeps its high-water mark is not a leak.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ASwapOfRunnersLeavesNoWeightBytesAndNoRowScaleOnTheCard()
    {
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        string a = Adapter("a"), b = Adapter("b", layers: 1);
        DeviceMemoryUsage start = cuda.GetDeviceMemoryUsage();
        output.WriteLine(Line("start", start, RowScaleBuffers(cuda)));
        List<string> problems = [];
        foreach ((string name, string? lora) in new (string, string?)[] { ("base", null), ("adapter A", a), ("base again", null), ("adapter A again", a), ("adapter B", b), ("base last", null) })
        {
            IMusicRunner runner = Load(cuda, lora);
            runner.Synthesize(cuda, Request(), null, CancellationToken.None);
            cuda.Sync();
            output.WriteLine(Line(name + ": ran", cuda.GetDeviceMemoryUsage(), RowScaleBuffers(cuda)));
            runner.Dispose();
            cuda.Sync();
            DeviceMemoryUsage after = cuda.GetDeviceMemoryUsage();
            int rowScales = RowScaleBuffers(cuda);
            output.WriteLine(Line(name + ": disposed", after, rowScales));
            cuda.TrimMemoryPool();
            output.WriteLine(Line(name + ": trimmed", cuda.GetDeviceMemoryUsage(), rowScales));
            if (after.WeightBytes != start.WeightBytes)
            {
                problems.Add($"{name}: {after.WeightBytes - start.WeightBytes} weight bytes stay on the card");
            }
            if (rowScales != 0)
            {
                problems.Add($"{name}: {rowScales} int8 row-scale buffers stay on the card");
            }
        }
        Assert.True(problems.Count == 0, string.Join("; ", problems));
    }

    private const string RealCheckpoint = @"E:\Models\yue2\checkpoints\yue2_3b_int8_convrot.safetensors";
    private const string RealAdapter = @"E:\Models\yue2\loras\mothersuperior-947f2f4b\ar_lora_inst_v3abc.bf16.safetensors";

    /// <summary>The same sequence with the released int8 checkpoint and the published instrument adapter: base, adapter, base, adapter, base, then everything unloaded. Short songs (8 s, no score); the numbers after each
    /// step are written out, and the cache must be back at its start after every dispose.</summary>
    [CudaPresentFileFact(RealCheckpoint)]
    [Trait("Category", "GpuIntegration")]
    public async Task TheReleasedInt8CheckpointSwappedWithAndWithoutTheInstrumentAdapterLeavesNothingOnTheCard()
    {
        Assert.True(File.Exists(RealAdapter), RealAdapter);
        using CudaBackend cuda = new(0, Path.Combine(AppContext.BaseDirectory, "Ptx"));
        DeviceMemoryUsage start = cuda.GetDeviceMemoryUsage();
        output.WriteLine(Line("start", start, RowScaleBuffers(cuda)));
        MusicRequest request = Request(8);
        List<string> problems = [];
        foreach ((string name, string? lora) in new (string, string?)[] { ("base", null), ("inst", RealAdapter), ("base again", null), ("inst again", RealAdapter), ("base last", null) })
        {
            using IMusicRunner runner = await Yue2MusicModel.Descriptor.LoadAsync(Context(cuda, lora) with { Loras = lora is null ? null : new LoraStack { Entries = [new LoraEntry { Model = lora, Weight = 1f }] } },
                new AudioModelSelector("yue2", "int8", RealCheckpoint), CancellationToken.None);
            runner.Synthesize(cuda, request, null, CancellationToken.None);
            cuda.Sync();
            output.WriteLine(Line(name + ": ran", cuda.GetDeviceMemoryUsage(), RowScaleBuffers(cuda)));
            runner.Dispose();
            cuda.Sync();
            DeviceMemoryUsage after = cuda.GetDeviceMemoryUsage();
            output.WriteLine(Line(name + ": disposed", after, RowScaleBuffers(cuda)));
            cuda.TrimMemoryPool();
            output.WriteLine(Line(name + ": trimmed", cuda.GetDeviceMemoryUsage(), RowScaleBuffers(cuda)));
            if (after.WeightBytes != start.WeightBytes)
            {
                problems.Add($"{name}: {(after.WeightBytes - start.WeightBytes) / 1048576.0:F1} MiB of weights stay in the cache");
            }
            if (RowScaleBuffers(cuda) != 0)
            {
                problems.Add($"{name}: {RowScaleBuffers(cuda)} int8 row-scale buffers stay on the card");
            }
        }
        cuda.FreePreloadedWeights();
        cuda.TrimMemoryPool();
        output.WriteLine(Line("unloaded (all caches freed)", cuda.GetDeviceMemoryUsage(), RowScaleBuffers(cuda)));
        Assert.True(problems.Count == 0, string.Join("; ", problems));
    }
}
