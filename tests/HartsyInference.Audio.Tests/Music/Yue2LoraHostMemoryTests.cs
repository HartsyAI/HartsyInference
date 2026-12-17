using System.Diagnostics;
using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>Where the host memory of a YuE2 load goes, step by step, with and without an adapter: private bytes and working set after each stage, on the CPU backend, with the released BF16 checkpoint.
/// It states numbers rather than a bound, so a reader can see which stage a second copy of the weights appears in; the one assertion is that the adapter costs far less than another copy of the weights.</summary>
[Trait("Category", "Integration")]
public sealed class Yue2LoraHostMemoryTests(ITestOutputHelper output)
{
    private const string Checkpoint = @"E:\Models\yue2\checkpoints\yue2_3b_bf16.safetensors";
    private const string Adapter = @"E:\Models\yue2\loras\mothersuperior-947f2f4b\ar_lora_inst_v3abc.bf16.safetensors";

    private static (double Private, double WorkingSet) Read()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();
        using Process self = Process.GetCurrentProcess();
        self.Refresh();
        return (self.PrivateMemorySize64 / 1073741824.0, self.WorkingSet64 / 1073741824.0);
    }

    private void Log(string step)
    {
        (double priv, double ws) = Read();
        output.WriteLine($"{step,-44} private {priv,6:F2} GiB   working set {ws,6:F2} GiB");
    }

    private double LoadAndDispose(string label, string? lora)
    {
        Log($"[{label}] start");
        double peakPrivate = 0;
        using CpuBackend cpu = new();
        using LoadScope scope = new();
        CheckpointSource source = scope.Add(CheckpointSource.Open(Checkpoint));
        Log($"[{label}] checkpoint opened (mapped)");
        Yue2Weights weights = scope.Add(Yue2CheckpointConverter.Convert(source.Weights));
        Log($"[{label}] converted (fused projections split)");
        MusicLoadContext context = new()
        {
            Backend = cpu,
            Loras = lora is null ? null : new LoraStack { Entries = [new LoraEntry { Model = lora, Weight = 1f, TextEncoderWeight = 1f }] },
        };
        IMusicRunner runner = Yue2MusicModel.Build(context, scope, source, weights, Yue2Config.V1, OobleckConfig.Yue2);
        (double built, double builtWs) = Read();
        peakPrivate = Math.Max(peakPrivate, built);
        output.WriteLine($"[{label}] built (merge, preparation, model weights)   private {built:F2} GiB   working set {builtWs:F2} GiB");
        runner.Dispose();
        Log($"[{label}] runner disposed");
        return built;
    }

    [PresentFileFact(Checkpoint)]
    public void TheAdapterCostsFarLessHostMemoryThanASecondCopyOfTheWeights()
    {
        Assert.True(File.Exists(Adapter), Adapter);
        double plain = LoadAndDispose("plain", null);
        double withAdapter = LoadAndDispose("with adapter", Adapter);
        double again = LoadAndDispose("plain again", null);
        output.WriteLine($"private after build: plain {plain:F2}, with adapter {withAdapter:F2}, plain again {again:F2} GiB");
        // The checkpoint is 7.26 GiB; the adapter's merge may add the merged language-stack weights (about 2.6 GiB) and little else.
        Assert.True(withAdapter - plain < 4.0, $"the adapter added {withAdapter - plain:F2} GiB of private memory");
    }
}
