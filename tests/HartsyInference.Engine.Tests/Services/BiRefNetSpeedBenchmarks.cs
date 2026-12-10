using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests;
using HartsyInference.Vision.Matting.BiRefNet;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>BiRefNet seconds per image and device memory on CUDA, on the reference's own pixels (the network alone, as the PyTorch timing in
/// <c>tests/python-reference/dump_birefnet_matting.py --device cuda</c> takes it) and on its RGB (the whole image path), with the default
/// knobs (TF32) and in exact F32. With <c>BIREFNET_PROFILE_OUT</c> set to a file prefix, one more forward runs with the synced per-op and per-stage timers
/// and writes both tables. Needs <c>BIREFNET_&lt;NAME&gt;_PATH</c>, <c>BIREFNET_&lt;NAME&gt;_REF</c> and a CUDA device.</summary>
[Trait("Category", "GpuBenchmark")]
[Collection(Da3GpuKnobsCollection.Name)]
public sealed class BiRefNetSpeedBenchmarks(ITestOutputHelper output)
{
    private const int Runs = 4;

    [RealWeightsFact("BIREFNET_GENERAL_PATH", "BIREFNET_GENERAL_REF")]
    public void SecondsPerImage_DefaultKnobs() => SecondsPerImage("GENERAL", fp32: false);

    [RealWeightsFact("BIREFNET_GENERAL_PATH", "BIREFNET_GENERAL_REF")]
    public void SecondsPerImage_ExactF32() => SecondsPerImage("GENERAL", fp32: true);

    [RealWeightsFact("BIREFNET_V2_PATH", "BIREFNET_V2_REF")]
    public void SecondsPerImage_V2_DefaultKnobs() => SecondsPerImage("V2", fp32: false);

    [RealWeightsFact("BIREFNET_V2_PATH", "BIREFNET_V2_REF")]
    public void SecondsPerImage_V2_ExactF32() => SecondsPerImage("V2", fp32: true);

    [RealWeightsFact("BIREFNET_V2LITE_PATH", "BIREFNET_V2LITE_REF")]
    public void SecondsPerImage_V2Lite_DefaultKnobs() => SecondsPerImage("V2LITE", fp32: false);

    [RealWeightsFact("BIREFNET_V2LITE_PATH", "BIREFNET_V2LITE_REF")]
    public void SecondsPerImage_V2Lite_ExactF32() => SecondsPerImage("V2LITE", fp32: true);

    private void SecondsPerImage(string name, bool fp32)
    {
        string? profile = Environment.GetEnvironmentVariable("BIREFNET_PROFILE_OUT");
        using BiRefNetGpuParityTests.ExactKnobs knobs = new(fp32);
        using SafeTensorsLoader checkpoint = new(), reference = new();
        checkpoint.Load(Environment.GetEnvironmentVariable($"BIREFNET_{name}_PATH")!);
        reference.Load(Environment.GetEnvironmentVariable($"BIREFNET_{name}_REF")!);
        using BiRefNetMatter matter = new();
        matter.LoadWeights(BiRefNetCheckpointConverter.Convert(checkpoint.GetAllTensors()));
        Tensor pixels = reference.GetTensor("pixels"), input = reference.GetTensor("input_rgb");
        int height = (int)input.Shape[0], width = (int)input.Shape[1];
        byte[] rgb = [.. input.AsReadOnlySpan<float>().ToArray().Select(v => (byte)v)];

        using CudaBackend backend = BiRefNetGpuParityTests.Open(fp32);
        for (int run = 0; run < Runs; run++)
            output.WriteLine($"network {run}: {Forward(backend, matter, pixels):0.000} s");
        for (int run = 0; run < Runs; run++)
        {
            Stopwatch clock = Stopwatch.StartNew();
            matter.Matte(backend, rgb, width, height);
            output.WriteLine($"whole image {run}: {clock.Elapsed.TotalSeconds:0.000} s");
        }

        DeviceMemoryUsage memory = backend.GetDeviceMemoryUsage();
        output.WriteLine($"device pool reserved {memory.PoolReservedBytes >> 20} MiB, weights {memory.WeightBytes >> 20} MiB");

        if (profile is null) return;
        KnobStore.Set(EngineKnobs.Profile, true);
        KnobStore.Set(EngineKnobs.ProfileSync, true);
        KnobStore.Set(EngineKnobs.ProfileOut, profile);
        KnobStore.Set(EngineKnobs.StageProfile, true);
        try
        {
            backend.ResetOpProfile();
            StageProfiler.Reset();
            output.WriteLine($"network, synced per-op timers on: {Forward(backend, matter, pixels):0.000} s");
            backend.DumpOpProfile("ops.txt");
            File.WriteAllText(profile + ".stages.txt", StageProfiler.Report());
        }
        finally
        {
            KnobStore.Clear(EngineKnobs.Profile);
            KnobStore.Clear(EngineKnobs.ProfileSync);
            KnobStore.Clear(EngineKnobs.ProfileOut);
            KnobStore.Clear(EngineKnobs.StageProfile);
        }
    }

    private static double Forward(IBackend backend, BiRefNetMatter matter, Tensor pixels)
    {
        Stopwatch clock = Stopwatch.StartNew();
        using Tensor logits = matter.Logits(backend, pixels);
        _ = logits.AsReadOnlySpan<float>()[0];   // the download waits for the device
        return clock.Elapsed.TotalSeconds;
    }
}
