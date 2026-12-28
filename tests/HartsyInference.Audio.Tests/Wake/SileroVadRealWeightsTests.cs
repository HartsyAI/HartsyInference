using HartsyInference.Audio.Models.Wake;
using HartsyInference.Audio.Tests.VoiceIsolator;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine.Audio.Wake;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Audio.Tests.Wake;

[CollectionDefinition(nameof(SileroVadCounters), DisableParallelization = true)]
public sealed class SileroVadCounters;

/// <summary>Exercise the installed speech detector alone, without a wake-word backbone or recorded audio.</summary>
[Collection(nameof(SileroVadCounters))]
public sealed class SileroVadRealWeightsTests(ITestOutputHelper output)
{
    private const string RootVariable = "HARTSY_SILERO_WAKE_ROOT";

    [RealWeightsFact(RootVariable)]
    [Trait("Category", "Integration")]
    public void CpuResetReproducesProbabilitiesAndReleasesCopiedWeights()
    {
        string root = RealWeightsFactAttribute.Resource(RootVariable);
        Assert.True(File.Exists(Path.Combine(root, "vad", "silero_vad_16k.safetensors")));
        using CpuBackend cpu = new();
        long native = NativeBuffer.LiveBytes, mapped = MmapHandle.LiveMappedBytes;
        using (WakeModelSet models = new(root))
        {
            Assert.True(models.LoadVad());
            Assert.Equal(native, NativeBuffer.LiveBytes);
            SileroVadStream stream = Assert.IsType<SileroVadStream>(models.CreateVad(minSilenceMs: 100));
            using SileroVad model = stream.Model;
            Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
            long copied = NativeBuffer.LiveBytes - native;
            Assert.True(copied > 0);
            float[] first = Score(cpu, stream);
            Assert.True(first.Max() > first.Min());
            output.WriteLine($"Scored {first.Length} windows, probabilities {first.Min():R} to {first.Max():R}, "
                + $"native bytes after open {copied}, after scoring {NativeBuffer.LiveBytes - native}.");
            stream.Reset();
            Assert.Equal(0L, stream.ConsumedSamples);
            Assert.Equal(0f, stream.LastProbability);
            Assert.Equal(first, Score(cpu, stream));
        }
        Assert.Equal(native, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
    }

    private static float[] Score(CpuBackend cpu, SileroVadStream stream)
    {
        float[] scores = new float[8];
        Span<float> samples = stackalloc float[SileroVad.WindowSamples];
        for (int i = 0; i < scores.Length; i++)
        {
            samples.Clear();
            if (i > 0) samples[^(i * 5)] = (i % 2 == 0 ? 0.5f : -0.5f);
            stream.Push(cpu, samples, out _);
            Assert.InRange(stream.LastProbability, 0f, 1f);
            scores[i] = stream.LastProbability;
        }
        Assert.Equal((long)scores.Length * SileroVad.WindowSamples, stream.ConsumedSamples);
        return scores;
    }
}
