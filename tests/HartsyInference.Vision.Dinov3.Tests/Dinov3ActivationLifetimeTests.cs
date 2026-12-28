using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;
using Xunit;

namespace HartsyInference.Vision.Dinov3.Tests;

[CollectionDefinition(nameof(Dinov3HostCounters), DisableParallelization = true)]
public sealed class Dinov3HostCounters;

/// <summary>Observe native activation storage immediately on failure, before any finalizers can release it.</summary>
[Collection(nameof(Dinov3HostCounters))]
public sealed class Dinov3ActivationLifetimeTests
{
    [Theory]
    [InlineData(false, "layer.1.norm1.weight")]
    [InlineData(false, "layer.1.layer_scale1.lambda1")]
    [InlineData(false, "layer.1.norm2.weight")]
    [InlineData(false, "layer.1.mlp.down_proj.weight")]
    [InlineData(true, "layer.1.mlp.gate_proj.weight")]
    [InlineData(true, "layer.1.mlp.down_proj.weight")]
    [InlineData(true, "layer.1.layer_scale2.lambda1")]
    [InlineData(false, "norm.weight")]
    public void FailedBlockOrFinalNormReleasesOnlyPrivateActivations(bool gated, string key)
    {
        Dinov2Preset preset = Dinov3Fixture.TinyPreset(32) with { GatedMlp = gated };
        Dictionary<string, Tensor> weights = Dinov3Fixture.Tiny(preset, seed: 17, gated: gated);
        try
        {
            using CpuBackend cpu = new();
            using Dinov3VisionEncoder encoder = new(preset);
            using Tensor pixels = new(new TensorShape(1, 3, 32, 32), DType.F32);
            pixels.AsSpan<float>().Fill(0.25f);
            encoder.LoadWeights(weights);
            // A borrowed weight that disappears at the selected op gives a deterministic CPU failure.
            weights[key].Dispose();
            long before = Baseline(weights);
            Assert.Throws<ObjectDisposedException>(() => encoder.Encode(cpu, pixels));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            if (key != "norm.weight")
            {
                // The preceding hidden state now belongs to the taps collection.
                Assert.Throws<ObjectDisposedException>(() => encoder.EncodeIntermediates(cpu, pixels, [0, 1]));
                Assert.Equal(before, NativeBuffer.LiveBytes);
            }
            Assert.Equal(0.25f, pixels.AsReadOnlySpan<float>()[0]);
            Assert.NotEmpty(weights["embeddings.cls_token"].AsReadOnlySpan<float>().ToArray());
        }
        finally { Dinov3Fixture.Dispose(weights); }
    }

    [Fact]
    public void RopeSetupFailureReleasesEmbeddingsAndPermitsRetry()
    {
        Dinov2Preset preset = Dinov3Fixture.TinyPreset(32);
        Dictionary<string, Tensor> weights = Dinov3Fixture.Tiny(preset, seed: 41);
        try
        {
            using CpuBackend cpu = new();
            using Dinov3VisionEncoder encoder = new(preset) { RopePeriods = [1f] };
            using Tensor pixels = new(new TensorShape(1, 3, 32, 32), DType.F32);
            pixels.AsSpan<float>().Clear();
            encoder.LoadWeights(weights);
            long before = Baseline(weights);
            Assert.Throws<ArgumentException>(() => encoder.Encode(cpu, pixels));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            encoder.RopePeriods = null;
            using (Tensor output = encoder.Encode(cpu, pixels))
                Assert.Equal(new TensorShape(1, preset.SequenceLength, preset.HiddenSize), output.Shape);
            Assert.Equal(before, NativeBuffer.LiveBytes);
        }
        finally { Dinov3Fixture.Dispose(weights); }
    }

    private static long Baseline(Dictionary<string, Tensor> weights)
    {
        // The fixture's zero biases allocate lazily on the first read.
        foreach ((string key, Tensor tensor) in weights)
            if (key.EndsWith(".bias", StringComparison.Ordinal)) _ = tensor.AsReadOnlySpan<float>()[0];
        GC.Collect();
        GC.WaitForPendingFinalizers();
        return NativeBuffer.LiveBytes;
    }
}
