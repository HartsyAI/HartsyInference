using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.Tests.Dinov2;

[CollectionDefinition(nameof(Dinov2HostCounters), DisableParallelization = true)]
public sealed class Dinov2HostCounters;

[Collection(nameof(Dinov2HostCounters))]
public sealed class Dinov2LifetimeTests
{
    private static readonly Dinov2Preset Tiny = new()
    {
        Name = "tiny", HiddenSize = 8, NumLayers = 2, NumHeads = 2, IntermediateSize = 16,
        ImageSize = 28, PatchSize = 14, NumRegisterTokens = 1,
    };

    private sealed class Fixture : IDisposable
    {
        private readonly Dictionary<string, Tensor> _hub;
        public Dictionary<string, Tensor> Weights { get; }

        public Fixture(bool gated)
        {
            Random random = new(17);
            const string prefix = "model.backbone.pretrained.";
            _hub = Da3RandomWeights.Backbone(random, Tiny, qkNormFrom: Tiny.NumLayers);
            _hub[prefix + "register_tokens"] = Da3RandomWeights.Make(random, 0.1, 1, 1, Tiny.HiddenSize);
            Weights = Dinov2HubKeys.Remap(_hub, prefix, Tiny);
            Weights["embeddings.register_tokens"] = Weights["embeddings.register_tokens"].CastTo(DType.F16);
            const string query = "encoder.layer.0.attention.attention.query.weight";
            Weights[query] = Weights[query].CastTo(DType.BF16);
            Weights.Remove("encoder.layer.0.layer_scale2.lambda1");
            const string mlp = "encoder.layer.1.mlp.";
            if (gated)
            {
                int width = Tiny.HiddenSize, inner = Tiny.IntermediateSize;
                Weights[mlp + "weights_in.weight"] = Da3RandomWeights.Make(random, 0.1, 2 * inner, width);
                Weights[mlp + "weights_in.bias"] = Da3RandomWeights.Make(random, 0.1, 2 * inner);
                Weights[mlp + "weights_out.weight"] = Weights[mlp + "fc2.weight"];
                Weights[mlp + "weights_out.bias"] = Weights[mlp + "fc2.bias"];
            }
            string down = mlp + (gated ? "weights_out.bias" : "fc2.bias");
            Weights[down] = Weights[down].CastTo(DType.F16);
        }

        public void Dispose()
        {
            foreach (Tensor tensor in _hub.Values.Concat(Weights.Values).Distinct()) tensor.Dispose();
        }
    }

    private static long Baseline()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        return NativeBuffer.LiveBytes;
    }

    [Fact]
    public void ReloadReleasesWidenedCopiesAndInterpolatedGridWithoutDisposingSources()
    {
        using Fixture gated = new(true), plain = new(false);
        using CpuBackend cpu = new();
        using Tensor pixels = new(new TensorShape(1, 3, 28, 28), DType.F32);
        using Tensor wide = new(new TensorShape(1, 3, 28, 42), DType.F32);
        pixels.AsSpan<float>().Clear();
        wide.AsSpan<float>().Clear();
        using Dinov2VisionEncoder encoder = new(Tiny);
        IDinoVisionEncoder standalone = encoder;
        long before = Baseline();
        long owned = (2L * Tiny.HiddenSize + Tiny.HiddenSize * Tiny.HiddenSize) * sizeof(float);
        standalone.LoadWeights(gated.Weights);
        Assert.Equal(before + owned, NativeBuffer.LiveBytes);
        using (Tensor hidden = standalone.Encode(cpu, pixels))
            Assert.Equal(new TensorShape(1, Tiny.SequenceLength, Tiny.HiddenSize), hidden.Shape);
        foreach (Tensor tap in encoder.EncodeIntermediates(cpu, wide, [0, 1])) tap.Dispose();
        Assert.Equal(before + owned + 7L * Tiny.HiddenSize * sizeof(float), NativeBuffer.LiveBytes);

        standalone.LoadWeights(plain.Weights);
        Assert.Null(encoder.CachedPositionGrid);
        Assert.Equal(before + owned, NativeBuffer.LiveBytes);
        using (Tensor raw = encoder.Encode(cpu, pixels, applyFinalNorm: false))
            Assert.Equal(new TensorShape(1, Tiny.SequenceLength, Tiny.HiddenSize), raw.Shape);
        standalone.Dispose();
        Assert.Empty(standalone.EnumerateWeights());
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Throws<ObjectDisposedException>(() => standalone.LoadWeights(plain.Weights));
        Assert.Throws<ObjectDisposedException>(() => standalone.Encode(cpu, pixels));
        foreach (Tensor source in gated.Weights.Values.Concat(plain.Weights.Values))
            Assert.True(source.AsReadOnlySpan<byte>().Length > 0);
    }

    [Theory]
    [InlineData("encoder.layer.1.mlp.weights_out.bias")]
    [InlineData("layernorm.bias")]
    public void PartialLoadReleasesCopiesAndPermitsRetry(string missing)
    {
        using Fixture fixture = new(true);
        using Dinov2VisionEncoder encoder = new(Tiny);
        Dictionary<string, Tensor> broken = new(fixture.Weights);
        Assert.True(broken.Remove(missing));
        long before = Baseline();
        Assert.Throws<KeyNotFoundException>(() => encoder.LoadWeights(broken));
        Assert.Empty(encoder.EnumerateWeights());
        Assert.Equal(before, NativeBuffer.LiveBytes);
        encoder.LoadWeights(fixture.Weights);
        Assert.True(NativeBuffer.LiveBytes > before);
        encoder.Dispose();
        Assert.Equal(before, NativeBuffer.LiveBytes);
    }

    [Theory]
    [InlineData(true, "encoder.layer.1.mlp.weights_out.weight")]
    [InlineData(false, "encoder.layer.1.mlp.fc2.weight")]
    [InlineData(false, "layernorm.weight")]
    public void FailedForwardReleasesBranchesAndPreviousTaps(bool gated, string broken)
    {
        using Fixture fixture = new(gated);
        using CpuBackend cpu = new();
        using Tensor pixels = new(new TensorShape(1, 3, 28, 28), DType.F32);
        pixels.AsSpan<float>().Fill(0.25f);
        using Dinov2VisionEncoder encoder = new(Tiny);
        encoder.LoadWeights(fixture.Weights);
        // Force the real CPU op to fail when it reads this borrowed weight.
        fixture.Weights[broken].Dispose();
        long before = Baseline();
        Assert.Throws<ObjectDisposedException>(() => encoder.Encode(cpu, pixels));
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Throws<ObjectDisposedException>(() => encoder.EncodeIntermediates(cpu, pixels, [0, 1]));
        Assert.Equal(before, NativeBuffer.LiveBytes);
        Assert.Equal(0.25f, pixels.AsReadOnlySpan<float>()[0]);
    }
}
