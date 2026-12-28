using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

public sealed class Dinov2InventoryTests
{
    /// <summary>Consumed HF tensors for synthetic headers. No pretraining mask or checkpoint data.</summary>
    internal static Dictionary<string, TensorShape> Shapes(Dinov2Preset preset)
    {
        using Fixture f = new(preset);
        return f.Weights.ToDictionary(pair => pair.Key, pair => pair.Value.Shape, StringComparer.Ordinal);
    }

    [Fact]
    public void AllStandalonePresetsMatchTheLoaderWithoutAllocatingWeightBuffers()
    {
        foreach (Dinov2Preset preset in new[] { Dinov2Preset.Small, Dinov2Preset.Base, Dinov2Preset.Large, Dinov2Preset.LargeReg, Dinov2Preset.Giant })
        {
            using Fixture f = new(preset);
            f.Set("embeddings.mask_token", new(1, preset.HiddenSize));
            Assert.Equal(preset, Dinov2Inventory.Validate(f.Weights, out long width));
            Assert.Equal(preset == Dinov2Preset.Giant ? 8192L : preset.IntermediateSize, width);
            using Dinov2VisionEncoder encoder = new(preset);
            encoder.LoadWeights(f.Weights);
            Tensor unused = Assert.Single(f.Weights.Values.Except(encoder.EnumerateWeights()));
            Assert.Same(f.Weights["embeddings.mask_token"], unused);
            Assert.All(f.Weights.Values, t => Assert.Equal(0, t.OwnedHostBytes));
        }
    }

    [Fact]
    public void MixedBlocksUseTheWidestActualProjectionAndLayerScalesAreIndividuallyOptional()
    {
        using Fixture f = new(Dinov2Preset.Small);
        f.Remove("encoder.layer.0.layer_scale1.lambda1");
        f.Remove("encoder.layer.2.layer_scale2.lambda1");
        // A present weights_in takes precedence over fc1/fc2, including for a non-Giant block.
        f.Linear("encoder.layer.4.mlp.weights_in", 2048, 384);
        f.Linear("encoder.layer.4.mlp.weights_out", 384, 1024);
        Dinov2Preset preset = Dinov2Inventory.Validate(f.Weights, out long width);
        Assert.Equal(2048, width);
        using Dinov2VisionEncoder encoder = new(preset);
        encoder.LoadWeights(f.Weights);
        Assert.Contains(f.Weights["encoder.layer.4.mlp.weights_in.weight"], encoder.EnumerateWeights());
        Assert.DoesNotContain(f.Weights["encoder.layer.4.mlp.fc1.weight"], encoder.EnumerateWeights());
    }

    [Theory]
    [InlineData("embeddings.cls_token")]
    [InlineData("embeddings.register_tokens")]
    [InlineData("embeddings.position_embeddings")]
    [InlineData("embeddings.patch_embeddings.projection.weight")]
    [InlineData("embeddings.patch_embeddings.projection.bias")]
    [InlineData("layernorm.bias")]
    [InlineData("encoder.layer.3.norm2.weight")]
    [InlineData("encoder.layer.23.attention.attention.key.weight")]
    [InlineData("encoder.layer.23.attention.attention.query.bias")]
    [InlineData("encoder.layer.23.attention.output.dense.weight")]
    [InlineData("encoder.layer.23.layer_scale2.lambda1")]
    [InlineData("encoder.layer.23.mlp.fc1.weight")]
    [InlineData("encoder.layer.23.mlp.fc2.bias")]
    public void RejectsIncorrectDimensionsEvenAtEqualElementCount(string key)
    {
        using Fixture f = new(Dinov2Preset.LargeReg);
        TensorShape shape = f.Weights[key].Shape;
        f.Set(key, shape.Rank == 1 ? new(1, shape.ElementCount) : new(shape.ElementCount));
        Assert.Contains(key, Assert.Throws<InvalidDataException>(() => Dinov2Inventory.Validate(f.Weights, out _)).Message);
    }

    [Fact]
    public void RegisterPositionsDoNotOccupyEntriesInThePositionTable()
    {
        using Fixture f = new(Dinov2Preset.LargeReg);
        f.Set("embeddings.position_embeddings", new(1, 1374, 1024));
        Assert.Throws<InvalidDataException>(() => Dinov2Inventory.Validate(f.Weights, out _));
    }

    [Fact]
    public void RejectsIncompleteOrInconsistentSwiGluWithoutFallingBackToGelu()
    {
        using Fixture f = new(Dinov2Preset.Small);
        f.Linear("encoder.layer.1.mlp.weights_in", 2049, 384);
        f.Linear("encoder.layer.1.mlp.weights_out", 384, 1024);
        Assert.Throws<InvalidDataException>(() => Dinov2Inventory.Validate(f.Weights, out _));
        f.Linear("encoder.layer.1.mlp.weights_in", 2048, 384);
        f.Linear("encoder.layer.1.mlp.weights_out", 384, 1025);
        Assert.Throws<InvalidDataException>(() => Dinov2Inventory.Validate(f.Weights, out _));
        f.Linear("encoder.layer.1.mlp.weights_out", 384, 1024);
        f.Remove("encoder.layer.1.mlp.weights_out.bias");
        Assert.Throws<InvalidDataException>(() => Dinov2Inventory.Validate(f.Weights, out _));
    }

    [Fact]
    public void RejectsRotaryBlocksAndUnrecognizedPatchSizes()
    {
        using Fixture f = new(Dinov2Preset.Base);
        f.Set("encoder.layer.0.attention.q_norm.weight", new(64));
        Assert.Contains("RoPE", Assert.Throws<NotSupportedException>(() => Dinov2Inventory.Validate(f.Weights, out _)).Message);
        f.Remove("encoder.layer.0.attention.q_norm.weight");
        f.Set("embeddings.patch_embeddings.projection.weight", new(768, 3, 16, 16));
        Assert.Throws<NotSupportedException>(() => Dinov2Inventory.Validate(f.Weights, out _));
    }

    private sealed class Fixture : IDisposable
    {
        public Dictionary<string, Tensor> Weights { get; } = new(StringComparer.Ordinal);

        public Fixture(Dinov2Preset preset)
        {
            int h = preset.HiddenSize;
            Set("embeddings.cls_token", new(1, 1, h));
            Set("embeddings.position_embeddings", new(1, 1370, h));
            if (preset.NumRegisterTokens > 0) Set("embeddings.register_tokens", new(1, 4, h));
            Set("embeddings.patch_embeddings.projection.weight", new(h, 3, 14, 14));
            Set("embeddings.patch_embeddings.projection.bias", new(h));
            Set("layernorm.weight", new(h));
            Set("layernorm.bias", new(h));
            for (int i = 0; i < preset.NumLayers; i++)
            {
                string p = $"encoder.layer.{i}.";
                foreach (string part in new[] { "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias", "layer_scale1.lambda1", "layer_scale2.lambda1" })
                    Set(p + part, new(h));
                foreach (string part in new[] { "attention.query", "attention.key", "attention.value", "output.dense" })
                    Linear(p + "attention." + part, h, h);
                if (preset == Dinov2Preset.Giant)
                {
                    Linear(p + "mlp.weights_in", 8192, h);
                    Linear(p + "mlp.weights_out", h, 4096);
                }
                else
                {
                    Linear(p + "mlp.fc1", 4 * h, h);
                    Linear(p + "mlp.fc2", h, 4 * h);
                }
            }
        }

        public void Linear(string key, int output, int input)
        {
            Set(key + ".weight", new(output, input));
            Set(key + ".bias", new(output));
        }

        public void Set(string key, TensorShape shape)
        {
            Remove(key);
            Weights.Add(key, new(shape, DType.F32));
        }

        public void Remove(string key)
        {
            if (Weights.Remove(key, out Tensor? old)) old.Dispose();
        }

        public void Dispose()
        {
            foreach (Tensor tensor in Weights.Values) tensor.Dispose();
        }
    }
}
