using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Looped;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Engine.Tests.Placement;

/// <summary>Keep strong references to the real converted tensors so a finalizer cannot mask failed rollback.</summary>
[Collection(GlobalLogSink.Name)]
public sealed class GgufConversionLifetimeTests
{
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SecondConversionFailureReleasesFirstEvenWithoutATransformer(bool tensorParallel)
    {
        using Fixture fixture = new(96);
        using Conversions probe = new(failAt: 2);
        OutOfMemoryException error = Assert.Throws<OutOfMemoryException>(() =>
        {
            using IDisposable model = tensorParallel
                ? GgufLanguageModel.LoadForTensorParallel(fixture.Path)
                : GgufLanguageModel.Load(fixture.Path, dequantizeToF32: true);
        });
        Assert.Same(probe.Failure, error);
        probe.AssertReleased();
    }

    [Theory]
    [InlineData(32)]
    [InlineData(64)]
    public void TruncatedFusedProjectionReleasesAllConversions(int rows)
    {
        using Fixture fixture = new(rows);
        using Conversions probe = new();
        HartsyInferenceException error = Assert.Throws<HartsyInferenceException>(() =>
            GgufLanguageModel.LoadForTensorParallel(fixture.Path));
        Assert.Contains("Row slice", error.Message);
        probe.AssertReleased();
    }

    [Fact]
    public void FusedConversionSurvivesViewsAndIsReleasedWithCheckpoint()
    {
        using Fixture fixture = new(96);
        using Conversions probe = new();
        using GgufLanguageModel.TpCheckpoint checkpoint = GgufLanguageModel.LoadForTensorParallel(fixture.Path);
        Tensor query = checkpoint.Weights["model.layers.0.self_attn.q_proj.weight"];
        Assert.Equal(0, query.OwnedHostBytes);
        Assert.Equal(32 * 32, query.AsReadOnlySpan<float>().Length);
        Assert.Equal((257 + 96) * 32 * sizeof(float), probe.LiveBytes);
        checkpoint.Dispose();
        checkpoint.Dispose();
        Assert.Throws<ObjectDisposedException>(() => { _ = query.AsReadOnlySpan<float>().Length; });
        probe.AssertReleased();
    }

    [Fact]
    public void MissingFinalNormReleasesEmbeddingWidenedAfterCheckpointPreparation()
    {
        using Fixture fixture = new(96, packedEmbedding: true);
        using Conversions probe = new();
        KeyNotFoundException error = Assert.Throws<KeyNotFoundException>(() => GgufLanguageModel.Load(fixture.Path));
        Assert.Contains("model.norm.weight", error.Message);
        probe.AssertReleased(); // The split parent and the host-only F32 embedding.
    }

    [Fact]
    public void DirectDisposeReleasesBothFusionsOverMappedWeights()
    {
        using CpuReplacementTests.Fixture fixture = new(false, true, checkpointOnly: true);
        using Conversions probe = new();
        using GgufLanguageModel model = GgufLanguageModel.Load(fixture.Path);
        Assert.Equal((32 + 16 + 16 + 2 * 64) * 32 * sizeof(float), probe.LiveBytes);
        model.Dispose();
        model.Dispose();
        probe.AssertReleased();
    }

    [Fact]
    public void DirectDisposeReleasesUntiedEmbeddingAndInvalidatesConvertedExpertViews()
    {
        using CpuReplacementTests.Fixture fixture = new(true, false, granite: true, checkpointOnly: true);
        using Conversions probe = new();
        using GgufLanguageModel model = GgufLanguageModel.Load(fixture.Path, dequantizeToF32: true);
        Tensor table = model.Transformer.EmbeddingTable!;
        Assert.Equal(257 * 32 * sizeof(float), table.OwnedHostBytes);
        Tensor[] experts = [.. model.Transformer.EnumerateWeights().Where(t => !t.OwnsMemory && t.ElementCount == 64 * 32)];
        Assert.Equal(9, experts.Length);
        foreach (Tensor expert in experts) Assert.Equal(64 * 32, expert.AsReadOnlySpan<float>().Length);
        model.Dispose();
        model.Dispose();
        Assert.Equal(0, probe.LiveBytes);
        foreach (Tensor expert in experts)
            Assert.Throws<ObjectDisposedException>(() => { _ = expert.AsReadOnlySpan<float>().Length; });
    }

    [Fact]
    public void LoopedDisposeReleasesWidenedEmbeddingAndProjectionsAlongsideBakedCopies()
    {
        string path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");
        try
        {
            using (GgufWriter writer = new(path))
            {
                writer.SetMetadata("general.architecture", "dory");
                writer.SetMetadata("dory.block_count", 1u);
                writer.SetMetadata("dory.embedding_length", 32u);
                writer.SetMetadata("dory.attention.head_count", 2u);
                writer.SetMetadata("dory.attention.key_length", 16u);
                writer.SetMetadata("dory.feed_forward_length", 64u);
                writer.SetMetadata("dory.input_layer_count", 0u);
                writer.SetMetadata("dory.recurrent_layer_count", 1u);
                writer.SetMetadata("dory.output_layer_count", 0u);
                writer.SetMetadata("dory.num_loops", 2u);
                writer.SetMetadata("dory.layer_pattern", "*");
                writer.SetMetadata("dory.rope.profile", new[] { 1 });
                writer.SetMetadata("tokenizer.ggml.model", "llama");
                writer.SetMetadata("tokenizer.ggml.tokens", new[] { "<unk>", "a" });
                writer.SetMetadata("tokenizer.ggml.scores", new[] { 0f, 1f });
                void Add(string key, params long[] shape)
                {
                    TensorShape dims = new(shape);
                    writer.AddTensor(key, dims, DType.F16, () => new Tensor(dims, DType.F16));
                }
                Add("token_embd.weight", 2, 32);
                Add("output.weight", 2, 32);
                Add("output_scale.weight", 2);
                foreach (string name in new[] { "attn_q", "attn_k", "attn_v", "attn_output", "attn_gate" })
                    Add($"blk.0.{name}.weight", 32, 32);
                foreach (string name in new[] { "residual_alpha", "attn_qk_scale", "attn_gate_scale" })
                    Add($"blk.0.{name}.weight", 32);
                writer.Flush();
            }
            using Conversions probe = new();
            using LoopedLanguageModel model = LoopedLanguageModel.Load(path, dequantizeToF32: true);
            Tensor head = model.Transformer.EnumerateWeights().First();
            Assert.Equal(2 * 32 * sizeof(float), head.OwnedHostBytes);
            Assert.True(probe.LiveBytes > 5 * 32 * 32 * sizeof(float));
            model.Dispose();
            model.Dispose();
            Assert.Equal(0, probe.LiveBytes);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void TokenizerFailureReleasesBothFusedProjections()
    {
        using CpuReplacementTests.Fixture fixture = new(false, true, checkpointOnly: true, omitTokenizer: true);
        using Conversions probe = new();
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => GgufLanguageModel.Load(fixture.Path));
        Assert.Contains("tokenizer.ggml.tokens", error.Message);
        probe.AssertReleased();
    }

    [Fact]
    public void GateUpFailureReleasesFusedQkv()
    {
        using CpuReplacementTests.Fixture fixture = new(false, true, checkpointOnly: true);
        using Conversions probe = new(failAt: 2);
        OutOfMemoryException error = Assert.Throws<OutOfMemoryException>(() => GgufLanguageModel.Load(fixture.Path));
        Assert.Same(probe.Failure, error);
        probe.AssertReleased();
    }

    [Fact]
    public void FailedSourceReadReleasesHalfCopiedProjectionAndPreservesInputs()
    {
        using Tensor first = new(new TensorShape(2, 32), DType.F32);
        using Tensor second = new(new TensorShape(2, 32), DType.F32);
        first.AsSpan<float>()[0] = 17f;
        using Conversions probe = new(failAt: 2);
        OutOfMemoryException error = Assert.Throws<OutOfMemoryException>(() => ProjectionOps.ConcatRows(first, second));
        Assert.Same(probe.Failure, error);
        probe.AssertReleased();
        Assert.Equal(17f, first.AsReadOnlySpan<float>()[0]);
        Assert.Equal(64, second.AsSpan<float>().Length);
    }

    [Fact]
    public void IncompatibleProjectionsFailBeforeMaterialization()
    {
        using Tensor weight = new(new TensorShape(2, 32), DType.F32);
        using Tensor narrow = new(new TensorShape(2, 16), DType.F32);
        using Tensor bias = new(new TensorShape(2), DType.F32);
        using Tensor half = new(weight.Shape, DType.F16);
        using Tensor huge = new(new TensorShape(long.MaxValue / 128, 32), DType.F32);
        using Conversions probe = new(failAt: 1);
        Assert.Throws<ArgumentException>(() => ProjectionOps.ConcatRows(weight, narrow));
        Assert.Throws<ArgumentException>(() => ProjectionOps.ConcatRows(weight, bias));
        Assert.Throws<ArgumentException>(() => ProjectionOps.ConcatRows(weight, half));
        Assert.Throws<OverflowException>(() => ProjectionOps.ConcatRows(weight, huge));
        probe.AssertReleased(0);
    }

    private sealed class Fixture : IDisposable
    {
        internal string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");

        internal Fixture(int rows, bool packedEmbedding = false)
        {
            using Tensor embed = new(new TensorShape(257, 32), packedEmbedding ? DType.Q8_0 : DType.Q4_1);
            using Tensor projection = new(new TensorShape(rows, 32), DType.Q4_1);
            using GgufWriter writer = new(Path);
            writer.SetMetadata("general.architecture", "phi3");
            writer.SetMetadata("phi3.block_count", 1u);
            writer.SetMetadata("phi3.embedding_length", 32u);
            writer.SetMetadata("phi3.attention.head_count", 2u);
            writer.SetMetadata("phi3.feed_forward_length", 64u);
            writer.SetMetadata("tokenizer.ggml.model", "llama");
            writer.SetMetadata("tokenizer.ggml.tokens", new[] { "<unk>", "a" });
            writer.SetMetadata("tokenizer.ggml.scores", new[] { 0f, 1f });
            writer.AddTensor("token_embd.weight", embed);
            writer.AddTensor("blk.0.attn_qkv.weight", projection);
            writer.Flush();
        }

        public void Dispose() => File.Delete(Path);
    }

    private sealed class Conversions : TensorLifetimeProbe, IDisposable
    {
        private readonly int _thread = Environment.CurrentManagedThreadId;
        private readonly int _failAt;
        private readonly List<Tensor> _attempts = [];
        internal long LiveBytes => _attempts.Sum(t => t.OwnedHostBytes);
        internal OutOfMemoryException Failure { get; } = new("Injected GGUF conversion failure");

        internal Conversions(int failAt = 0)
        {
            _failAt = failAt;
            Assert.Null(Tensor.LifetimeProbe);
            Tensor.LifetimeProbe = this;
        }

        public override void OnCreated(Tensor tensor) { }

        public override void OnMaterializing(Tensor tensor)
        {
            if (Environment.CurrentManagedThreadId != _thread || tensor.DType != DType.F32) return;
            _attempts.Add(tensor);
            if (_attempts.Count == _failAt) throw Failure;
        }

        public override void OnDisposed(Tensor tensor, bool alreadyDisposed) { }

        internal void AssertReleased(int expectedAttempts = 2)
        {
            Assert.Equal(expectedAttempts, _attempts.Count);
            Assert.Equal(0, LiveBytes);
        }

        public void Dispose()
        {
            Tensor.LifetimeProbe = null;
            foreach (Tensor tensor in _attempts) tensor.Dispose();
        }
    }
}
