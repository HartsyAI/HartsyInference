using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.LLM.Generation;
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

    private sealed class Fixture : IDisposable
    {
        internal string Path { get; } = System.IO.Path.Combine(System.IO.Path.GetTempPath(), $"{Guid.NewGuid():N}.gguf");

        internal Fixture(int rows)
        {
            using Tensor embed = new(new TensorShape(257, 32), DType.Q4_1);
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

        internal void AssertReleased()
        {
            Assert.Equal(2, _attempts.Count);
            Assert.Equal(0, LiveBytes);
        }

        public void Dispose()
        {
            Tensor.LifetimeProbe = null;
            foreach (Tensor tensor in _attempts) tensor.Dispose();
        }
    }
}
