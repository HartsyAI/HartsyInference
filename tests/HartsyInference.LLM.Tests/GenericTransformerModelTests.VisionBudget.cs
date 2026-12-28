using System.Reflection;
using System.Runtime.ExceptionServices;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Multimodal;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests;

public sealed unsafe partial class GenericTransformerModelTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void VisionGenerationDoesNotProjectPastTokenBudget(int budget)
    {
        Fixture fixture = new(917);
        using GgufLanguageModel model = GgufLanguageModel.FromWeights(fixture.Cfg, fixture.Model, new VisionBudgetTokenizer(),
            new RawCompletionTemplate(), fixture);
        using MockVision vision = new();
        using Tensor pixels = new(new TensorShape(1, 3, 2, 2), DType.F32);
        IBackend backend = DispatchProxy.Create<IBackend, LogitCounter>();
        LogitCounter recorder = (LogitCounter)backend;
        recorder.Target = fixture.Backend;

        MultimodalGenerator generator = new(model, vision, backend);
        VisionGeneration result = generator.Generate(pixels, "Question.", budget, SamplingOptions.Default with { Greedy = true },
            CancellationToken.None);

        Assert.Equal(budget, result.Tokens);
        Assert.Equal(budget, recorder.Projections);
        Assert.False(result.StoppedOnToken);
        Assert.Equal(new string('2', budget), result.Text);
    }

    [Fact]
    public void VisionCancellationAfterEncodingPreventsPrefill()
    {
        Fixture fixture = new(917);
        using GgufLanguageModel model = GgufLanguageModel.FromWeights(fixture.Cfg, fixture.Model, new VisionBudgetTokenizer(),
            new RawCompletionTemplate(), fixture);
        using CancellationTokenSource cancelled = new();
        using MockVision vision = new(cancelled.Cancel);
        using Tensor pixels = new(new TensorShape(1, 3, 2, 2), DType.F32);
        IBackend backend = DispatchProxy.Create<IBackend, LogitCounter>();
        LogitCounter recorder = (LogitCounter)backend;
        recorder.Target = fixture.Backend;
        MultimodalGenerator generator = new(model, vision, backend);

        Assert.Throws<OperationCanceledException>(() => generator.Generate(pixels, "Question.", 2, null, cancelled.Token));
        Assert.Equal(0, recorder.Projections);
    }

    private sealed class MockVision(Action? onEncode = null) : IVlmImageEncoder
    {
        public int TokensPerImage => 1;
        public int ImageSize => 2;
        public float[] ImageMean => [0, 0, 0];
        public float[] ImageStd => [1, 1, 1];
        public string Family => "fixture";
        public Tensor Encode(IBackend backend, Tensor pixelValues)
        {
            onEncode?.Invoke();
            return Ones(16).IntoShape(new TensorShape(1, 1, 16));
        }

        public void Dispose() { }
    }

    private sealed class VisionBudgetTokenizer : ILlmTokenizer
    {
        public int[] EncodeOrdinary(string text) => [1];
        public int[] Encode(string text, bool addSpecial) => EncodeOrdinary(text);
        public string Decode(IReadOnlyList<int> ids) => string.Concat(ids);
        public int? SpecialId(string token) => null;
        public int? BosId => null;
        public int? EosId => 23;
        public IReadOnlyList<int> StopIds => [23];
        public string? BosToken => null;
        public string? EosToken => null;
    }

    /// <summary>Replays the CPU backend with deterministic vocabulary logits and counts each projection.</summary>
    public class LogitCounter : DispatchProxy
    {
        public IBackend Target { get; set; } = null!;
        public int Projections { get; private set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            if (targetMethod!.Name == nameof(IBackend.Linear) && args![0] is Tensor output && output.Shape[output.Shape.Rank - 1] == 24)
            {
                Projections++;
                output.AsSpan<float>().Clear();
                output.AsSpan<float>()[2] = 1;
                return null;
            }
            try
            {
                return targetMethod.Invoke(Target, args);
            }
            catch (TargetInvocationException ex) when (ex.InnerException is not null)
            {
                ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                throw;
            }
        }
    }
}
