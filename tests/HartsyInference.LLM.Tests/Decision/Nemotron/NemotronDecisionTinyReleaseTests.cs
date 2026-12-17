using System.Text;
using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Decision.Nemotron;
using HartsyInference.Tests;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Nemotron;

/// <summary>A tiny random release folder (one 16-wide layer, a byte-level tokenizer of 256 symbols plus six control tokens) opened through
/// <see cref="NemotronDecisionPipeline.Open"/>: what the full-size checkpoint tests cannot cover cheaply. Cancellation between questions, the refusal of a read past the unscaled positions
/// before anything is scored, the label rows the answers are read from, and the refusal of a repeated JSON key.</summary>
public sealed class NemotronDecisionTinyReleaseTests : IDisposable
{
    private const int Hidden = NemotronTinyRelease.Hidden;
    private const int Vocab = NemotronTinyRelease.Vocab;
    private const int Unscaled = NemotronTinyRelease.Unscaled;

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "nemotron-tiny-" + Guid.NewGuid().ToString("N"));

    public NemotronDecisionTinyReleaseTests() => Directory.CreateDirectory(_directory);

    public void Dispose() => Directory.Delete(_directory, recursive: true);

    private void WriteRelease(Tensor? head = null, bool fp8Query = false) => NemotronTinyRelease.Write(_directory, head, fp8Query);

    private static string Request(params string[] questions)
    {
        StringBuilder sb = new("""{"state":"a short state","questions":{""");
        for (int i = 0; i < questions.Length; i++)
        {
            if (i > 0) sb.Append(',');
            sb.Append($"\"q{i}\":{{\"type\":\"noul\",\"instructions\":{JsonSerializer.Serialize(questions[i])}}}");
        }
        return sb.Append("}}").ToString();
    }

    [Fact]
    public void ALongSecondQuestion_IsRefusedBeforeTheFirstIsScored()
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        int scored = 0;

        ArgumentException ex = Assert.Throws<ArgumentException>(() =>
            pipeline.Decide(new CpuBackend(), Request("short", new string((char)120, Unscaled + 100)), CancellationToken.None, _ => scored++));

        Assert.Equal(0, scored);
        Assert.Contains("q1", ex.Message, StringComparison.Ordinal);
        Assert.Contains($"{Unscaled}", ex.Message, StringComparison.Ordinal);
        Assert.Contains($"longer than {Unscaled}, the most this model reads", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ARequestWithinTheLimit_IsScoredQuestionByQuestion()
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        List<int> order = [];

        string answer = pipeline.Decide(new CpuBackend(), Request("one", "two"), CancellationToken.None, order.Add);

        Assert.Equal([0, 1], order);
        using JsonDocument doc = JsonDocument.Parse(answer);
        Assert.Equal(["q0", "q1"], doc.RootElement.GetProperty("answers").EnumerateObject().Select(static p => p.Name).ToArray());
    }

    [Fact]
    public void Cancelling_AfterTheFirstQuestion_StopsBeforeTheSecondIsScored()
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        using CancellationTokenSource cts = new();
        List<int> scored = [];

        Assert.Throws<OperationCanceledException>(() => pipeline.Decide(new CpuBackend(), Request("one", "two", "three"), cts.Token, i =>
        {
            scored.Add(i);
            cts.Cancel();
        }));

        Assert.Equal([0], scored);
    }

    [Fact]
    public void ACancelledToken_ScoresNothing()
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        using CancellationTokenSource cts = new();
        cts.Cancel();
        int scored = 0;

        Assert.ThrowsAny<OperationCanceledException>(() => pipeline.Decide(new CpuBackend(), Request("one"), cts.Token, _ => scored++));

        Assert.Equal(0, scored);
    }

    /// <summary>Answers a three-option choice question on a release whose <c>lm_head</c> rows for the labels A, B and C are <paramref name="a"/>, <paramref name="b"/> and zero (every other row is zero).</summary>
    private (double First, double Second, double Third) ChoiceProbabilities(float[] a, float[] b)
    {
        Tensor head = new(new TensorShape(Vocab, Hidden), DType.F32);
        Span<float> rows = head.AsSpan<float>();
        for (int j = 0; j < Hidden; j++)
        {
            rows['A' * Hidden + j] = a[j];
            rows['B' * Hidden + j] = b[j];
        }
        WriteRelease(head);
        head.Dispose();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        string choice = """{"state":"s","questions":{"q":{"type":"choice","instructions":"which","criteria":{"first":"x","second":"y","third":"z"}}}}""";
        using JsonDocument doc = JsonDocument.Parse(pipeline.Decide(new CpuBackend(), choice, CancellationToken.None));
        JsonElement p = doc.RootElement.GetProperty("answers").GetProperty("q").GetProperty("probabilities");
        return (p.GetProperty("first").GetDouble(), p.GetProperty("second").GetDouble(), p.GetProperty("third").GetDouble());
    }

    [Fact]
    public void TheLabelRows_AreTheOnesOfTheLabelTokens_InTheOrderOfTheOptions()
    {
        // Rows A and B of lm_head are +v and -v, row C and every other row zero: the options' logits are +s, -s and 0 whatever the trunk computes, so first * second = third^2.
        Random rng = new(11);
        float[] v = [.. Enumerable.Range(0, Hidden).Select(_ => (float)(rng.NextDouble() + 0.5))];
        float[] minusV = [.. v.Select(static x => -x)];

        (double first, double second, double third) = ChoiceProbabilities(v, minusV);
        Assert.Equal(third * third, first * second, 3);
        Assert.Equal(1.0, first + second + third, 3);
        // With the rows exchanged the first and second options exchange their probabilities, and the zero row keeps its own: A is the first option, B the second, C the third.
        (double swappedFirst, double swappedSecond, double swappedThird) = ChoiceProbabilities(minusV, v);
        Assert.True(Math.Abs(first - second) > 1e-3, $"the readout must be told the rows apart: {first} against {second}");
        Assert.Equal(second, swappedFirst, 6);
        Assert.Equal(first, swappedSecond, 6);
        Assert.Equal(third, swappedThird, 6);
        // Rows that are all zero give three equal options.
        (double zeroFirst, double zeroSecond, double zeroThird) = ChoiceProbabilities(new float[Hidden], new float[Hidden]);
        Assert.Equal(1.0 / 3, zeroFirst, 6);
        Assert.Equal(1.0 / 3, zeroSecond, 6);
        Assert.Equal(1.0 / 3, zeroThird, 6);
    }

    [Fact]
    public void EveryFp8Projection_IsKeptOffTheNativeFp8Gemm_AndNothingElseIs()
    {
        WriteRelease(fp8Query: true);
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);

        Tensor[] fp8 = [.. pipeline.LoadedWeights.Values.Where(static t => t.DType == DType.F8E4M3)];
        Assert.NotEmpty(fp8);
        Assert.All(fp8, static t => Assert.True(t.SkipNativeFp8Gemm));
        Assert.All(pipeline.LoadedWeights.Values.Where(static t => t.DType != DType.F8E4M3), static t => Assert.False(t.SkipNativeFp8Gemm));
    }

    [Fact]
    public void ALabelThatIsNotOneToken_IsRefusedWhenTheReleaseIsOpened()
    {
        WriteRelease();
        File.WriteAllText(Path.Combine(_directory, "decision.json"), NemotronTinyRelease.DecisionJson().Replace("\"noul\":[\"A\",\"B\"]", "\"noul\":[\"A\",\"" + ((char)0x100) + ((char)0x101) + "\"]"));

        Assert.ThrowsAny<Exception>(() => NemotronDecisionPipeline.Open(_directory));
    }

    [Theory]
    [InlineData("""{"state":"s","questions":{"q":{"type":"choice","instructions":"i","criteria":{"a":"x","a":"y"}}}}""")]
    [InlineData("""{"state":"s","questions":{"q":{"type":"noul","instructions":"i"},"q":{"type":"noul","instructions":"j"}}}""")]
    [InlineData("""{"state":{"k":1,"k":2},"questions":{"q":{"type":"noul","instructions":"i"}}}""")]
    [InlineData("""{"state":[{"deep":{"k":1,"k":2}}],"questions":{"q":{"type":"noul","instructions":"i"}}}""")]
    public void ARepeatedJsonKey_IsRefusedBeforeAnythingIsRead(string request)
    {
        WriteRelease();
        using NemotronDecisionPipeline pipeline = NemotronDecisionPipeline.Open(_directory);
        int scored = 0;

        ArgumentException ex = Assert.Throws<ArgumentException>(() => pipeline.Decide(new CpuBackend(), request, CancellationToken.None, _ => scored++));

        Assert.Equal(0, scored);
        Assert.Contains("twice", ex.Message, StringComparison.Ordinal);
    }
}
