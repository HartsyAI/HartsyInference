using HartsyInference.LLM.Decision;
using System.Text;
using System.Text.Json;
using HartsyInference.LLM.Decision.Nemotron;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Nemotron;

/// <summary>The numbers of <c>Question.answer</c> in <c>transformers.decision</c>, worked by hand.</summary>
public sealed class NemotronDecisionAnswersTests
{
    private static JsonElement Value(string json)
    {
        using JsonDocument doc = JsonDocument.Parse(json);
        return doc.RootElement.Clone();
    }

    private static NemotronDecisionQuestion Question(string type, string[] options, string[] descriptions) =>
        new("q", type, Value("\"instruction\""), options, [.. descriptions.Select(d => Value(JsonSerializer.Serialize(d)))]);

    private static JsonElement Answer(NemotronDecisionQuestion q, double[] probabilities)
    {
        using MemoryStream stream = new();
        using (Utf8JsonWriter writer = new(stream))
        {
            NemotronDecisionAnswers.Write(writer, q, probabilities);
        }
        return Value(Encoding.UTF8.GetString(stream.ToArray()));
    }

    [Fact]
    public void Probabilities_AreASoftmaxOfTheTemperedLogits()
    {
        double[] p = DecisionMath.Softmax([1f, 2f, 3f], 1.0);
        Assert.Equal(1.0, p.Sum(), 12);
        Assert.Equal(Math.Exp(-2) / (Math.Exp(-2) + Math.Exp(-1) + 1), p[0], 12);
        double[] hot = DecisionMath.Softmax([0f, 2f], 2.0);
        Assert.Equal(1 / (1 + Math.E), hot[0], 12);
    }

    [Fact]
    public void ABoolean_ReportsTheProbabilityOfTrue()
    {
        JsonElement answer = Answer(Question("noul", ["false", "true"], ["no", "yes"]), [0.25, 0.75]);
        Assert.Equal("noul", answer.GetProperty("type").GetString());
        Assert.Equal(0.75, answer.GetProperty("noul").GetDouble());
        Assert.False(answer.TryGetProperty("confidence", out _));
    }

    [Fact]
    public void AChoice_ReportsTheBestOptionAndAConfidenceAboveUniform()
    {
        JsonElement answer = Answer(Question("choice", ["billing", "ops"], ["a", "b"]), [0.7, 0.3]);
        Assert.Equal("billing", answer.GetProperty("choice").GetString());
        // (0.7 - 1/2) / (1 - 1/2)
        Assert.Equal(0.4, answer.GetProperty("confidence").GetDouble(), 12);
        Assert.Equal(0.3, answer.GetProperty("probabilities").GetProperty("ops").GetDouble());
    }

    [Fact]
    public void AChoiceTie_TakesTheFirstOption()
    {
        JsonElement answer = Answer(Question("choice", ["x", "y", "z"], ["", "", ""]), [0.4, 0.4, 0.2]);
        Assert.Equal("x", answer.GetProperty("choice").GetString());
    }

    [Fact]
    public void AScore_ReportsTheExpectedLevelAndAConfidenceFromTheDistanceToTheBestLevel()
    {
        double[] p = [0.1, 0.2, 0.7];
        JsonElement answer = Answer(Question("score", ["0", "1", "2"], ["low", "mid", "high"]), p);
        Assert.Equal(0.2 + 1.4, answer.GetProperty("score").GetDouble(), 12);
        // distance = 0.1*2 + 0.2*1 = 0.4; uniform distance = (1 + 0 + 1) / 3
        Assert.Equal(1 - 0.4 / (2.0 / 3), answer.GetProperty("confidence").GetDouble(), 12);
        Assert.Equal("high", answer.GetProperty("legend").GetProperty("2").GetString());
        Assert.Equal(0.1, answer.GetProperty("probabilities").GetProperty("0").GetDouble());
    }

    [Fact]
    public void ADescriptionThatIsNotAString_IsKeptAsWritten()
    {
        NemotronDecisionQuestion q = new("q", "score", Value("\"i\""), ["0", "1"], [Value("{\"n\":1}"), Value("null")]);
        JsonElement answer = Answer(q, [0.5, 0.5]);
        Assert.Equal(1, answer.GetProperty("legend").GetProperty("0").GetProperty("n").GetInt32());
        Assert.Equal(JsonValueKind.Null, answer.GetProperty("legend").GetProperty("1").ValueKind);
    }
}
