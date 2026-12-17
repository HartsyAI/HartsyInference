using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.LLM.Decision.Clef;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>Clef (Qwen3.5) puts text in Unicode normal form C before tokenizing, as its <c>tokenizer.json</c> does; Clef-2 (Qwen4, tiktoken) does not. The same
/// request written with a composed "é" and with "e" plus a combining accent must therefore give identical answers on a Clef release and different ones on a Clef-2 release.</summary>
public sealed class ClefNormalisationTests : IDisposable
{
    private const string Composed = """{"model":"m","state":{"user":"caf\u00e9 order, A\u030a"},"questions":{"ok":{"type":"noul","instructions":"Is it fine?"}}}""";
    private const string Decomposed = """{"model":"m","state":{"user":"cafe\u0301 order, A\u030a"},"questions":{"ok":{"type":"noul","instructions":"Is it fine?"}}}""";

    private readonly string _clef = Path.Combine(Path.GetTempPath(), "clef-nfc-" + Guid.NewGuid().ToString("N"));
    private readonly string _clef2 = Path.Combine(Path.GetTempPath(), "clef2-nfc-" + Guid.NewGuid().ToString("N"));

    public ClefNormalisationTests()
    {
        Directory.CreateDirectory(_clef);
        ClefTinyReleaseTests.WriteRelease(_clef);
        Directory.CreateDirectory(_clef2);
        string fixtures = Path.Combine(AppContext.BaseDirectory, "Fixtures");
        foreach (string file in Directory.GetFiles(Path.Combine(fixtures, "Qwen4", "tiny_ple", "model")))
        {
            File.Copy(file, Path.Combine(_clef2, Path.GetFileName(file)));
        }
        foreach (string file in Directory.GetFiles(Path.Combine(fixtures, "Clef2", "tiny")).Where(static f => !f.EndsWith("answers.json", StringComparison.Ordinal)))
        {
            File.Copy(file, Path.Combine(_clef2, Path.GetFileName(file)));
        }
    }

    public void Dispose()
    {
        Directory.Delete(_clef, recursive: true);
        Directory.Delete(_clef2, recursive: true);
    }

    [Fact]
    public void Clef_AnswersAComposedAndADecomposedStateAlike()
    {
        using CpuBackend backend = new();
        using ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(_clef, backend);

        string a = pipeline.Decide(backend, Composed), b = pipeline.Decide(backend, Decomposed);

        Assert.Equal(a, b);
    }

    [Fact]
    public void Clef2_AnswersAComposedAndADecomposedStateApart()
    {
        using CpuBackend backend = new();
        using ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(_clef2, backend);

        using JsonDocument a = JsonDocument.Parse(pipeline.Decide(backend, Composed)), b = JsonDocument.Parse(pipeline.Decide(backend, Decomposed));

        double pa = a.RootElement.GetProperty("answers").GetProperty("ok").GetProperty("noul").GetDouble();
        double pb = b.RootElement.GetProperty("answers").GetProperty("ok").GetProperty("noul").GetDouble();
        Assert.True(Math.Abs(pa - pb) > 1e-4, $"composed {pa} and decomposed {pb} answered alike, so the text was normalised");
        // The token counts differ too: the decomposed text is more code points and more ids.
        Assert.NotEqual(a.RootElement.GetProperty("usage").GetProperty("input_tokens").GetInt32(), b.RootElement.GetProperty("usage").GetProperty("input_tokens").GetInt32());
    }
}
