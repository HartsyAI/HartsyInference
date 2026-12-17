using System.Reflection;
using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>A tiny Clef-2 release (the tiny Qwen4 trunk of <c>Fixtures/Qwen4/tiny_ple</c> with a 512-id vocabulary, a 32-wide joint head and a byte-level
/// tiktoken tokenizer) opened through <see cref="ClefDecisionPipeline.Open(string, HartsyInference.Core.Backends.IBackend)"/> on the CPU backend. The expected
/// token ids and answers are what the release's own <c>joint_schema_model.py</c> gives for the same files (tests/python-reference/clef2/dump_tiny_clef2.py, torch F32 CPU),
/// so the record encoding, the trunk's last hidden state, the head and the response shape are checked against the release's code. The trunk's own parity
/// rests on the Qwen4 fixtures; the real 105 GB directory was not run.</summary>
public sealed class Clef2TinyReleaseTests : IDisposable
{
    private static readonly string FixtureRoot = Path.Combine(AppContext.BaseDirectory, "Fixtures");

    private readonly string _directory = Path.Combine(Path.GetTempPath(), "clef2-tiny-" + Guid.NewGuid().ToString("N"));
    private readonly JsonDocument _reference;

    public Clef2TinyReleaseTests()
    {
        Directory.CreateDirectory(_directory);
        foreach (string file in Directory.GetFiles(Path.Combine(FixtureRoot, "Qwen4", "tiny_ple", "model")))
        {
            File.Copy(file, Path.Combine(_directory, Path.GetFileName(file)));
        }
        string tiny = Path.Combine(FixtureRoot, "Clef2", "tiny");
        foreach (string name in new[] { "joint_head.safetensors", "joint_head_config.json", "tiktoken.model", "tokenizer_config.json" })
        {
            File.Copy(Path.Combine(tiny, name), Path.Combine(_directory, name));
        }
        _reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(tiny, "clef2_tiny_answers.json")));
    }

    public void Dispose()
    {
        _reference.Dispose();
        if (Directory.Exists(_directory))
        {
            Directory.Delete(_directory, recursive: true);
        }
    }

    [Fact]
    public void Open_AnswersAsTheReleasesPythonDoes()
    {
        using CpuBackend backend = new();
        using ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(_directory, backend);
        int answered = 0, refused = 0;
        foreach (JsonElement c in _reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string request = c.GetProperty("request").GetRawText();
            if (request.Contains("<|im_end|>", StringComparison.Ordinal))
            {
                // The release's python takes this literal in the state as a control id (the ids test below proves our encoder does too); a request may not carry it, so
                // the pipeline refuses it and the answer is not compared.
                Assert.Throws<ArgumentException>(() => pipeline.Decide(backend, request));
                refused++;
                continue;
            }
            string answer = pipeline.Decide(backend, request);

            using JsonDocument got = JsonDocument.Parse(answer);
            AssertSame(c.GetProperty("answer"), got.RootElement, "$." + c.GetProperty("name").GetString());
            answered++;
        }
        Assert.Equal((2, 1), (answered, refused));
    }

    [Fact]
    public void Encode_GivesTheReleasesTokenIdsAndSpans_WithoutNormalisingText()
    {
        GgufTokenizer tokenizer = Qwen4ReleaseTokenizer.Load(_directory, 512);
        foreach (JsonElement c in _reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            int[] expectedIds = [.. c.GetProperty("input_ids").EnumerateArray().Select(static e => e.GetInt32())];

            ClefEncodedRecord record = new ClefRecordEncoder(tokenizer, normalizeNfc: false, refuseControlLiterals: false).Encode(c.GetProperty("request"));

            Assert.Equal(expectedIds, record.InputIds);
            JsonElement[] expectedQuestions = [.. c.GetProperty("questions").EnumerateArray()];
            Assert.Equal(expectedQuestions.Length, record.Questions.Length);
            for (int q = 0; q < expectedQuestions.Length; q++)
            {
                Clef2SpanAssert.Equal(expectedQuestions[q], record.Questions[q]);
            }
        }
    }

    /// <summary>Negative control: the Qwen3.5 encoder's NFC step would change the decomposed text's ids, so the match above has power.</summary>
    [Fact]
    public void Encode_WithNfc_DiffersOnDecomposedText()
    {
        GgufTokenizer tokenizer = Qwen4ReleaseTokenizer.Load(_directory, 512);
        JsonElement decomposed = _reference.RootElement.GetProperty("cases").EnumerateArray().First(static c => c.GetProperty("name").GetString() == "decomposed");

        ClefEncodedRecord normalised = new ClefRecordEncoder(tokenizer, normalizeNfc: true).Encode(decomposed.GetProperty("request"));

        Assert.NotEqual(decomposed.GetProperty("input_ids").EnumerateArray().Select(static e => e.GetInt32()), normalised.InputIds);
    }

    /// <summary>The 35B trunk has no expert offload yet, so a device backend would upload experts until the card is full: refused before any file is opened.</summary>
    [Fact]
    public void Open_OnADeviceBackend_IsRefusedBeforeAnyFileIsOpened()
    {
        IBackend device = DispatchProxy.Create<IBackend, DeviceBackendStub>();

        NotSupportedException ex = Assert.Throws<NotSupportedException>(() => ClefDecisionPipeline.Open(_directory, device));

        Assert.Contains("CPU backend only", ex.Message, StringComparison.Ordinal);
        Directory.Delete(_directory, recursive: true);
        Assert.False(Directory.Exists(_directory));
    }

    /// <summary>Answers the device kind as CUDA and fails any other call: the refusal must not run a backend op.</summary>
    public class DeviceBackendStub : DispatchProxy
    {
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args) =>
            targetMethod?.Name == "get_Device" ? DeviceKind.Cuda() : throw new InvalidOperationException($"backend call {targetMethod?.Name} before the refusal");
    }

    [Fact]
    public void Open_WithoutTheTokenizer_IsRefused()
    {
        File.Delete(Path.Combine(_directory, "tiktoken.model"));
        using CpuBackend backend = new();

        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ClefDecisionPipeline.Open(_directory, backend));

        Assert.Contains("tiktoken.model", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Open_WithAHeadOfTheWrongWidth_IsRefusedAndLeavesNoFileOpen()
    {
        File.WriteAllText(Path.Combine(_directory, "joint_head_config.json"),
            "{\"hidden_size\": 96, \"width\": 32, \"routing_layers\": 2, \"layers\": 2, \"heads\": 4, \"feedforward\": 48}");
        using CpuBackend backend = new();

        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ClefDecisionPipeline.Open(_directory, backend));

        Assert.Contains("96", ex.Message, StringComparison.Ordinal);
        // The shards and the head were mapped before the check; deleting the folder fails on Windows while any is still mapped.
        Directory.Delete(_directory, recursive: true);
        Assert.False(Directory.Exists(_directory));
    }

    [Fact]
    public void Dispose_AfterADecision_ReleasesTheCheckpointFiles()
    {
        using CpuBackend backend = new();
        ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(_directory, backend);
        pipeline.Decide(backend, _reference.RootElement.GetProperty("cases")[0].GetProperty("request").GetRawText());

        pipeline.Dispose();

        Directory.Delete(_directory, recursive: true);
        Assert.False(Directory.Exists(_directory));
    }

    [Fact]
    public void Decide_AfterDispose_Throws()
    {
        using CpuBackend backend = new();
        ClefDecisionPipeline pipeline = ClefDecisionPipeline.Open(_directory, backend);
        pipeline.Dispose();

        Assert.Throws<ObjectDisposedException>(() => pipeline.Decide(backend, _reference.RootElement.GetProperty("cases")[0].GetProperty("request").GetRawText()));
    }

    internal static void AssertSame(JsonElement want, JsonElement got, string path)
    {
        Assert.True(want.ValueKind == got.ValueKind, $"{path}: {want.ValueKind} != {got.ValueKind}");
        switch (want.ValueKind)
        {
            case JsonValueKind.Object:
                Assert.Equal(want.EnumerateObject().Select(static p => p.Name), got.EnumerateObject().Select(static p => p.Name));
                foreach (JsonProperty p in want.EnumerateObject())
                {
                    AssertSame(p.Value, got.GetProperty(p.Name), path + "." + p.Name);
                }
                break;
            case JsonValueKind.Array:
                Assert.Equal(want.GetArrayLength(), got.GetArrayLength());
                for (int i = 0; i < want.GetArrayLength(); i++)
                {
                    AssertSame(want[i], got[i], $"{path}[{i}]");
                }
                break;
            case JsonValueKind.Number when want.TryGetInt64(out long wantInt) && got.TryGetInt64(out long gotInt) && path.Contains(".usage", StringComparison.Ordinal):
                Assert.True(wantInt == gotInt, $"{path}: {gotInt} != {wantInt}");
                break;
            case JsonValueKind.Number:
                double delta = Math.Abs(want.GetDouble() - got.GetDouble());
                Assert.True(delta <= 1e-4 + 1e-12, $"{path}: {got.GetDouble()} vs {want.GetDouble()}");
                break;
            default:
                Assert.Equal(want.GetRawText(), got.GetRawText());
                break;
        }
    }
}
