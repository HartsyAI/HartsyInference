using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Qwen4;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.LLM.Tests.Decision.Clef;

/// <summary>The <c>clef2</c> GGUF route on a tiny file laid out like the real converter's (<see cref="Clef2TinyGguf"/>): the head read back from its <c>dec.*</c> and <c>decision.*</c>
/// tensors equals the release's head tensor for tensor, the tokenizer read from the file gives the release's ids, and the pipeline opened on the file answers as the release's own
/// python does on the same requests (the expected answers of <c>Fixtures/Clef2/tiny/clef2_tiny_answers.json</c>). The real 33 GB file's head and tokenizer are checked by the
/// env-gated tests that name <c>CLEF2_GGUF</c>.</summary>
public sealed class Clef2GgufTests : IDisposable
{
    private readonly string _directory = Path.Combine(Path.GetTempPath(), "clef2-gguf-" + Guid.NewGuid().ToString("N"));
    private readonly JsonDocument _reference;
    private string? _gguf;

    public Clef2GgufTests()
    {
        Directory.CreateDirectory(_directory);
        _reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(Clef2TinyGguf.ReleaseFixtures, "clef2_tiny_answers.json")));
    }

    public void Dispose()
    {
        _reference.Dispose();
        Directory.Delete(_directory, recursive: true);
    }

    private string Gguf => _gguf ??= Clef2TinyGguf.Build(Path.Combine(_directory, "tiny-clef2.gguf"));

    [Fact]
    public void Head_ReadFromTheFile_EqualsTheReleasesHeadTensorForTensor()
    {
        using GgufModelLoader.LoadedGgufModel file = GgufModelLoader.Load(Gguf);
        using SafeTensorsLoader release = new();
        release.Load(Path.Combine(Clef2TinyGguf.ReleaseFixtures, "joint_head.safetensors"));

        using ClefGgufHead head = ClefGgufHead.Read(file.Metadata, file.Weights);

        Assert.Equal((64, 32, 2, 2, 4, 48), (head.Config.HiddenSize, head.Config.Width, head.Config.RoutingLayers, head.Config.Layers, head.Config.Heads, head.Config.Feedforward));
        string[] scalars = ["prior_logit_scale", "joint_logit_scale", "residual_gate"];
        foreach (string name in release.Descriptors.Keys.Where(k => !scalars.Contains(k)))
        {
            using Tensor want = release.GetTensor(name).CastTo(DType.F32);
            Assert.True(head.Weights.TryGetValue(name, out Tensor? got), $"head has no '{name}'");
            Assert.Equal(want.Shape.ToString(), got!.Shape.ToString());
            Assert.True(want.AsReadOnlySpan<float>().SequenceEqual(got.AsReadOnlySpan<float>()), $"'{name}' differs");
        }
        Assert.Equal(release.Descriptors.Keys.Count() - scalars.Length, head.Weights.Count);
        float Value(string name)
        {
            using Tensor t = release.GetTensor(name).CastTo(DType.F32);
            return t.AsReadOnlySpan<float>()[0];
        }
        Assert.Equal(MathF.Exp(MathF.Min(Value("prior_logit_scale"), MathF.Log(100f))), head.PriorScale);
        Assert.Equal(MathF.Exp(MathF.Min(Value("joint_logit_scale"), MathF.Log(100f))), head.JointScale);
        Assert.Equal(1f / (1f + MathF.Exp(-Value("residual_gate"))), head.Gate);
    }

    /// <summary>The two packed types of the real file's head: a Q8_0 matrix and a BF16 matrix are widened to F32 as the dequantizer / the cast give them, and every other tensor is
    /// still the release's.</summary>
    [Fact]
    public void PackedHeadMatrices_AreWidenedToTheDequantizedValues()
    {
        string path = Clef2TinyGguf.Build(Path.Combine(_directory, "tiny-clef2-packed.gguf"), packedHead: true);
        using GgufModelLoader.LoadedGgufModel file = GgufModelLoader.Load(path);
        using SafeTensorsLoader release = new();
        release.Load(Path.Combine(Clef2TinyGguf.ReleaseFixtures, "joint_head.safetensors"));
        Assert.Equal(DType.Q8_0, file.Weights["decision.proj_global.weight"].DType);
        Assert.Equal(DType.BF16, file.Weights["dec.blk.2.ffn_up.weight"].DType);

        using ClefGgufHead head = ClefGgufHead.Read(file.Metadata, file.Weights);

        using Tensor global = release.GetTensor("global_projection.weight").CastTo(DType.F32);
        using Tensor q8 = GgufQuantizer.Quantize(global, DType.Q8_0);
        using Tensor wantQ8 = GgufDequantizer.Dequantize(q8, DType.F32);
        using Tensor up = release.GetTensor("layers.0.linear1.weight").CastTo(DType.F32);
        using Tensor wantBf16 = up.CastTo(DType.BF16).CastTo(DType.F32);
        Assert.Equal(global.Shape.ToString(), head.Weights["global_projection.weight"].Shape.ToString());
        Assert.True(wantQ8.AsReadOnlySpan<float>().SequenceEqual(head.Weights["global_projection.weight"].AsReadOnlySpan<float>()), "the Q8_0 matrix differs from its dequantization");
        Assert.False(global.AsReadOnlySpan<float>().SequenceEqual(head.Weights["global_projection.weight"].AsReadOnlySpan<float>()), "the Q8_0 matrix should differ from F32");
        Assert.Equal(up.Shape.ToString(), head.Weights["layers.0.linear1.weight"].Shape.ToString());
        Assert.True(wantBf16.AsReadOnlySpan<float>().SequenceEqual(head.Weights["layers.0.linear1.weight"].AsReadOnlySpan<float>()), "the BF16 matrix differs from its widening");
        using Tensor other = release.GetTensor("layers.1.linear1.weight").CastTo(DType.F32);
        Assert.True(other.AsReadOnlySpan<float>().SequenceEqual(head.Weights["layers.1.linear1.weight"].AsReadOnlySpan<float>()));
    }

    [Fact]
    public void Encode_WithTheFilesTokenizer_GivesTheReleasesTokenIdsAndSpans()
    {
        using GgufModelLoader.LoadedGgufModel file = GgufModelLoader.Load(Gguf);
        GgufTokenizer tokenizer = Qwen4GgufTokenizer.Load(file.Metadata);
        foreach (JsonElement c in _reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            int[] expectedIds = [.. c.GetProperty("input_ids").EnumerateArray().Select(static e => e.GetInt32())];

            ClefEncodedRecord record = new ClefRecordEncoder(tokenizer, normalizeNfc: false, refuseControlLiterals: false).Encode(c.GetProperty("request"));

            Assert.Equal(expectedIds, record.InputIds);
        }
    }

    /// <summary>The release names every unused slot <c>&lt;|reserved_token_N|&gt;</c> and reads it as a control token; the file writes the slot as <c>[PAD&lt;id&gt;]</c> of the unused
    /// type. Read back, it is the release's token: one id, and a request that carries it is refused.</summary>
    [Fact]
    public void UnusedSlots_AreTheReleasesReservedControlTokens()
    {
        using GgufModelLoader.LoadedGgufModel file = GgufModelLoader.Load(Gguf);
        GgufTokenizer tokenizer = Qwen4GgufTokenizer.Load(file.Metadata);
        GgufTokenizer release = Qwen4ReleaseTokenizer.Load(Clef2TinyGguf.ReleaseFixtures, Clef2TinyGguf.VocabSize);

        Assert.Equal(release.Encode("a<|reserved_token_300|>b", addSpecial: true), tokenizer.Encode("a<|reserved_token_300|>b", addSpecial: true));
        Assert.Contains(300, tokenizer.Encode("a<|reserved_token_300|>b", addSpecial: true));
        // The reference case that carries a control literal in its state, with the reserved one in its place.
        string request = _reference.RootElement.GetProperty("cases").EnumerateArray().Select(static c => c.GetProperty("request").GetRawText())
            .First(static r => r.Contains("<|im_end|>", StringComparison.Ordinal)).Replace("<|im_end|>", "<|reserved_token_300|>", StringComparison.Ordinal);
        using CpuBackend backend = new();
        using ClefDecisionPipeline pipeline = ClefDecisionPipeline.OpenGguf(Gguf, backend);
        ArgumentException ex = Assert.Throws<ArgumentException>(() => pipeline.Decide(backend, request));
        Assert.True(ex.Message.Contains("<|reserved_token_300|>", StringComparison.Ordinal), ex.Message);
    }

    [Fact]
    public void OpenGguf_AnswersAsTheReleasesPythonDoes()
    {
        using CpuBackend backend = new();
        using ClefDecisionPipeline pipeline = ClefDecisionPipeline.OpenGguf(Gguf, backend);
        int answered = 0, refused = 0;
        foreach (JsonElement c in _reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string request = c.GetProperty("request").GetRawText();
            if (request.Contains("<|im_end|>", StringComparison.Ordinal))
            {
                Assert.Throws<ArgumentException>(() => pipeline.Decide(backend, request));
                refused++;
                continue;
            }
            string answer = pipeline.Decide(backend, request);

            using JsonDocument got = JsonDocument.Parse(answer);
            Clef2TinyReleaseTests.AssertSame(c.GetProperty("answer"), got.RootElement, "$." + c.GetProperty("name").GetString());
            answered++;
        }
        Assert.Equal((2, 1), (answered, refused));
    }

    [Fact]
    public void OpenGguf_OnAFileOfAnotherArchitecture_IsRefused()
    {
        string other = Path.Combine(Path.GetTempPath(), "tiny_ple_" + Guid.NewGuid().ToString("N") + ".gguf");
        File.Copy(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen4", "tiny_gguf", "tiny_ple_qwen4exp_f32.gguf"), other);
        try
        {
            using CpuBackend backend = new();

            HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ClefDecisionPipeline.OpenGguf(other, backend));

            Assert.Contains("not a clef2 GGUF", ex.Message, StringComparison.Ordinal);
            Assert.Contains("qwen4exp", ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(other);
        }
    }

    /// <summary>The CPU engine multiplies F32 matrices only: a clef2 file that stores a trunk matrix packed is refused up front, naming the tensor, its type and the backend that runs it.
    /// A file with no packed trunk matrix (the head's own packed matrices are widened on the host) is not refused.</summary>
    [Fact]
    public void CheckGguf_OnTheCpu_RefusesAPackedTrunkMatrix_ButNotAPackedHead()
    {
        string packedTrunk = Clef2TinyGguf.Build(Path.Combine(_directory, "packed-trunk.gguf"), packedTrunkMatrix: true);
        string name = Clef2TinyGguf.PackedTrunkMatrixName!;
        string packedHead = Clef2TinyGguf.Build(Path.Combine(_directory, "packed-head.gguf"), packedHead: true);
        using CpuBackend backend = new();

        HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => ClefDecisionPipeline.CheckGguf(packedTrunk, backend));
        ClefDecisionPipeline.CheckGguf(packedHead, backend);
        ClefDecisionPipeline.CheckGguf(Gguf, backend);

        Assert.Contains(name, ex.Message, StringComparison.Ordinal);
        Assert.Contains("Q8_0", ex.Message, StringComparison.Ordinal);
        Assert.Contains("F32 matrices only", ex.Message, StringComparison.Ordinal);
        Assert.Throws<HartsyInferenceException>(() => ClefDecisionPipeline.OpenGguf(packedTrunk, backend));
    }

    [Fact]
    public void OpenGguf_ThenDispose_ReleasesTheFile()
    {
        using (CpuBackend backend = new())
        {
            ClefDecisionPipeline.OpenGguf(Gguf, backend).Dispose();
        }

        File.Delete(Gguf);
        Assert.False(File.Exists(Gguf));
    }
}
