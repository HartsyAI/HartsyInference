using System.Text.Json;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The Ovis-Image text rows from the real Ovis2.5 language-tower weights (<c>ovis_2.5.safetensors</c>, BF16) on CPU in F32,
/// against a plain-torch Qwen3 forward on the same file and ids (<c>tests/python-reference/dump_ovis_image_text.py</c>; the host has
/// transformers 4.41, which has no <c>Qwen3Model</c>, so this is not a comparison with the Hugging Face class itself).
/// Needs HARTSY_OVIS_TE (the encoder file) and HARTSY_OVIS_TEXT_ROWS (the reference rows); skips otherwise.</summary>
[Trait("Category", "Integration")]
public sealed class OvisImageTextEncoderRealWeightsTests
{
    private const int CaseIndex = 2; // the prompt with text to render

    // Relative RMS of the 33 kept rows against torch F32: 1.3e-6 measured on Windows x64 (28 layers of F32 accumulation-order
    // differences), bound at about 5x.
    private const double RowsTolerance = 7e-6;

    [RealWeightsFact("HARTSY_OVIS_TE", "HARTSY_OVIS_TEXT_ROWS")]
    public void TheRowsMatchAPlainTorchQwen3OnTheRealWeights()
    {
        using SafeTensorsLoader reference = new();
        reference.Load(Environment.GetEnvironmentVariable("HARTSY_OVIS_TEXT_ROWS")!);
        using Tensor expected = reference.GetTensor("rows");
        JsonElement testCase = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "Fixtures", "ovis_image_tokens.json")))
            .RootElement.GetProperty("cases")[CaseIndex];
        string prompt = testCase.GetProperty("prompt").GetString()!;

        using Qwen3Tokenizer tokenizer = OvisImageTextConditioning.CreateTokenizer();
        (int[] ids, int realLength) = OvisImageTextConditioning.Tokenize(tokenizer, prompt);
        Assert.Equal(expected.Shape[0], realLength - OvisImageTextConditioning.SkippedRows);

        using SafeTensorsLoader file = new();
        file.Load(Environment.GetEnvironmentVariable("HARTSY_OVIS_TE")!);
        // The file also ships the unused vision tower and visual tokenizer; only the language tower is read.
        Dictionary<string, Tensor> weights = file.GetAllTensors()
            .Where(kv => kv.Key.StartsWith("model.", StringComparison.Ordinal)).ToDictionary(kv => kv.Key, kv => kv.Value);
        using CpuBackend backend = new();
        using LlamaStyleEncoder encoder = new(LlamaStyleEncoderConfig.Qwen3_1_7B);
        encoder.LoadWeights(weights);

        using Tensor rows = OvisImageTextConditioning.Encode(backend, encoder, tokenizer, prompt);

        int h = LlamaStyleEncoderConfig.Qwen3_1_7B.HiddenSize;
        int kept = (int)expected.Shape[0];
        ReadOnlySpan<float> actual = rows.AsReadOnlySpan<float>(), want = expected.AsReadOnlySpan<float>();
        double sum = 0, err = 0;
        for (int i = 0; i < kept * h; i++)
        {
            sum += (double)want[i] * want[i];
            err += (double)(actual[i] - want[i]) * (actual[i] - want[i]);
        }
        double rel = Math.Sqrt(err / sum);
        Assert.True(rel <= RowsTolerance, $"relative RMS {rel:E2} against the torch Qwen3 exceeds {RowsTolerance:E0}");
        foreach (float value in actual[(kept * h)..])
            Assert.Equal(0f, value);
    }
}
