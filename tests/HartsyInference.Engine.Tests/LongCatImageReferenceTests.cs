using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The engine's text-to-image prompt ids against the ids diffusers' <c>LongCatImagePipeline._encode_prompt</c> built for the same prompt
/// (<c>tests/python-reference/dump_longcat_image_reference.py</c>). Reads <c>reference.safetensors</c> from the folder named by
/// <c>HARTSY_LONGCAT_REFERENCE</c>; skipped, and says so, when it is not set.</summary>
public sealed class LongCatImageReferenceTests
{
    private const string Prompt = "A red fox sitting in the snow holding a wooden sign that says \"HELLO\"";

    [LongCatReferenceFact]
    public void TheTemplateIdsEqualDiffusers()
    {
        using SafeTensorsLoader reference = new();
        reference.Load(Path.Combine(Environment.GetEnvironmentVariable("HARTSY_LONGCAT_REFERENCE")!, "reference.safetensors"));
        using Tensor idsTensor = reference.GetTensor("input_ids");
        using Tensor maskTensor = reference.GetTensor("attention_mask");
        int[] expected = [.. idsTensor.AsReadOnlySpan<float>().ToArray().Select(v => (int)v)];
        int[] mask = [.. maskTensor.AsReadOnlySpan<float>().ToArray().Select(v => (int)v)];

        using Qwen3Tokenizer tokenizer = new(maxLength: LongCatImagePrompt.MaxTokens);
        LongCatImagePromptTokens ours = LongCatImagePrompt.Build(tokenizer, Prompt);
        List<int> suffix = [Qwen3Tokenizer.ImEndId, .. tokenizer.EncodeRaw("\n"), Qwen3Tokenizer.ImStartId, .. tokenizer.EncodeRaw("assistant\n")];
        int[] oursFull = [.. ours.TokenIds, .. suffix];

        Assert.Equal(expected.Length, oursFull.Length);
        Assert.Equal(expected, oursFull);
        // The reference mask is 1 on the prefix, the prompt and the suffix, and 0 on the padding between them.
        int masked = mask.Count(m => m == 1);
        Assert.Equal(ours.ValidLength + suffix.Count, masked);
    }
}

/// <summary>A fact that is skipped, and says so, when <c>HARTSY_LONGCAT_REFERENCE</c> does not hold a reference dump.</summary>
public sealed class LongCatReferenceFactAttribute : FactAttribute
{
    public LongCatReferenceFactAttribute()
    {
        string? folder = Environment.GetEnvironmentVariable("HARTSY_LONGCAT_REFERENCE");
        if (string.IsNullOrWhiteSpace(folder) || !File.Exists(Path.Combine(folder, "reference.safetensors")))
        {
            Skip = "SKIPPED: HARTSY_LONGCAT_REFERENCE does not hold reference.safetensors; the ids were not compared with diffusers.";
        }
    }
}
