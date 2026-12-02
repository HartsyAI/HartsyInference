using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Diffusion.Prompting;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Which rotary positions each padded-prompt caller gives its padding rows. The transformers behind them read every
/// row without a text mask, so the other convention changes the picture and no shape check notices.</summary>
/// <remarks>The encoder's output under each convention is checked against transformers in
/// <c>LlamaStyleEncoderPaddingParityTests</c>; these pin which one a family asks for.</remarks>
public sealed class PromptPaddingConventionTests
{
    /// <summary>iris-z-sdk 6c8925f <c>Qwen3Embedder.forward</c> passes the mask and no position ids.</summary>
    [Fact]
    public void IrisZPadsAtEachRowsOwnIndex()
    {
        IrisZPrompt padded = new([5, 9, 12, 0, 0, 0], ValidLength: 3);

        Assert.Equal(TextEncoderPadding.SequentialPositions(3), padded.Padding);
        Assert.Equal(5, padded.Padding!.Value.PositionOf(5));
        Assert.Null(new IrisZPrompt([5, 9, 12]).Padding);
    }

    /// <summary>diffusers' <c>Flux2KleinPipeline._get_qwen3_prompt_embeds</c> passes the mask and no position ids; the Open
    /// Vision Banana recipe builds its prompts through this tokenizer.</summary>
    [Fact]
    public void Flux2EditPadsAtEachRowsOwnIndex()
    {
        using Qwen3Tokenizer tokenizer = new(maxLength: 512);
        Flux2EditRecipePipeline recipe = new(null!, tokenizer, "open-vision-banana-4b", null!, []);

        IrisZPrompt prompt = recipe.Tokenize("person,car");
        (_, int realLength) = tokenizer.EncodeChatWithLength("person,car");

        Assert.InRange(realLength, 1, 511);
        Assert.Equal(TextEncoderPadding.SequentialPositions(realLength), prompt.Padding);
        Assert.Equal(511, prompt.Padding!.Value.PositionOf(511));
    }

    /// <summary>ComfyUI a5e95e6 <c>Flux3Qwen3VL.forward</c> passes <c>cumsum(mask) − 1</c> masked to 1.</summary>
    [Fact]
    public void Flux3PadsAtPositionOne()
    {
        Flux3PromptTokens prompt = new(new WeightedTokenSequence([5, 9, 12, 0, 0, 0], [1f, 1f, 1f, 1f, 1f, 1f]), ValidLength: 3);

        Assert.Equal(TextEncoderPadding.MaskDerivedPositions(3), prompt.Padding);
        Assert.Equal(1, prompt.Padding.PositionOf(5));
        Assert.Equal(2, prompt.Padding.PositionOf(2));
    }
}
