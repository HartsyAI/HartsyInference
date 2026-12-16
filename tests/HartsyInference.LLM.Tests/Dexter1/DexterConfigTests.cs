using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The shipped <c>pretrained_model/config.json</c> is read as it is; a setting the model was not trained with is refused by name.</summary>
public sealed class DexterConfigTests
{
    [Fact]
    public void TheShippedConfigIsReadValueForValue()
    {
        DexterConfig config = DexterConfig.FromJson(DexterTestConfig.Shipped);

        Assert.Equal((4, 60, 2, 30, 50, 200), (config.ChunkSize, config.HistoryRows, config.ActionOffset, config.ControlHz, config.ClickHoldMs, config.InputFrameStrideMs));
        Assert.Equal((224, 672, 518400, 256, 2, 2, 512), (config.FoveaCropPx, config.FoveaRenderPx, config.MaxImagePixels, config.PointerHiddenSize,
            config.StatusTokenCount, config.SharedActionTokenCount, config.TokenizerMaxLength));
        Assert.Equal(650.0169387569567, config.PixelMeanX, 3);
        Assert.Equal(382.25309131441554, config.PixelMeanY, 3);
        Assert.Equal(296.3851072094528, config.PixelScalePx, 3);
        Assert.Equal(new DexterHeadTokens(4, 2, 4, 2, 2, 2), config.HeadTokens);
    }

    [Theory]
    [InlineData("\"action_expert\":\"step\"", "\"action_expert\":\"flow\"", "action_expert")]
    [InlineData("\"vlm_backbone\":\"qwen3_5\"", "\"vlm_backbone\":\"qwen2\"", "vlm_backbone")]
    [InlineData("\"coordinate_space\":\"pixels\"", "\"coordinate_space\":\"unit\"", "coordinate_space")]
    [InlineData("\"prefix_layout\":2", "\"prefix_layout\":1", "prefix_layout")]
    [InlineData("\"history_stride\":1", "\"history_stride\":2", "history_stride")]
    [InlineData("\"action_dim\":5", "\"action_dim\":7", "action_dim")]
    [InlineData("\"history_pos_embed\":true", "\"history_pos_embed\":false", "history_pos_embed")]
    [InlineData("\"include_instruction_age\":false", "\"include_instruction_age\":true", "include_instruction_age")]
    [InlineData("\"pointer_global_first\":true", "\"pointer_global_first\":false", "pointer_global_first")]
    [InlineData("\"enable_task_status_head\":true", "\"enable_task_status_head\":false", "enable_task_status_head")]
    [InlineData("\"max_lm_image_tokens\":null", "\"max_lm_image_tokens\":512", "max_lm_image_tokens")]
    [InlineData("\"chunk_size\":4", "\"chunk_size\":3", "chunk_size")]
    [InlineData("\"action_offset\":2", "\"action_offset\":0", "action_offset")]
    [InlineData("\"pixel_scale_px\":296.3851072094528", "\"pixel_scale_px\":0", "scale")]
    public void ASettingTheModelWasNotTrainedWithIsRefusedByName(string shipped, string changed, string name)
    {
        InvalidDataException refused = Assert.Throws<InvalidDataException>(() => DexterConfig.FromJson(DexterTestConfig.Shipped.Replace(shipped, changed, StringComparison.Ordinal)));

        Assert.Contains(name, refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ASettingTheFileLeavesOutTakesTheShippedDefault()
    {
        DexterConfig config = DexterConfig.FromJson(DexterTestConfig.Minimal);

        Assert.Equal(DexterConfig.DefaultMaxImagePixels, config.MaxImagePixels);
        Assert.Null(config.SharedActionTokenCount);
        Assert.Equal(new DexterHeadTokens(3, 1, 3, 1, 2, 1), config.HeadTokens);
    }

    [Theory]
    [InlineData("")]
    [InlineData("[]")]
    [InlineData("{\"chunk_size\":4}")]
    public void ATextThatIsNotAConfigIsRefused(string text) =>
        Assert.ThrowsAny<Exception>(() => DexterConfig.FromJson(text));
}
