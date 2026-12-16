using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>The shipped <c>pretrained_model/config.json</c> is read as it is; a layout switch the model was not trained with, and a value of the
/// wrong type or range, are refused by name.</summary>
public sealed class DexterConfigTests
{
    [Fact]
    public void TheShippedConfigIsReadValueForValue()
    {
        DexterConfig config = DexterConfig.FromJson(DexterTestConfig.Shipped);

        Assert.Equal((4, 60, 2), (config.ChunkSize, config.HistoryRows, config.ActionOffset));
        Assert.Equal((256, 2, 2), (config.PointerHiddenSize, config.StatusTokenCount, config.SharedActionTokenCount));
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
        string text = DexterTestConfig.Shipped.Replace(shipped, changed, StringComparison.Ordinal);
        InvalidDataException refused = Assert.Throws<InvalidDataException>(() => DexterConfig.FromJson(text));

        Assert.Contains(name, refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ASettingTheFileLeavesOutOrSetsToNullTakesUpstreamsDefault()
    {
        DexterConfig absent = DexterConfig.FromJson(DexterTestConfig.Minimal);
        string withNulls = DexterTestConfig.Shipped
            .Replace("\"n_history_cursor_states\":60", "\"n_history_cursor_states\":null", StringComparison.Ordinal)
            .Replace("\"shared_action_token_count\":2", "\"shared_action_token_count\":null", StringComparison.Ordinal)
            .Replace("\"pointer_head_hidden_size\":256", "\"pointer_head_hidden_size\":null", StringComparison.Ordinal);
        DexterConfig nulls = DexterConfig.FromJson(withNulls);

        Assert.Null(absent.SharedActionTokenCount);
        Assert.Equal(new DexterHeadTokens(3, 1, 3, 1, 2, 1), absent.HeadTokens);
        Assert.Equal((1, 64, 1), (absent.HistoryRows, absent.PointerHiddenSize, absent.StatusTokenCount));
        Assert.Equal((1, 64, null), (nulls.HistoryRows, nulls.PointerHiddenSize, nulls.SharedActionTokenCount));
    }

    [Theory]
    [InlineData("\"n_history_cursor_states\":60", "\"n_history_cursor_states\":\"60\"")]
    [InlineData("\"n_history_cursor_states\":60", "\"n_history_cursor_states\":60.0")]
    [InlineData("\"n_history_cursor_states\":60", "\"n_history_cursor_states\":6e1")]
    [InlineData("\"n_history_cursor_states\":60", "\"n_history_cursor_states\":0")]
    [InlineData("\"n_history_cursor_states\":60", "\"n_history_cursor_states\":true")]
    [InlineData("\"shared_action_token_count\":2", "\"shared_action_token_count\":\"2\"")]
    [InlineData("\"shared_action_token_count\":2", "\"shared_action_token_count\":0")]
    [InlineData("\"status_token_count\":2", "\"status_token_count\":-1")]
    [InlineData("\"pointer_head_hidden_size\":256", "\"pointer_head_hidden_size\":[256]")]
    [InlineData("\"chunk_size\":4", "\"chunk_size\":\"4\"")]
    [InlineData("\"pixel_mean_xy\":[650.0169387569567,382.25309131441554]", "\"pixel_mean_xy\":[\"650\",382.0]")]
    [InlineData("\"pixel_scale_px\":296.3851072094528", "\"pixel_scale_px\":\"296\"")]
    [InlineData("\"pointer_global_first\":true", "\"pointer_global_first\":\"true\"")]
    [InlineData("\"action_dim\":5", "\"action_dim\":5.0")]
    public void AValueOfTheWrongTypeOrRangeIsRefusedNotReplacedByADefault(string shipped, string changed)
    {
        string text = DexterTestConfig.Shipped.Replace(shipped, changed, StringComparison.Ordinal);

        Assert.Throws<InvalidDataException>(() => DexterConfig.FromJson(text));
    }

    [Fact]
    public void AChunkOfAnyLengthFromFourUpIsAccepted()
    {
        DexterConfig config = DexterConfig.FromJson(DexterTestConfig.Shipped.Replace("\"chunk_size\":4", "\"chunk_size\":8"));

        Assert.Equal(8, config.ChunkSize);
    }

    [Theory]
    [InlineData("")]
    [InlineData("[]")]
    [InlineData("{\"chunk_size\":4}")]
    [InlineData("{bad")]
    public void ATextThatIsNotAConfigIsRefused(string text) =>
        Assert.ThrowsAny<Exception>(() => DexterConfig.FromJson(text));
}
