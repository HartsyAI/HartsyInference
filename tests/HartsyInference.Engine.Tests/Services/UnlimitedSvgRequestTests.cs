using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.OutputParsing;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The image-to-SVG model reads one image and answers one fixed prompt: a request that asks for more is refused by name before any weight is read,
/// a plain DeepSeek-OCR folder is not served with the SVG prompt, and a request that sets no token limit gets the model's own.</summary>
public sealed class UnlimitedSvgRequestTests : IDisposable
{
    private static readonly ImageData Page = new() { Rgb = new byte[3], Width = 1, Height = 1 };
    private readonly string _folder = Path.Combine(Path.GetTempPath(), $"usvg-req-{Guid.NewGuid():N}");

    public UnlimitedSvgRequestTests() => Directory.CreateDirectory(_folder);

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private static TextRequest Valid(int images = 1, string content = "") => new()
    {
        Messages = [new TextMessage { Role = TextRole.User, Content = content, Images = Enumerable.Repeat(Page, images).ToArray() }],
    };

    [Fact]
    public void AnImageAloneIsAccepted() => TextService.RefuseUnsupportedSvgRequest(Valid());

    public static TheoryData<string, TextRequest, string> Refusals() => new()
    {
        { "no image", Valid(images: 0), "attach an image" },
        { "two images", Valid(images: 2), "one image per request" },
        { "message text", Valid(content: "Describe it"), "uses no message text" },
        { "system prompt", Valid() with { SystemPrompt = "Be brief" }, "no system prompt" },
        { "tools", Valid() with { Tools = [new ToolDefinition { Name = "t", Description = "d", JsonSchema = "{}" }] }, "no tools" },
        { "forced tool", Valid() with { ForceToolId = "t" }, "no tools" },
        { "stop strings", Valid() with { StopSequences = ["x"] }, "no stop strings" },
        { "min_p", Valid() with { MinP = 0.1 }, "min_p" },
        { "repetition penalty", Valid() with { RepetitionPenalty = 1.1 }, "penalties" },
        { "presence penalty", Valid() with { PresencePenalty = 0.5 }, "penalties" },
        { "frequency penalty", Valid() with { FrequencyPenalty = 0.5 }, "penalties" },
        { "negative presence penalty", Valid() with { PresencePenalty = -0.5 }, "penalties" },
        { "repetition penalty below one", Valid() with { RepetitionPenalty = 0.9 }, "penalties" },
        { "raw token ids", Valid() with { RawTokenIds = [1, 2] }, "pre-tokenized" },
        { "forced tokens", Valid() with { ForcedTokenIds = [1] }, "Teacher forcing" },
        { "token scores", Valid() with { ReturnTokenScores = true }, "token scores" },
        { "history", Valid() with
            {
                Messages =
                [
                    new TextMessage { Role = TextRole.User, Content = "", Images = [Page] },
                    new TextMessage { Role = TextRole.Assistant, Content = "<svg/>" },
                    new TextMessage { Role = TextRole.User, Content = "", Images = [Page] },
                ],
            }, "no system message, history" },
        { "system message", Valid() with
            {
                Messages = [new TextMessage { Role = TextRole.System, Content = "x" }, new TextMessage { Role = TextRole.User, Content = "", Images = [Page] }],
            }, "no system message, history" },
        { "video", Valid() with
            {
                Messages = [new TextMessage { Role = TextRole.User, Content = "", Images = [Page], VideoFrames = [new TimedImage { Image = Page, TimestampSeconds = 0 }] }],
            }, "not a video" },
    };

    [Theory]
    [MemberData(nameof(Refusals))]
    public void ARequestTheModelCannotHonourIsRefusedByName(string label, TextRequest request, string expected)
    {
        ArgumentException refused = Assert.Throws<ArgumentException>(() => TextService.RefuseUnsupportedSvgRequest(request));
        Assert.True(refused.Message.Contains(expected, StringComparison.Ordinal), $"{label}: {refused.Message}");
    }

    [Fact]
    public void NeutralPenaltiesAndMinPAreAcceptedBecauseManyClientsSendThemWithEveryRequest() =>
        TextService.RefuseUnsupportedSvgRequest(Valid() with
        {
            PresencePenalty = 0, FrequencyPenalty = 0, RepetitionPenalty = 1.0, MinP = 0, PenaltyLastN = 64,
        });

    [Fact]
    public void TheReplyLimitIsTheModelCardsUnlessTheCallerSetOne()
    {
        Assert.Equal(30_000, TextService.ReplyLimit(Valid()));
        Assert.Equal(30_000, TextService.ReplyLimit(Valid() with { Seed = 4 }));
        Assert.Equal(512, TextService.ReplyLimit(Valid() with { MaxTokens = 512 }));
        Assert.Equal(TextRequest.DefaultMaxTokens, TextService.ReplyLimit(Valid() with { MaxTokens = TextRequest.DefaultMaxTokens }));
    }

    [Fact]
    public void ARefusalIsTheCallersToFix_SoItIsAnArgumentErrorAndNotAnUnsupportedFeature()
    {
        Exception refused = Assert.ThrowsAny<Exception>(() => TextService.RefuseUnsupportedSvgRequest(Valid(images: 0)));
        Assert.IsNotType<NotSupportedException>(refused);
        Assert.IsType<ArgumentException>(refused);
    }

    [Fact]
    public void TemperatureTopPAndTopKAreStillAccepted() =>
        TextService.RefuseUnsupportedSvgRequest(Valid() with { Temperature = 0.7, TopP = 0.9, TopK = 40, Seed = 3 });

    [Fact]
    public void AnUnsetTokenLimitIsDistinguishedFromAnExplicitDefault()
    {
        TextRequest unset = Valid();
        Assert.False(unset.HasMaxTokens);
        Assert.Equal(TextRequest.DefaultMaxTokens, unset.MaxTokens);

        TextRequest explicitDefault = unset with { MaxTokens = TextRequest.DefaultMaxTokens };
        Assert.True(explicitDefault.HasMaxTokens);
        Assert.False((unset with { Seed = 5 }).HasMaxTokens);
        Assert.True((explicitDefault with { Seed = 5 }).HasMaxTokens);
    }

    private string Folder(string name, string architectures)
    {
        string folder = Path.Combine(_folder, name);
        Directory.CreateDirectory(folder);
        File.WriteAllText(Path.Combine(folder, "config.json"), $$"""{"model_type":"deepseek_vl_v2","architectures":[{{architectures}}]}""");
        return folder;
    }

    [Fact]
    public void OnlyTheUnlimitedSvgHeadReturnsSvg()
    {
        string svg = Folder("svg", "\"UnlimitedSVGForCausalLM\",\"DeepseekOCRForCausalLM\"");
        string ocr = Folder("ocr", "\"DeepseekOCRForCausalLM\"");

        Assert.True(TextService.ReturnsSvg(svg));
        Assert.False(TextService.ReturnsSvg(ocr));
        Assert.False(TextService.ReturnsSvg(Path.Combine(_folder, "missing")));
        Assert.False(TextService.ReturnsSvg(null));
    }

    [Fact]
    public void APlainDeepseekOcrFolderIsRefusedBeforeAnythingLoads()
    {
        string ocr = Folder("ocr", "\"DeepseekOCRForCausalLM\"");
        ModelSpec spec = new() { Requested = ocr, Modality = Modality.Text, LocalPath = ocr };

        HartsyInferenceException refused = Assert.Throws<HartsyInferenceException>(() => TextService.RefuseUnsupportedBeforeLoad(spec, Valid()));
        Assert.Contains("not Unlimited-SVG", refused.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ARequestForTheSvgModelIsCheckedBeforeItLoads()
    {
        string svg = Folder("svg", "\"UnlimitedSVGForCausalLM\",\"DeepseekOCRForCausalLM\"");
        ModelSpec spec = new() { Requested = svg, Modality = Modality.Text, LocalPath = svg };

        TextService.RefuseUnsupportedBeforeLoad(spec, Valid());
        Assert.Throws<ArgumentException>(() => TextService.RefuseUnsupportedBeforeLoad(spec, Valid(images: 0)));
    }

    [Fact]
    public void AnotherModelIsNotChecked()
    {
        string other = Path.Combine(_folder, "other");
        Directory.CreateDirectory(other);
        File.WriteAllText(Path.Combine(other, "config.json"), """{"model_type":"llama","architectures":["LlamaForCausalLM"]}""");
        ModelSpec spec = new() { Requested = other, Modality = Modality.Text, LocalPath = other };

        TextService.RefuseUnsupportedBeforeLoad(spec, Valid(images: 0));
    }

    [Fact]
    public void TheCpuRoomCheckCountsTheShardsWidenedPlusAMargin()
    {
        string weights = Path.Combine(_folder, "w");
        Directory.CreateDirectory(weights);
        using (FileStream shard = File.Create(Path.Combine(weights, "a.safetensors")))
            shard.SetLength(1L << 30);

        // 1 GB of shards widened 2x plus the 4 GB margin is 6 GB.
        HartsyInferenceException refused = Assert.Throws<HartsyInferenceException>(
            () => TextService.EnsureRamHeadroomForWidenedShardsOnCpu(weights, availableKb: 5L << 20, "Unlimited-SVG", widen: 2, "Use a GPU device."));
        Assert.Contains("Unlimited-SVG", refused.Message, StringComparison.Ordinal);
        Assert.Contains("about 6.0 GB", refused.Message, StringComparison.Ordinal);
        Assert.EndsWith("Use a GPU device.", refused.Message, StringComparison.Ordinal);

        TextService.EnsureRamHeadroomForWidenedShardsOnCpu(weights, availableKb: 7L << 20, "Unlimited-SVG", widen: 2, "x");
        TextService.EnsureRamHeadroomForWidenedShardsOnCpu(weights, availableKb: -1, "Unlimited-SVG", widen: 2, "x");
    }

    private const string Svg = "<svg xmlns=\"http://www.w3.org/2000/svg\"><rect width=\"1\" height=\"1\"/></svg>";

    [Fact]
    public void AReplyThatEndedOnItsOwnStopsNormally()
    {
        (SvgExtraction svg, StopReason stop) = TextService.FinishSvgReply("Here: " + Svg, reachedLimit: false, maxTokens: 100, completionTokens: 40);

        Assert.Equal(StopReason.Stop, stop);
        Assert.False(svg.WasCompleted);
        Assert.Equal(Svg, svg.Raw);
    }

    [Fact]
    public void AReplyTheLimitCutIsClosedAndReportedAsLength()
    {
        (SvgExtraction svg, StopReason stop) = TextService.FinishSvgReply(
            "<svg xmlns=\"http://www.w3.org/2000/svg\"><g><rect width=\"1\" height=\"1\"/><path d=\"M0", reachedLimit: true, maxTokens: 20, completionTokens: 20);

        Assert.Equal(StopReason.Length, stop);
        Assert.True(svg.WasCompleted);
        Assert.Contains(svg.Removed, note => note.Contains("token limit", StringComparison.Ordinal));
    }

    [Fact]
    public void AWholeDocumentAtTheLimitStillReportsLength()
    {
        (_, StopReason stop) = TextService.FinishSvgReply(Svg, reachedLimit: true, maxTokens: 30, completionTokens: 30);
        Assert.Equal(StopReason.Length, stop);
    }

    [Fact]
    public void MalformedXmlAfterANormalEndIsAFailureOfItsOwn_NotALengthStop()
    {
        UnusableReplyException failed = Assert.Throws<UnusableReplyException>(
            () => TextService.FinishSvgReply("<svg xmlns=\"http://www.w3.org/2000/svg\"><g></svg>", reachedLimit: false, maxTokens: 100, completionTokens: 12));

        Assert.Equal(StopReason.Stop, failed.Stop);
        Assert.Contains("ended its reply", failed.Message, StringComparison.Ordinal);
        Assert.Contains("not well-formed", failed.Message, StringComparison.Ordinal);
        Assert.Equal(12, failed.CompletionTokens);
    }

    [Fact]
    public void AReplyTheLimitCutThatCannotBeClosedCarriesTheReplyAndTheLimit()
    {
        const string cut = "<svg xmlns=\"http://www.w3.org/2000/svg\"><g></h><rect";
        UnusableReplyException failed = Assert.Throws<UnusableReplyException>(() => TextService.FinishSvgReply(cut, reachedLimit: true, maxTokens: 20, completionTokens: 20));

        Assert.Equal(StopReason.Length, failed.Stop);
        Assert.Contains("20-token limit", failed.Message, StringComparison.Ordinal);
        Assert.Equal(cut, failed.RawText);
        Assert.DoesNotContain("<rect", failed.Message, StringComparison.Ordinal);
    }
}
