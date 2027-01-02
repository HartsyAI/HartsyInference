using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.Tests;

namespace HartsyInference.Engine.Tests.Services;

public sealed class InklingImagePromptTests
{
    private static readonly ImageData Pixel = new() { Width = 1, Height = 1, Rgb = [1, 2, 3] };

    [Fact]
    public async Task BaseCheckpointUsesUnwrappedImageTokens()
    {
        DirectoryInfo dir = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(dir.FullName, "base.gguf");
            byte[] checkpoint = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Inkling2", "tiny.gguf"));
            // Rename the tiny fixture's metadata key to simulate a Base checkpoint with no chat template.
            int offset = checkpoint.AsSpan().IndexOf("tokenizer.chat_template"u8);
            Assert.True(offset >= 0);
            checkpoint[offset] = (byte)'_';
            File.WriteAllBytes(path, checkpoint);
            Inkling2VisionFixture.Write(Path.Combine(dir.FullName, "mmproj.gguf"), "F32", projection: 16);
            ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
            using InferenceEngine engine = new("cpu");
            TextResult result = await engine.Text.GenerateAsync(spec, new TextRequest
            {
                Messages = [new TextMessage { Role = TextRole.User, Content = "hi", Images = [Pixel], ImageTextOffsets = [1] }],
                Device = "cpu",
                Temperature = 0,
                MaxTokens = 2,
            });
            Assert.Equal(3, result.PromptTokens);
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [Fact]
    public async Task CpuGenerationAndStreamingUseEveryImageAndNeverReuseAPixelBlindPrefix()
    {
        DirectoryInfo dir = Directory.CreateTempSubdirectory();
        try
        {
            string path = Path.Combine(dir.FullName, "tiny.gguf");
            File.Copy(Path.Combine(AppContext.BaseDirectory, "Fixtures", "Inkling2", "tiny.gguf"), path);
            ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
            ImageData wide = new() { Width = 5, Height = 1, Rgb = [.. Enumerable.Range(1, 15).Select(x => (byte)x)] };
            TextRequest request = new()
            {
                Messages = [new TextMessage { Role = TextRole.User, Content = "hi", Images = [Pixel, wide], ImageTextOffsets = [0, 1] }],
                PrefixCacheKey = "same",
                Device = "cpu",
                Temperature = 0,
                MaxTokens = 2,
            };
            using (InferenceEngine plain = new("cpu"))
            {
                Exception error = await Assert.ThrowsAnyAsync<Exception>(() => plain.Text.GenerateAsync(spec, request));
                Assert.Contains("inkling2v", error.Message);
                TextResult text = await plain.Text.GenerateAsync(spec, request with
                {
                    Messages = [new TextMessage { Role = TextRole.User, Content = "hi" }],
                });
                Assert.Equal(2, text.PromptTokens);
            }
            Inkling2VisionFixture.Write(Path.Combine(dir.FullName, "mmproj-Q8_0.gguf"), "Q8_0", projection: 16);
            using InferenceEngine engine = new("cpu");
            TextResult result = await engine.Text.GenerateAsync(spec, request);
            // Two text tokens, one pair of wrappers per image and three projected patch rows.
            Assert.Equal(9, result.PromptTokens);
            Assert.True(result.PrefillMilliseconds > 0);
            TextUsage streamed = default;
            await foreach (TextChunk chunk in engine.Text.StreamAsync(spec, request))
                if (chunk.Kind == TextChunkKind.Usage) streamed = chunk.Usage!.Value;
            Assert.Equal(result.PromptTokens, streamed.PromptTokens);
            Assert.Equal(result.CompletionTokens, streamed.CompletionTokens);
            Assert.Equal(0, streamed.CachedPromptTokens);
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }

    [Fact]
    public void UserAndToolImagesPreserveConversationOrderAndSystemDirective()
    {
        ImageData second = Pixel with { Rgb = [4, 5, 6] };
        TextRequest request = new()
        {
            Messages =
            [
                new TextMessage { Role = TextRole.User, Content = "abcd", Images = [Pixel, second], ImageTextOffsets = [1, 3] },
                new TextMessage { Role = TextRole.Assistant, Content = "check" },
                new TextMessage { Role = TextRole.Tool, Content = "result", ToolCallId = "call", Images = [Pixel] },
            ],
        };
        GenerationRequest prompt = new()
        {
            Messages = [.. request.Messages.Select(TextService.ToChatMessage)],
            SystemPrompt = "system",
            InklingReasoningEffort = 0.42,
        };
        (GenerationRequest rendered, List<ImageData> images) = TextService.InklingImageMessages(request, prompt);
        Assert.Equal(new[] { Pixel, second, Pixel }, images);
        Assert.Equal(0.42, rendered.InklingReasoningEffort);
        IReadOnlyList<ChatMessage> turns = rendered.EffectiveMessages()!;
        Assert.Equal(ChatMessage.System("system"), turns[0]);
        Assert.Collection(turns[1].Blocks!,
            block => Assert.Equal(new TextBlock("a"), block),
            block => Assert.Equal(0, Assert.IsType<ImageBlock>(block).ImageIndex),
            block => Assert.Equal(new TextBlock("bc"), block),
            block => Assert.Equal(1, Assert.IsType<ImageBlock>(block).ImageIndex),
            block => Assert.Equal(new TextBlock("d"), block));
        Assert.Equal("call", turns[3].ToolCallId);
        Assert.Equal(2, Assert.IsType<ImageBlock>(turns[3].Blocks![0]).ImageIndex);
        Assert.Equal(new TextBlock("result"), turns[3].Blocks![1]);
    }

    [Fact]
    public void ExpansionMatchesProjectionLengthsAndRejectsStrayMarkers()
    {
        Assert.Equal(new[] { 1, 7, 7, 2, 7, 7, 7, 3 }, TextService.ExpandInklingImages([1, 7, 2, 7, 3], 7, [2, 3]));
        Assert.Throws<ArgumentException>(() => TextService.ExpandInklingImages([1, 7, 2, 7, 3], 7, [2]));
        Assert.Throws<ArgumentException>(() => TextService.ExpandInklingImages([1, 7, 2], 7, [0]));
    }

    [Fact]
    public void RawTokensAndMalformedImagePlacementAreRefused()
    {
        TextMessage message = new() { Role = TextRole.User, Content = "x", Images = [Pixel], ImageTextOffsets = [2] };
        TextRequest request = new() { Messages = [message] };
        GenerationRequest prompt = new() { Messages = [ChatMessage.User("x")] };
        Assert.Throws<ArgumentException>(() => TextService.InklingImageMessages(request, prompt));
        Assert.Throws<NotSupportedException>(() => TextService.InklingImageMessages(request, prompt with { RawTokenIds = [1] }));
        Assert.Throws<NotSupportedException>(() => TextService.InklingImageMessages(
            request with { Messages = [message with { Role = TextRole.Assistant }] }, prompt));
    }
}
