using HartsyInference.Core.Rope;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The image layout pieces of the Qwen4 vision input that need no checkpoint: the interleaved M-RoPE pair axes, the image run's positions,
/// the chat encoder's framing, the merged-token count, and the refusals (video by block type, assistant images, no vision layout).</summary>
public sealed class Qwen4VisionLayoutTests
{
    private const int VisionStart = 401, ImagePad = 400, VisionEnd = 402;

    [Fact]
    public void Axes_InterleavedLayout_MatchesTheReferenceRecomposition()
    {
        // Qwen3.5-style section [11, 11, 10] over 32 pairs: height takes pairs 1 mod 3 below 33, width pairs 2 mod 3 below 30.
        byte[] axes = Qwen4Rope.Axes([11, 11, 10], 32);
        Assert.Equal(0, axes[0]);
        Assert.Equal(1, axes[1]);
        Assert.Equal(2, axes[2]);
        Assert.Equal(0, axes[3]);
        Assert.Equal(1, axes[31]);
        Assert.Equal(2, axes[29]);
        Assert.Equal(0, axes[30]);

        // The tiny checkpoint's section [1, 1, 0] over 2 pairs: pair 1 reads the height, no pair reads the width.
        Assert.Equal(new byte[] { 0, 1 }, Qwen4Rope.Axes([1, 1, 0], 2));

        // No section: every pair is temporal.
        Assert.Equal(new byte[] { 0, 0 }, Qwen4Rope.Axes([], 2));
    }

    [Fact]
    public void Phase_TextTokens_RotateByTheirIndex()
    {
        Assert.Equal(7f, Qwen4Rope.Phase(null, 10, new byte[] { 0, 1 }, 7, 1));
    }

    [Fact]
    public void MRopePositions_ImageRun_UsesRowAndColumn_AndTextResumesAfterTheLargerSide()
    {
        // Two text tokens, a 1 x 2 x 3 merged image (six placeholders), one text token.
        int[] ids = [5, 6, ImagePad, ImagePad, ImagePad, ImagePad, ImagePad, ImagePad, 7];
        int[] pos = MRopePositions.Build(ids, ImagePad, [new MRopeImageGrid(1, 2, 3)], out int next);
        int n = ids.Length;

        Assert.Equal(0, pos[0]);
        Assert.Equal(1, pos[1]);
        for (int i = 0; i < 6; i++)
        {
            int row = i / 3, col = i % 3;
            Assert.Equal(2, pos[2 + i]);                                              // temporal: the run's start
            Assert.Equal(2 + row, pos[n + 2 + i]);                                    // height
            Assert.Equal(2 + col, pos[2 * n + 2 + i]);                                // width
        }
        // The text after the run resumes at start + max(T, H, W) = 2 + 3, on all three axes.
        Assert.Equal(5, pos[8]);
        Assert.Equal(5, pos[n + 8]);
        Assert.Equal(5, pos[2 * n + 8]);
        Assert.Equal(6, next);
    }

    [Fact]
    public void MergedTokens_IsColumnsTimesRows_WithoutRowSeparators()
    {
        // ImageGrid is (columns, rows). Qwen4 emits one placeholder per merged token: 3 x 2 is 6. ImageGrid.TokenCount (row newlines) is 10 for the same grid.
        Assert.Equal(6, Qwen4ConversationEncoder.MergedTokens(new ImageGrid(3, 2)));
        Assert.Equal(10, new ImageGrid(3, 2).TokenCount);
    }

    [Fact]
    public void ChatEncoder_ImagePiece_FramesThePlaceholdersBetweenStartAndEnd()
    {
        IReadOnlyList<Qwen4ChatEncoder.Message> messages =
        [
            new Qwen4ChatEncoder.Message("user", null, Pieces: [new Qwen4ChatEncoder.Piece("hi"), new Qwen4ChatEncoder.Piece(null, 3)]),
        ];
        IReadOnlyList<Qwen4ChatEncoder.Segment> segments = Qwen4ChatEncoder.Encode(messages, "off", vision: new Qwen4ChatEncoder.VisionLayout(VisionStart, ImagePad, VisionEnd));

        int[] run = Assert.Single(segments.Where(s => s.RawIds is not null).Select(s => s.RawIds!).ToArray());
        Assert.Equal(new[] { VisionStart, ImagePad, ImagePad, ImagePad, VisionEnd }, run);
        Assert.Contains(segments, s => s.Text == "hi");
    }

    [Fact]
    public void ChatEncoder_ImagePiece_IsRefusedWithoutAVisionLayout()
    {
        IReadOnlyList<Qwen4ChatEncoder.Message> messages =
        [
            new Qwen4ChatEncoder.Message("user", null, Pieces: [new Qwen4ChatEncoder.Piece(null, 3)]),
        ];
        Assert.Throws<NotSupportedException>(() => Qwen4ChatEncoder.Encode(messages, "off"));
    }

    [Fact]
    public void ChatEncoder_AssistantImagePiece_IsRefusedByName_NotDropped()
    {
        IReadOnlyList<Qwen4ChatEncoder.Message> messages =
        [
            new Qwen4ChatEncoder.Message("assistant", null, Pieces: [new Qwen4ChatEncoder.Piece(null, 3)]),
        ];
        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            Qwen4ChatEncoder.Encode(messages, "off", vision: new Qwen4ChatEncoder.VisionLayout(VisionStart, ImagePad, VisionEnd)));
        Assert.Contains("assistant", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ConversationEncoder_RefusesVideoBlocks_ByName()
    {
        Qwen4ConversationEncoder encoder = new(new Qwen4ChatEncoder.VisionLayout(VisionStart, ImagePad, VisionEnd));
        ChatMessage message = new("user", "") { Blocks = [new TextBlock("describe"), new VideoBlock(0)] };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => encoder.ResolveParserState([message], new EncodeOptions()));
        Assert.Contains("video", error.Message, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("VideoBlock", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ConversationEncoder_RefusesImageBlocks_WithoutAVisionLayout()
    {
        Qwen4ConversationEncoder encoder = new();
        ChatMessage message = new("user", "") { Blocks = [new ImageBlock(0)] };
        EncodeOptions options = new() { Images = [new ImageGrid(3, 2)] };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => encoder.ResolveParserState([message], options));
        Assert.Contains("engine's text path", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ConversationEncoder_RefusesAssistantImageBlocks()
    {
        Qwen4ConversationEncoder encoder = new(new Qwen4ChatEncoder.VisionLayout(VisionStart, ImagePad, VisionEnd));
        ChatMessage message = new("assistant", "") { Blocks = [new ImageBlock(0)] };
        EncodeOptions options = new() { Images = [new ImageGrid(3, 2)] };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => encoder.ResolveParserState([message], options));
        Assert.Contains("user turns", error.Message, StringComparison.Ordinal);
    }
}
