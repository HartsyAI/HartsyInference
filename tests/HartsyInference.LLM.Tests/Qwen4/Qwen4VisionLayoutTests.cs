using HartsyInference.Core.Rope;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Qwen4;
using Xunit;

namespace HartsyInference.LLM.Tests.Qwen4;

/// <summary>The image layout pieces of the Qwen4 vision input that need no checkpoint: the interleaved M-RoPE axes, the image run's positions,
/// the chat encoder's framing, and the refusals (video, image without a vision layout).</summary>
public sealed class Qwen4VisionLayoutTests
{
    private const int VisionStart = 401, ImagePad = 400, VisionEnd = 402;

    [Fact]
    public void Axis_InterleavedLayout_MatchesTheReferenceRecomposition()
    {
        // Qwen3.5-style section [11, 11, 10]: height takes pairs 1 mod 3 below 33, width pairs 2 mod 3 below 30.
        int[] section = [11, 11, 10];
        Assert.Equal(0, Qwen4Rope.Axis(section, 0));
        Assert.Equal(1, Qwen4Rope.Axis(section, 1));
        Assert.Equal(2, Qwen4Rope.Axis(section, 2));
        Assert.Equal(0, Qwen4Rope.Axis(section, 3));
        Assert.Equal(1, Qwen4Rope.Axis(section, 31));
        Assert.Equal(0, Qwen4Rope.Axis(section, 32));
        Assert.Equal(2, Qwen4Rope.Axis(section, 29));

        // The tiny checkpoint's section [1, 1, 0]: only pair 1 reads the height; no pair reads the width.
        int[] tiny = [1, 1, 0];
        Assert.Equal(0, Qwen4Rope.Axis(tiny, 0));
        Assert.Equal(1, Qwen4Rope.Axis(tiny, 1));
        Assert.Equal(0, Qwen4Rope.Axis(tiny, 2));

        // No section: every pair is temporal.
        Assert.Equal(0, Qwen4Rope.Axis([], 1));
    }

    [Fact]
    public void Phase_TextTokens_RotateByTheirIndex()
    {
        Assert.Equal(7f, Qwen4Rope.Phase(null, 10, [1, 1, 0], 7, 1));
    }

    [Fact]
    public void MRopePositions_ImageRun_UsesRowAndColumn_AndTextResumesAfterTheLargerSide()
    {
        // Two text tokens, a 1 x 2 x 3 merged image (six placeholders), one text token.
        int[] ids = [5, 6, ImagePad, ImagePad, ImagePad, ImagePad, ImagePad, ImagePad, 7];
        int[] pos = MRopePositions.Build(ids, ImagePad, [new MRopeImageGrid(1, 2, 3)], out int next);
        int n = ids.Length;

        Assert.Equal([0, 1], new[] { pos[0], pos[1] });                              // text: all axes together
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
    public void ChatEncoder_ImagePiece_FramesThePlaceholdersBetweenStartAndEnd()
    {
        IReadOnlyList<Qwen4ChatEncoder.Message> messages =
        [
            new Qwen4ChatEncoder.Message("user", null, Pieces: [new Qwen4ChatEncoder.Piece("hi"), new Qwen4ChatEncoder.Piece(null, 3)]),
        ];
        IReadOnlyList<Qwen4ChatEncoder.Segment> segments = Qwen4ChatEncoder.Encode(messages, "off", vision: new Qwen4ChatEncoder.VisionLayout(VisionStart, ImagePad, VisionEnd));

        int[][] runs = segments.Where(s => s.RawIds is not null).Select(s => s.RawIds!).ToArray();
        int[] run = Assert.Single(runs);
        Assert.Equal([VisionStart, ImagePad, ImagePad, ImagePad, VisionEnd], run);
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
    public void ConversationEncoder_RefusesVideoBlocks_ByName()
    {
        Qwen4ConversationEncoder encoder = new(new Qwen4ChatEncoder.VisionLayout(VisionStart, ImagePad, VisionEnd));
        ChatMessage message = new("user", "") { Blocks = [new TextBlock("describe"), new FakeVideoBlock()] };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => encoder.ResolveParserState([message], new EncodeOptions()));
        Assert.Contains("video", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ConversationEncoder_RefusesImageBlocks_WithoutAVisionLayout()
    {
        Qwen4ConversationEncoder encoder = new();
        ChatMessage message = new("user", "") { Blocks = [new ImageBlock(0)] };
        EncodeOptions options = new() { Images = [new ImageGrid(3, 2)] };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => encoder.ResolveParserState([message], options));
        Assert.Contains("vision", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    private sealed record FakeVideoBlock : ContentBlock;
}
