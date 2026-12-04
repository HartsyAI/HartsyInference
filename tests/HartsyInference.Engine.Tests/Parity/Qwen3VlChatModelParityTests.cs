using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Features;
using HartsyInference.LLM.Models.Qwen3Vl;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.Parity;

/// <summary>The tiny random Qwen3-VL of <c>tests/python-reference/dump_qwen3_vl_tiny.py</c> loaded as a folder by <see cref="Qwen3VlChatModel"/>:
/// the engine's processor, vision tower (with deepstack) and decoder against transformers 4.57.1 on the same image and video, CPU F32.</summary>
public sealed unsafe class Qwen3VlChatModelParityTests : IDisposable
{
    private const double Bound = 1e-5;
    private readonly string _dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Qwen3Vl");
    private readonly SafeTensorsLoader _expected = new();
    private readonly CpuBackend _backend = new();
    private readonly Qwen3VlChatModel _model;

    public Qwen3VlChatModelParityTests()
    {
        _expected.Load(Path.Combine(_dir, "expected.safetensors"));
        _model = Qwen3VlChatModel.Open(_dir, _backend);
    }

    [Fact]
    public void Preprocessing_MatchesTheProcessors()
    {
        // Image: one 16x24 still; video: 3 frames padded to 4 by repeating the last.
        (Tensor pixels, int t, int h, int w) = _model.Processor.Preprocess(_expected.GetTensor("image_rgb"));
        using (pixels)
        {
            Assert.Equal((1, 4, 6), (t, h, w));
            AssertClose("image pixel_values", Floats("pixel_values"), pixels.AsReadOnlySpan<float>().ToArray(), 1e-6);
        }
        Tensor[] frames = Frames();
        (Tensor first, _, _, _) = _model.Processor.Preprocess([frames[0], frames[1]], 16, 16);
        (Tensor second, _, _, _) = _model.Processor.Preprocess([frames[2], frames[2]], 16, 16);
        using (first)
        using (second)
        {
            float[] video = [.. first.AsReadOnlySpan<float>(), .. second.AsReadOnlySpan<float>()];
            AssertClose("video pixel_values", Floats("pixel_values_videos"), video, 1e-6);
        }
    }

    [Fact]
    public void VisionTower_MatchesTransformersOnTheProcessorsPatches()
    {
        using Qwen3VlEncodedVision image = _model.EncodePatches(_expected.GetTensor("pixel_values"), 1, 4, 6);
        using Qwen3VlEncodedVision video = _model.EncodePatches(_expected.GetTensor("pixel_values_videos"), 2, 4, 4);
        Assert.Single(image.Blocks);
        Assert.Equal(2, video.Blocks.Count);
        AssertClose("image merged", Floats("image_embeds"), Read(image.Blocks[0].MergedTokens), Bound);
        AssertClose("video merged", Floats("video_embeds"), [.. Read(video.Blocks[0].MergedTokens), .. Read(video.Blocks[1].MergedTokens)], Bound);
        for (int k = 0; k < 3; k++)
        {
            AssertClose($"image deepstack {k}", Floats($"image_deepstack_{k}"), Read(image.Blocks[0].Deepstack[k]), Bound);
            AssertClose($"video deepstack {k}", Floats($"video_deepstack_{k}"),
                [.. Read(video.Blocks[0].Deepstack[k]), .. Read(video.Blocks[1].Deepstack[k])], Bound);
        }
    }

    [Fact]
    public void ImageAndVideoToLogits_MatchTransformers()
    {
        int[] ids = Ints("input_ids");
        int vocab = _model.Decoder.Config.Text.VocabSize;
        using Qwen3VlEncodedVision image = _model.EncodeImage(_expected.GetTensor("image_rgb"));
        using Qwen3VlEncodedVision video = _model.EncodeVideo(Frames());
        Assert.Equal(2, video.Blocks.Count);
        using Qwen3VlDecodeSession session = _model.OpenSession(new Qwen3VlSessionOptions(CaptureHiddenState: 4));
        float[] logits = session.Forward(ids, [.. image.Blocks, .. video.Blocks], (hidden, t) =>
        {
            using Tensor all = _model.Decoder.Model.ProjectLogits(_backend, hidden, t);
            return all.AsReadOnlySpan<float>()[..(t * vocab)].ToArray();
        });
        AssertClose("logits", Floats("logits"), logits, Bound);
        AssertClose("hidden_states[4]", Floats("hidden_4"), session.CapturedHiddenStates(0, ids.Length), Bound);
    }

    /// <summary>transformers' video <c>smart_resize</c> (4.57.1) with Qwen3-VL-4B's video bounds sizes a clip from its unpadded frame count;
    /// sizing from the count padded to whole temporal patches gives the second size in each pair.</summary>
    [Theory]
    [InlineData(31, 720, 1280, 672, 1184)]      // padded 32: 640x1152
    [InlineData(33, 1080, 1920, 640, 1152)]     // padded 34: 640x1120
    [InlineData(5, 2160, 3840, 1664, 2976)]     // padded 6: 1536x2720
    [InlineData(7, 2160, 3840, 1408, 2528)]     // padded 8: 1312x2336
    public void ClipSize_UsesTheUnpaddedFrameCount(int frames, int height, int width, int wantHeight, int wantWidth)
    {
        Qwen3VlVisionConfig vision = new() { PatchSize = 16, SpatialMergeSize = 2, TemporalPatchSize = 2 };
        Assert.Equal((wantHeight, wantWidth), Qwen3VlChatModel.ClipSize(frames, height, width, vision, 4096, 25_165_824));
    }

    public void Dispose()
    {
        _model.Dispose();
        _backend.Dispose();
        _expected.Dispose();
    }

    private Tensor[] Frames()
    {
        Tensor all = _expected.GetTensor("video_rgb");   // [3, 3, 16, 16]
        long frame = 3L * 16 * 16;
        return [.. Enumerable.Range(0, 3).Select(i => new Tensor((float*)all.DataPointer + i * frame, new TensorShape(3, 16, 16), DType.F32, all.Device))];
    }

    private static float[] Read(Tensor t) => new ReadOnlySpan<float>((void*)t.DataPointer, (int)t.ElementCount).ToArray();

    private int[] Ints(string name)
    {
        Tensor t = _expected.GetTensor(name);
        return new ReadOnlySpan<int>((void*)t.DataPointer, (int)t.ElementCount).ToArray();
    }

    private float[] Floats(string name) => Read(_expected.GetTensor(name));

    private static void AssertClose(string what, float[] expected, float[] actual, double bound)
    {
        Assert.Equal(expected.Length, actual.Length);
        double num = 0, den = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = expected[i] - (double)actual[i];
            num += d * d;
            den += (double)expected[i] * expected[i];
        }
        double rel = Math.Sqrt(num / Math.Max(den, 1e-30));
        Console.WriteLine($"[Qwen3VlChatModelParity] {what}: relRMS {rel:E3} (bound {bound:E0})");
        Assert.True(rel < bound, $"{what}: relRMS {rel:E3} over {bound:E0}");
    }
}
