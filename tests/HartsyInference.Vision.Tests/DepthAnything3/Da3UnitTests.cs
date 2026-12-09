using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Vision.Tests.DepthAnything3;

/// <summary>Depth Anything 3's pieces that need no weights: the view order, the RoPE channel order and tables, the input sizes and the camera maths.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class Da3UnitTests
{
    [Theory]
    [InlineData(3, 0)]
    [InlineData(3, 1)]
    [InlineData(3, 2)]
    [InlineData(5, 3)]
    [InlineData(5, 4)]
    public void ReferenceOrder_PutsTheReferenceFirst_AndRestoreUndoesIt(int views, int reference)
    {
        int[] order = Da3ReferenceView.Order(views, reference);
        int[] restore = Da3ReferenceView.Restore(views, reference);

        Assert.Equal(reference, order[0]);
        Assert.Equal([.. Enumerable.Range(0, views)], [.. order.Order()]);
        // The others keep their order.
        Assert.Equal([.. Enumerable.Range(0, views).Where(v => v != reference)], order[1..]);
        for (int view = 0; view < views; view++) Assert.Equal(view, order[restore[view]]);
    }

    [Fact]
    public void ReferenceOrder_MatchesTheUpstreamExample() =>
        Assert.Equal([2, 0, 1, 3, 4], Da3ReferenceView.Order(5, 2));

    [Fact]
    public void Select_FirstAndMiddle_NeedNoFeatures()
    {
        float[] cls = new float[5 * 4];
        Assert.Equal(0, Da3ReferenceView.Select(cls, 5, 4, Da3ReferenceStrategy.First));
        Assert.Equal(2, Da3ReferenceView.Select(cls, 5, 4, Da3ReferenceStrategy.Middle));
        Assert.Equal(0, Da3ReferenceView.Select(cls, 1, 4, Da3ReferenceStrategy.SaddleBalanced));
    }

    [Fact]
    public void Select_SaddleBalanced_PrefersTheViewBetweenTheExtremes()
    {
        // Views 0 and 1 are near copies (similar, equal norm); view 2 is far off with a larger norm; view 3 sits in between on every metric.
        float[] cls =
        [
            1f, 0.00f, 0f, 0f,
            1f, 0.05f, 0f, 0f,
            0f, 0.00f, 3f, 0f,
            0.6f, 0.00f, 0.6f, 0f,
        ];
        int chosen = Da3ReferenceView.Select(cls, 4, 4, Da3ReferenceStrategy.SaddleBalanced);
        Assert.InRange(chosen, 0, 3);
        Assert.Equal(chosen, Da3ReferenceView.Select(cls, 4, 4, Da3ReferenceStrategy.SaddleBalanced));
    }

    [Fact]
    public void ChannelOrder_IsAPermutation_ThatMakesTheHalfSplitRotationARotateHalf()
    {
        int[] order = Da3RopeTables.ChannelOrder(64);
        Assert.Equal(Enumerable.Range(0, 64), order.Order());
        // [y1 | x1 | y2 | x2] from upstream's [y1 | y2 | x1 | x2]: the new position 16 reads old 32 (x1), position 32 reads old 16 (y2).
        Assert.Equal(0, order[0]);
        Assert.Equal(32, order[16]);
        Assert.Equal(16, order[32]);
        Assert.Equal(48, order[48]);
    }

    [Fact]
    public unsafe void RopeTables_RotatePrefixTokensNotAtAll_AndPatchesByTheirGridPosition()
    {
        (Tensor cos, Tensor sin) = Da3RopeTables.PerView(2, 3, 4, 64);
        using (cos)
        using (sin)
        {
            Assert.Equal(new TensorShape(2, 13, 64), cos.Shape);
            float* c = (float*)cos.DataPointer, s = (float*)sin.DataPointer;
            for (int i = 0; i < 64; i++)
            {
                Assert.Equal(1f, c[i]);
                Assert.Equal(0f, s[i]);
            }
            // Patch (row 2, column 3) sits at (3, 4): channel 0 is the vertical frequency 1, channel 16 the horizontal one.
            long at = (1 + 2 * 4 + 3) * 64;
            Assert.Equal(MathF.Cos(3f), c[at + 0], 5);
            Assert.Equal(MathF.Sin(4f), s[at + 16], 5);
            Assert.Equal(c[at + 0], c[at + 32]);   // the two halves carry one angle
        }
    }

    [Fact]
    public unsafe void RopeTables_AllViews_PutEveryPatchAtOneOne()
    {
        (Tensor cos, Tensor sin) = Da3RopeTables.AllViews(3, 2, 2, 64);
        using (cos)
        using (sin)
        {
            Assert.Equal(new TensorShape(1, 15, 64), cos.Shape);
            float* c = (float*)cos.DataPointer;
            for (int view = 0; view < 3; view++)
            {
                Assert.Equal(1f, c[view * 5 * 64]);   // the prefix token
                for (int patch = 1; patch < 5; patch++)
                    Assert.Equal(MathF.Cos(1f), c[(view * 5 + patch) * 64], 6);
            }
        }
    }

    [Theory]
    [InlineData(1920, 1080, 504, 280)]
    [InlineData(1080, 1920, 280, 504)]
    [InlineData(500, 500, 504, 504)]
    [InlineData(378, 280, 504, 378)]   // 378 → 504 on the long side, 280 → 373.33 → 373, nearest multiple of 14 is 378
    public void ComputeSize_FollowsUpperBoundResize(int width, int height, int expectedWidth, int expectedHeight)
    {
        Da3Preprocessor preprocessor = new();
        Assert.Equal((expectedWidth, expectedHeight), preprocessor.ComputeSize(width, height));
    }

    [Fact]
    public void Preprocess_NormalizesWithImageNetStatistics_AndCropsViewsToTheSmallest()
    {
        Da3Preprocessor preprocessor = new(processRes: 28);
        byte[] a = Enumerable.Repeat((byte)255, 28 * 28 * 3).ToArray();
        byte[] b = Enumerable.Repeat((byte)0, 28 * 14 * 3).ToArray();
        using Tensor pixels = preprocessor.Preprocess([(a, 28, 28), (b, 28, 14)]);
        Assert.Equal(new TensorShape(2, 3, 14, 28), pixels.Shape);
        ReadOnlySpan<float> values = pixels.AsReadOnlySpan<float>();
        Assert.Equal((1f - 0.485f) / 0.229f, values[0], 4);
        Assert.Equal((0f - 0.485f) / 0.229f, values[(int)pixels.Shape[1] * 14 * 28 * 0 + 3 * 14 * 28], 4);
    }

    [Fact]
    public void Camera_FromPoseEncoding_InvertsTheCameraToWorldPose()
    {
        // Identity rotation, translation (1, 2, 3): world-to-camera is the same rotation with translation (-1, -2, -3); a 90 degree field of view gives f = size / 2.
        float[] encoding = [1f, 2f, 3f, 0f, 0f, 0f, 1f, MathF.PI / 2, MathF.PI / 2];
        Da3Camera camera = Da3Camera.FromPoseEncoding(encoding, 280, 378);
        Assert.Equal([1, 0, 0, -1, 0, 1, 0, -2, 0, 0, 1, -3], camera.WorldToCamera, new DoubleTolerance(1e-9));
        Assert.Equal(378 / 2.0, camera.Fx, 4);
        Assert.Equal(280 / 2.0, camera.Fy, 4);
        Assert.Equal(378 / 2.0, camera.Cx, 9);
        Assert.Equal(280 / 2.0, camera.Cy, 9);
    }

    [Fact]
    public void Camera_RotatesWithTheQuaternion()
    {
        // 90 degrees about z (scalar-last quaternion): camera-to-world sends x to y, so world-to-camera sends y to x.
        float s = MathF.Sqrt(0.5f);
        Da3Camera camera = Da3Camera.FromPoseEncoding([0f, 0f, 0f, 0f, 0f, s, s, 1f, 1f], 100, 100);
        double[] w2c = camera.WorldToCamera;
        Assert.Equal(0, w2c[0], 6);
        Assert.Equal(1, w2c[1], 6);   // camera x = world y
        Assert.Equal(-1, w2c[4], 6);
        Assert.Equal(0, w2c[5], 6);
    }

    [Fact]
    public void PositionEmbedding_IsScaledByOneTenth_AndSplitsHorizontalThenVertical()
    {
        float[] embedding = Da3DualHead.PositionEmbedding(8, 4, 3, 40, 30);
        Assert.Equal(8 * 3 * 4, embedding.Length);
        // Channel 0 is sin(u·ω₀) with ω₀ = 1: u is the horizontal coordinate, so it grows along x and is constant down a column.
        Assert.Equal(embedding[0 * 12 + 0 * 4 + 1], embedding[0 * 12 + 2 * 4 + 1]);
        Assert.NotEqual(embedding[0 * 12 + 0 * 4 + 0], embedding[0 * 12 + 0 * 4 + 1]);
        // Channel 4 starts the vertical half: it varies down a column.
        Assert.NotEqual(embedding[4 * 12 + 0 * 4 + 0], embedding[4 * 12 + 2 * 4 + 0]);
        Assert.All(embedding, v => Assert.InRange(MathF.Abs(v), 0f, 0.1f + 1e-6f));
    }

    [Fact]
    public void FromWeights_RefusesACheckpointThatIsNotDepthAnything3()
    {
        Dictionary<string, Tensor> weights = new() { ["unrelated.weight"] = new Tensor(new TensorShape(2), DType.F32) };
        Assert.Throws<NotSupportedException>(() => Da3Preset.FromWeights(weights));
    }

    [Fact]
    public void FromWeights_RefusesAMonoCheckpoint_WithoutACameraToken()
    {
        Dictionary<string, Tensor> weights = new()
        {
            ["model.backbone.pretrained.cls_token"] = new Tensor(new TensorShape(1, 1, 1024), DType.F32),
        };
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => Da3Preset.FromWeights(weights));
        Assert.Contains("mono or metric", error.Message);
    }

    [Fact]
    public void Presets_UseTheBlocksEpsilonAndTheFinalNormsDefault()
    {
        Assert.Equal(1e-6f, Da3Preset.Small.Backbone.LayerNormEps);
        Assert.Equal(1e-5f, Da3Preset.Small.Backbone.FinalNormEpsilon);
        Assert.Equal(768, Da3Preset.Small.HeadWidth);
        Assert.Equal(1536, Da3Preset.Base.HeadWidth);
    }

    [Fact]
    public void Forward_BeforeLoadWeights_Throws()
    {
        using Da3Model model = new(Da3Preset.Small);
        using CpuBackend backend = new();
        using Tensor pixels = new(new TensorShape(1, 3, 28, 28), DType.F32);
        Assert.Throws<InvalidOperationException>(() => model.Forward(backend, pixels));
    }

    private sealed class DoubleTolerance(double tolerance) : IEqualityComparer<double>
    {
        public bool Equals(double x, double y) => Math.Abs(x - y) <= tolerance;

        public int GetHashCode(double value) => 0;
    }
}
