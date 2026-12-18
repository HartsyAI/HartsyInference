using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DepthAnything3;
using HartsyInference.Vision.VggtOmega;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.VggtOmega;

/// <summary>
/// The VGGT-Omega aggregator against upstream <c>vggt_omega</c> (facebookresearch/grog3d @ 0522624e, third_party/vggt-omega) run by <c>tools/parity/vggt_omega_reference.py tiny</c>:
/// a 128-wide, 4-block network of two heads with the released structure (one ViT block, three register tokens, a register block at 1, taps after every block, a camera trunk
/// of two blocks), random weights saved under the checkpoint's own key names with the upstream's activations for two 48 x 64 views. What the released file holds is
/// kept: the key-bias masks of the aggregator are all zero (the stored biases do not act), the camera trunk's are 1/0/1, and the ViT's rope periods are rounded to bfloat16.
/// torch 2.6 float32 CPU, the engine's CPU F32 backend. The fixture is 14 MB.
/// </summary>
[Trait("Category", "Unit")]
public sealed class VggtOmegaAggregatorTests(ITestOutputHelper output)
{
    private const string Fixture = "Fixtures/vggt_omega_tiny.safetensors";

    private static readonly VggtOmegaConfig Tiny = new()
    {
        Dim = 128, Depth = 4, VitDepth = 1, Heads = 2, Registers = 3, RegisterBlocks = [1], Taps = [0, 1, 2, 3], StorageTokens = 4, Features = 8, DenseChannels = [4, 8, 8, 8],
        CameraDepth = 2,
    };

    [Fact]
    public void EveryStage_MatchesTheUpstreamAggregator()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        using VggtOmegaAggregator aggregator = new(Tiny);
        aggregator.LoadWeights(weights);

        using CpuBackend backend = new();
        Dictionary<string, float[]> seen = [];
        using VggtOmegaTokens tokens = aggregator.Encode(backend, weights["in.images"], (name, tensor) => seen[name] = tensor.AsReadOnlySpan<float>().ToArray());

        List<string> failures = [];
        foreach (string name in new[] { "patch_embed", "frame0", "frame1", "inter0", "inter1" })
        {
            Compare($"ref.{name}", seen[name], weights, failures);
        }

        for (int i = 0; i < tokens.Taps.Length; i++)
        {
            Assert.Equal(new TensorShape(2, 16, 256), tokens.Taps[i].Shape);
            Compare($"ref.tap{i}", tokens.Taps[i].AsReadOnlySpan<float>().ToArray(), weights, failures);
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    [Fact]
    public void ATokenCancelledBetweenBlocks_StopsTheEncode_AfterThatBlock()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        using VggtOmegaAggregator aggregator = new(Tiny);
        aggregator.LoadWeights(weights);
        using CpuBackend backend = new();
        using CancellationTokenSource source = new();
        List<string> seen = [];

        Assert.Throws<OperationCanceledException>(() => aggregator.Encode(
            backend,
            weights["in.images"],
            (name, _) =>
            {
                seen.Add(name);
                if (name == "inter0")
                {
                    source.Cancel();
                }
            },
            source.Token));

        Assert.Contains("inter0", seen);
        Assert.DoesNotContain("frame1", seen);
    }

    [Fact]
    public void TheHeads_MatchTheUpstreamHeads()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        using VggtOmegaAggregator aggregator = new(Tiny);
        aggregator.LoadWeights(weights);
        using VggtOmegaCameraHead camera = new(Tiny);
        camera.LoadWeights(weights);
        VggtOmegaDenseHead dense = new(Tiny);
        dense.LoadWeights(weights);

        using CpuBackend backend = new();
        using VggtOmegaTokens tokens = aggregator.Encode(backend, weights["in.images"]);
        float[] pose = camera.Forward(backend, tokens);
        Dictionary<string, float[]> seen = [];
        VggtOmegaDense output = dense.Forward(backend, tokens, 48, 64, (name, tensor) => seen[name] = tensor.AsReadOnlySpan<float>().ToArray());

        List<string> failures = [];
        Compare("ref.pose_enc", pose, weights, failures);
        Compare("ref.camera_token", tokens.CameraTokens(), weights, failures);
        Compare("ref.dense_fused", seen["dense_fused"], weights, failures);
        Compare("ref.depth", output.Depth, weights, failures);
        Compare("ref.depth_conf", output.Confidence, weights, failures);
        Assert.Equal((2, 48, 64), (output.Views, output.Height, output.Width));

        // The cameras: extrinsics are the rotation of the quaternion and the translation as they stand; intrinsics come from the two fields of view.
        ReadOnlySpan<float> extrinsics = weights["ref.extrinsics"].AsReadOnlySpan<float>(), intrinsics = weights["ref.intrinsics"].AsReadOnlySpan<float>();
        for (int v = 0; v < 2; v++)
        {
            Da3Camera camera3 = Da3Camera.FromCameraFromWorldEncoding(pose.AsSpan(v * 9, 9), 48, 64);
            for (int i = 0; i < 12; i++)
            {
                Assert.InRange(Math.Abs(camera3.WorldToCamera[i] - extrinsics[v * 12 + i]), 0, 1e-5);
            }

            Assert.InRange(Math.Abs(camera3.Fx - intrinsics[v * 9]) / intrinsics[v * 9], 0, 1e-5);
            Assert.InRange(Math.Abs(camera3.Fy - intrinsics[v * 9 + 4]) / intrinsics[v * 9 + 4], 0, 1e-5);
            Assert.Equal(32.0, camera3.Cx);
            Assert.Equal(24.0, camera3.Cy);
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    [Fact]
    public void ARegisterBlock_LetsOnlyTheCameraAndRegisterTokensTalk()
    {
        // The register block's output holds the camera and register rows of both views and nothing else: 2 views x (1 camera + 3 registers).
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        using VggtOmegaAggregator aggregator = new(Tiny);
        aggregator.LoadWeights(weights);
        using CpuBackend backend = new();
        Dictionary<string, TensorShape> shapes = [];
        using VggtOmegaTokens tokens = aggregator.Encode(backend, weights["in.images"], (name, tensor) => shapes[name] = tensor.Shape);
        Assert.Equal(new TensorShape(1, 32, 128), shapes["inter0"]);
        Assert.Equal(new TensorShape(1, 8, 128), shapes["inter1"]);
    }

    [Fact]
    public void TheStoredBiasesOfAMaskedBlock_DoNotAct()
    {
        // The released aggregator stores biases next to all-zero masks, and upstream multiplies them in: scaling a stored bias must change nothing.
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        IReadOnlyDictionary<string, Tensor> original = loader.GetAllTensors();
        Dictionary<string, Tensor> changed = new(original, StringComparer.Ordinal);
        List<Tensor> made = [];
        foreach (string block in new[] { "aggregator.frame_blocks.0", "aggregator.inter_frame_blocks.1", "aggregator.patch_embed.blocks.0" })
        {
            string key = block + ".attn.qkv.bias";
            Assert.All(original[block + ".attn.qkv.bias_mask"].AsReadOnlySpan<float>().ToArray(), m => Assert.Equal(0f, m));
            Tensor scaled = new(original[key].Shape, DType.F32);
            for (int i = 0; i < scaled.ElementCount; i++)
            {
                scaled.AsSpan<float>()[i] = 7f * original[key].AsReadOnlySpan<float>()[i] + 1f;
            }

            made.Add(scaled);
            changed[key] = scaled;
        }

        try
        {
            using CpuBackend backend = new();
            using VggtOmegaAggregator reference = new(Tiny);
            reference.LoadWeights(original);
            using VggtOmegaTokens want = reference.Encode(backend, original["in.images"]);
            using VggtOmegaAggregator other = new(Tiny);
            other.LoadWeights(changed);
            using VggtOmegaTokens got = other.Encode(backend, original["in.images"]);
            for (int i = 0; i < want.Taps.Length; i++)
            {
                Assert.True(want.Taps[i].AsReadOnlySpan<float>().SequenceEqual(got.Taps[i].AsReadOnlySpan<float>()), $"tap {i} changed with a masked bias");
            }
        }
        finally
        {
            foreach (Tensor t in made)
            {
                t.Dispose();
            }
        }
    }

    [Fact]
    public void MoreViewsThanAChunk_GiveEachViewItsOwnMaps()
    {
        // Ten views are two chunks (8 and 2); the scene's two views repeated five times must give the two views' maps five times, chunk edge or not.
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        using VggtOmegaAggregator aggregator = new(Tiny);
        aggregator.LoadWeights(weights);
        VggtOmegaDenseHead dense = new(Tiny);
        dense.LoadWeights(weights);
        using CpuBackend backend = new();
        using VggtOmegaTokens two = aggregator.Encode(backend, weights["in.images"]);
        VggtOmegaDense baseline = dense.Forward(backend, two, 48, 64);

        const int repeats = 5;
        Tensor[] taps = new Tensor[two.Taps.Length];
        for (int i = 0; i < taps.Length; i++)
        {
            taps[i] = new Tensor(new TensorShape(2 * repeats, two.Taps[i].Shape[1], two.Taps[i].Shape[2]), DType.F32);
            Span<float> target = taps[i].AsSpan<float>();
            for (int r = 0; r < repeats; r++)
            {
                two.Taps[i].AsReadOnlySpan<float>().CopyTo(target.Slice(r * (int)two.Taps[i].ElementCount, (int)two.Taps[i].ElementCount));
            }
        }

        using VggtOmegaTokens ten = new(taps, 2 * repeats, two.GridHeight, two.GridWidth, two.PatchStart);
        VggtOmegaDense chunked = dense.Forward(backend, ten, 48, 64);
        Assert.Equal((2 * repeats, 48, 64), (chunked.Views, chunked.Height, chunked.Width));
        int map = 48 * 64;
        for (int v = 0; v < 2 * repeats; v++)
        {
            for (int i = 0; i < map; i++)
            {
                Assert.InRange(Math.Abs(chunked.Depth[v * map + i] - baseline.Depth[(v % 2) * map + i]), 0, 1e-6 * Math.Max(1, baseline.Depth[(v % 2) * map + i]));
                Assert.InRange(Math.Abs(chunked.Confidence[v * map + i] - baseline.Confidence[(v % 2) * map + i]), 0, 1e-6 * Math.Max(1, baseline.Confidence[(v % 2) * map + i]));
            }
        }
    }

    [Fact]
    public void TheCameraTrunkMask_KeepsTheQueryAndValueBiasesAndDropsTheKeyBias()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        ReadOnlySpan<float> mask = weights["camera_head.trunk.0.attn.qkv.bias_mask"].AsReadOnlySpan<float>();
        int width = mask.Length / 3;
        Assert.Equal(1f, mask[0]);
        Assert.Equal(0f, mask[width]);
        Assert.Equal(1f, mask[2 * width]);
        // The pose of the fixture needs the biases to act: it matches upstream only if the camera head keeps them.
        using VggtOmegaAggregator aggregator = new(Tiny);
        aggregator.LoadWeights(weights);
        using VggtOmegaCameraHead camera = new(Tiny);
        camera.LoadWeights(weights);
        using CpuBackend backend = new();
        using VggtOmegaTokens tokens = aggregator.Encode(backend, weights["in.images"]);
        float[] pose = camera.Forward(backend, tokens);
        List<string> failures = [];
        Compare("ref.pose_enc", pose, weights, failures);
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    [Fact]
    public void TheRopePeriods_AreTheCheckpointsOwn()
    {
        // The ViT's periods are bfloat16 values, up to 0.08 off the computed ones in the released file; the fixture keeps that.
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        ReadOnlySpan<float> stored = loader.GetAllTensors()["aggregator.patch_embed.rope_embed.periods"].AsReadOnlySpan<float>();
        Assert.Equal(16, stored.Length);
        double worst = 0;
        for (int k = 0; k < stored.Length; k++)
        {
            worst = Math.Max(worst, Math.Abs(stored[k] - Math.Pow(100.0, 2.0 * k / 32.0)));
        }

        Assert.True(worst > 0.01, $"the fixture's ViT periods are not bfloat16-rounded (largest gap {worst}).");
    }

    [Fact]
    public void AKeyBiasMaskThatIsNotOneZeroOne_IsRefused()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        Dictionary<string, Tensor> weights = new(loader.GetAllTensors(), StringComparer.Ordinal);
        using Tensor mask = new(weights["aggregator.frame_blocks.0.attn.qkv.bias_mask"].Shape, DType.F32);
        mask.AsSpan<float>().Fill(1f);   // the key third is not masked
        weights["aggregator.frame_blocks.0.attn.qkv.bias_mask"] = mask;
        using VggtOmegaAggregator aggregator = new(Tiny);
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => aggregator.LoadWeights(weights));
        Assert.Contains("bias_mask", error.Message);
    }

    [Fact]
    public void ABiasThatIsNotFloat32_IsRefusedBeforeTheMaskReadsIt()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        Dictionary<string, Tensor> weights = new(loader.GetAllTensors(), StringComparer.Ordinal);
        using Tensor half = weights["aggregator.frame_blocks.0.attn.qkv.bias"].CastTo(DType.F16);
        weights["aggregator.frame_blocks.0.attn.qkv.bias"] = half;
        using VggtOmegaAggregator aggregator = new(Tiny);

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => aggregator.LoadWeights(weights));

        Assert.Contains("float32 bias", error.Message);
    }

    [Fact]
    public void AMissingNeckWeight_IsNamed_AndAMisshapenOneIsRefused()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        Dictionary<string, Tensor> weights = new(loader.GetAllTensors(), StringComparer.Ordinal);
        string key = "dense_head.resize_layers.1.weight";
        Tensor original = weights[key];
        weights.Remove(key);
        InvalidOperationException missing = Assert.Throws<InvalidOperationException>(() => new VggtOmegaDenseHead(Tiny).LoadWeights(weights));
        Assert.Contains(key, missing.Message);

        using Tensor wrong = new(new TensorShape(original.ElementCount + 1), DType.F32);
        weights[key] = wrong;
        InvalidOperationException misshapen = Assert.Throws<InvalidOperationException>(() => new VggtOmegaDenseHead(Tiny).LoadWeights(weights));
        Assert.Contains(key, misshapen.Message);
    }

    [Fact]
    public void EveryKeyOfTheFixture_IsKnown_AndAnExtraOneIsReported()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        Dictionary<string, Tensor> weights = new(loader.GetAllTensors(), StringComparer.Ordinal);
        int known = VggtOmegaKeys.Aggregator(Tiny).Count + VggtOmegaKeys.CameraHead(Tiny).Count + VggtOmegaKeys.DenseHead().Count;
        Assert.Equal(known, weights.Keys.Count(k => k.StartsWith("aggregator.") || k.StartsWith("camera_head.") || k.StartsWith("dense_head.")));
        using Tensor extra = new(new TensorShape(1), DType.F32);
        weights["dense_head.scratch.refinenet1.extra.weight"] = extra;
        VggtOmegaDenseHead dense = new(Tiny);
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => dense.LoadWeights(weights));
        Assert.Contains("refinenet1.extra.weight", error.Message);
    }

    [Fact]
    public void AMissingWeight_IsNamed()
    {
        using SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, Fixture));
        Dictionary<string, Tensor> weights = new(loader.GetAllTensors(), StringComparer.Ordinal);
        weights.Remove("aggregator.inter_frame_blocks.2.attn.k_norm.bias");
        using VggtOmegaAggregator aggregator = new(Tiny);
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() => aggregator.LoadWeights(weights));
        Assert.Contains("inter_frame_blocks.2.attn.k_norm.bias", error.Message);
    }

    private void Compare(string key, float[] actual, IReadOnlyDictionary<string, Tensor> weights, List<string> failures)
    {
        ReadOnlySpan<float> want = weights[key].AsReadOnlySpan<float>();
        if (want.Length != actual.Length)
        {
            failures.Add($"{key}: {actual.Length} values, reference {want.Length}");
            return;
        }

        double worst = 0, scale = 0;
        for (int i = 0; i < actual.Length; i++)
        {
            worst = Math.Max(worst, Math.Abs(actual[i] - want[i]));
            scale = Math.Max(scale, Math.Abs(want[i]));
        }

        output.WriteLine($"{key}: max abs {worst:E2} (largest value {scale:F3})");
        if (!(worst <= 1e-4 * Math.Max(1.0, scale)))
        {
            failures.Add($"{key}: max abs {worst:E3} against {scale:F3}");
        }
    }
}
