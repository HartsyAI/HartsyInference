using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DepthAnything3;
using HartsyInference.Vision.VggtOmega;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.VggtOmega;

/// <summary>
/// The VGGT-Omega aggregator against upstream <c>vggt_omega</c> (facebookresearch/grog3d @ 0522624e, third_party/vggt-omega) run by <c>tools/parity/vggt_omega_reference.py tiny</c>:
/// a 64-wide, 4-block network with the released structure (two ViT blocks, three register tokens, a register block at 1, taps after every block), random weights saved
/// under the checkpoint's own key names with the upstream's activations for two 48 x 64 views. torch 2.6 float32 CPU, the engine's CPU F32 backend. The fixture is 5.8 MB.
/// </summary>
[Trait("Category", "Unit")]
public sealed class VggtOmegaAggregatorTests(ITestOutputHelper output)
{
    private const string Fixture = "Fixtures/vggt_omega_tiny.safetensors";

    private static readonly VggtOmegaConfig Tiny = new()
    {
        Dim = 64, Depth = 4, VitDepth = 2, Heads = 1, Registers = 3, RegisterBlocks = [1], Taps = [0, 1, 2, 3], StorageTokens = 4, Features = 8, DenseChannels = [4, 8, 8, 8],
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
            Assert.Equal(new TensorShape(2, 16, 128), tokens.Taps[i].Shape);
            Compare($"ref.tap{i}", tokens.Taps[i].AsReadOnlySpan<float>().ToArray(), weights, failures);
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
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
        Assert.Equal(new TensorShape(1, 32, 64), shapes["inter0"]);
        Assert.Equal(new TensorShape(1, 8, 64), shapes["inter1"]);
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
