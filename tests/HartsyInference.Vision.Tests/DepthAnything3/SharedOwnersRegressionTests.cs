using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vision.DepthAnything;
using HartsyInference.Vision.DepthAnything3;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.Tests.DepthAnything3;

/// <summary>
/// Guards the code Depth Anything V2 and Depth Anything 3 (any-view) share with the single-view models (<c>DptHead</c>, <c>Dinov2VisionEncoder</c>, the attention norm options)
/// against drifting: tiny random-weight models run on the CPU F32 lane and compared with outputs recorded from the code BEFORE the single-view head split (commit 742e18a28, the
/// parent of the Depth Anything 3 mono/metric series). The files in <c>Golden/</c> are raw little-endian float32 recordings; they were written by running this class with
/// <c>HARTSY_WRITE_GOLDEN=&lt;folder&gt;</c> on that commit, and are not regenerated from current code. Needs no checkpoint.
/// </summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class SharedOwnersRegressionTests
{
    private const string WriteVariable = "HARTSY_WRITE_GOLDEN";
    private const int Height = 28, Width = 42;

    private static Dinov2Preset TinyBackbone => new() { Name = "tiny", HiddenSize = 32, NumLayers = 6, NumHeads = 2, IntermediateSize = 64, ImageSize = 56, PatchSize = 14 };

    [Fact]
    public void DepthAnythingV2_OnTinyRandomWeights_IsUnchanged() => Check("da2_tiny", DepthAnythingV2Output(), 1e-6);

    [Fact]
    public void DepthAnything3AnyView_OnTinyRandomWeights_IsUnchanged() => Check("da3_anyview_tiny", AnyViewOutput(), 1e-6);

    private static float[] DepthAnythingV2Output()
    {
        DepthAnythingPreset preset = new() { Name = "tiny", Backbone = TinyBackbone, Features = 8, OutChannels = [4, 8, 12, 16], LayerIndices = [1, 2, 4, 5] };
        Random r = new(41);
        Dictionary<string, Tensor> w = [];
        foreach ((string key, Tensor tensor) in Da3RandomWeights.Backbone(r, preset.Backbone, int.MaxValue))
            if (!key.EndsWith("camera_token", StringComparison.Ordinal)) w[key["model.backbone.".Length..]] = tensor;
        int f = preset.Features, half = f / 2, hidden = preset.Backbone.HiddenSize;
        int[] oc = preset.OutChannels;
        void Conv(string name, long outC, long inC, long k, bool bias = true)
        {
            w["depth_head." + name + ".weight"] = Da3RandomWeights.Make(r, 1.0 / Math.Sqrt(inC * k * k), outC, inC, k, k);
            if (bias) w["depth_head." + name + ".bias"] = Da3RandomWeights.Make(r, 0.05, outC);
        }
        for (int i = 0; i < 4; i++)
        {
            Conv($"projects.{i}", oc[i], hidden, 1);
            Conv($"scratch.layer{i + 1}_rn", f, oc[i], 3, bias: false);
        }
        Conv("resize_layers.0", oc[0], oc[0], 4);
        Conv("resize_layers.1", oc[1], oc[1], 2);
        Conv("resize_layers.3", oc[3], oc[3], 3);
        for (int i = 1; i <= 4; i++)
        {
            Conv($"scratch.refinenet{i}.out_conv", f, f, 1);
            for (int unit = 1; unit <= 2; unit++)
                for (int c = 1; c <= 2; c++) Conv($"scratch.refinenet{i}.resConfUnit{unit}.conv{c}", f, f, 3);
        }
        Conv("scratch.output_conv1", half, f, 3);
        Conv("scratch.output_conv2.0", 32, half, 3);
        Conv("scratch.output_conv2.2", 1, 32, 1);

        DepthAnythingV2Model model = new(preset);
        model.LoadWeights(w);
        using CpuBackend backend = new();
        using Tensor pixels = Pixels(1, 9);
        using Tensor depth = model.Forward(backend, pixels);
        return depth.AsReadOnlySpan<float>().ToArray();
    }

    private static float[] AnyViewOutput()
    {
        Da3Preset preset = new()
        {
            Name = "tiny", Backbone = TinyBackbone with { FinalNormEps = 1e-5f }, AltStart = 2, OutLayers = [2, 3, 4, 5], Features = 8, OutChannels = [4, 8, 12, 16],
        };
        using Da3Model model = new(preset);
        model.LoadWeights(Da3RandomWeights.Model(preset, seed: 7));
        using CpuBackend backend = new();
        List<float> all = [];
        foreach (int views in new[] { 1, 3 })   // three views take the reference-view reorder path
        {
            using Tensor pixels = Pixels(views, 9);
            Da3Prediction prediction = model.Forward(backend, pixels);
            all.AddRange(prediction.Depth);
            all.AddRange(prediction.DepthConfidence);
            all.AddRange(prediction.Head.Ray);
            all.AddRange(prediction.Head.RayConfidence);
            all.AddRange(prediction.PoseEncoding);
        }
        return [.. all];
    }

    private static Tensor Pixels(int images, int seed)
    {
        Random random = new(seed);
        Tensor tensor = new(new TensorShape(images, 3, Height, Width), DType.F32);
        Span<float> span = tensor.AsSpan<float>();
        for (int i = 0; i < span.Length; i++) span[i] = (float)(random.NextDouble() * 2 - 1);
        return tensor;
    }

    private static void Check(string name, float[] actual, double tolerance)
    {
        if (Environment.GetEnvironmentVariable(WriteVariable) is { Length: > 0 } folder)
        {
            Directory.CreateDirectory(folder);
            File.WriteAllBytes(Path.Combine(folder, name + ".f32"), System.Runtime.InteropServices.MemoryMarshal.AsBytes<float>(actual).ToArray());
            return;
        }
        byte[] bytes = File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "DepthAnything3", "Golden", name + ".f32"));
        float[] expected = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, expected, 0, bytes.Length);

        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - (double)expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
        }
        double rel = Math.Sqrt(diff / expected.Length) / Math.Max(Math.Sqrt(norm / expected.Length), 1e-12);
        Assert.True(rel <= tolerance, $"{name}: relRMS {rel:E2} against the pre-split recording (limit {tolerance:E0}).");
    }
}
