using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DepthAnything3;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Tests.Shared;

/// <summary>Random weights for a Depth Anything 3 any-view model in the official names (backbone, dual head with the ray branch's LayerNorm stored once, camera decoder), so tests of
/// the model, the service, the CLI and the API run without a checkpoint. Scaled by fan-in so activations stay finite through a SMALL-sized stack. Test support only.</summary>
internal static class Da3RandomWeights
{
    private static readonly Lazy<string> SmallFile = new(WriteSmallFile);

    /// <summary>A SMALL-shaped (384 wide, 12 blocks) random checkpoint on disk, written once per process and deleted when it ends. The service reads it as a real SMALL file.</summary>
    public static string SmallCheckpoint() => SmallFile.Value;

    /// <summary>The whole model's tensors for <paramref name="preset"/>.</summary>
    public static Dictionary<string, Tensor> Model(Da3Preset preset, int seed)
    {
        Random r = new(seed);
        Dictionary<string, Tensor> w = Backbone(r, preset.Backbone, preset.AltStart);
        int f = preset.Features, half = f / 2, inWidth = preset.HeadWidth;
        int[] oc = preset.OutChannels;
        string h = "model.head.";
        void Conv(string name, long outC, long inC, long k, bool bias = true)
        {
            w[h + name + ".weight"] = Make(r, 1.0 / Math.Sqrt(inC * k * k), outC, inC, k, k);
            if (bias) w[h + name + ".bias"] = Make(r, 0.05, outC);
        }
        w[h + "norm.weight"] = Ones(r, inWidth); w[h + "norm.bias"] = Make(r, 0.05, inWidth);
        for (int i = 0; i < 4; i++)
        {
            Conv($"projects.{i}", oc[i], inWidth, 1);
            Conv($"scratch.layer{i + 1}_rn", f, oc[i], 3, bias: false);
        }
        Conv("resize_layers.0", oc[0], oc[0], 4);
        Conv("resize_layers.1", oc[1], oc[1], 2);
        Conv("resize_layers.3", oc[3], oc[3], 3);
        foreach (string suffix in new[] { "", "_aux" })
        {
            for (int i = 1; i <= 4; i++)
            {
                string block = $"scratch.refinenet{i}{suffix}";
                Conv(block + ".out_conv", f, f, 1);
                for (int unit = i == 4 ? 2 : 1; unit <= 2; unit++)
                    for (int c = 1; c <= 2; c++) Conv($"{block}.resConfUnit{unit}.conv{c}", f, f, 3);
            }
        }
        Conv("scratch.output_conv1", half, f, 3);
        Conv("scratch.output_conv2.0", 32, half, 3);
        Conv("scratch.output_conv2.2", 2, 32, 1);
        for (int j = 0; j < 5; j++) Conv($"scratch.output_conv1_aux.3.{j}", j % 2 == 0 ? half : f, j % 2 == 0 ? f : half, 3);
        Conv("scratch.output_conv2_aux.3.0", 32, half, 3);
        w[h + "scratch.output_conv2_aux.0.2.weight"] = Ones(r, 32); w[h + "scratch.output_conv2_aux.0.2.bias"] = Make(r, 0.05, 32);
        Conv("scratch.output_conv2_aux.3.5", 7, 32, 1);

        string c0 = "model.cam_dec.";
        foreach ((string name, long outDim) in new[] { ("backbone.0", inWidth), ("backbone.2", inWidth), ("fc_t", 3), ("fc_qvec", 4), ("fc_fov.0", 2) })
        {
            w[c0 + name + ".weight"] = Make(r, 1.0 / Math.Sqrt(inWidth), outDim, inWidth);
            w[c0 + name + ".bias"] = Make(r, 0.05, outDim);
        }
        return w;
    }

    /// <summary>The whole single-view model's tensors for <paramref name="preset"/> (a mono/metric-shaped file: no camera token, no Q/K norm, no head LayerNorm, no resConfUnit1 in
    /// the coarsest fusion block, one depth channel and the sky decoder).</summary>
    public static Dictionary<string, Tensor> SingleViewModel(Da3Preset preset, int seed)
    {
        Random r = new(seed);
        Dictionary<string, Tensor> w = Backbone(r, preset.Backbone, int.MaxValue);
        w.Remove("model.backbone.pretrained.camera_token");
        int f = preset.Features, half = f / 2, width = preset.HeadWidth;
        int[] oc = preset.OutChannels;
        string h = "model.head.";
        void Conv(string name, long outC, long inC, long k, bool bias = true)
        {
            w[h + name + ".weight"] = Make(r, 1.0 / Math.Sqrt(inC * k * k), outC, inC, k, k);
            if (bias) w[h + name + ".bias"] = Make(r, 0.05, outC);
        }
        for (int i = 0; i < 4; i++)
        {
            Conv($"projects.{i}", oc[i], width, 1);
            Conv($"scratch.layer{i + 1}_rn", f, oc[i], 3, bias: false);
        }
        Conv("resize_layers.0", oc[0], oc[0], 4);
        Conv("resize_layers.1", oc[1], oc[1], 2);
        Conv("resize_layers.3", oc[3], oc[3], 3);
        for (int i = 1; i <= 4; i++)
        {
            string block = $"scratch.refinenet{i}";
            Conv(block + ".out_conv", f, f, 1);
            for (int unit = i == 4 ? 2 : 1; unit <= 2; unit++)
                for (int c = 1; c <= 2; c++) Conv($"{block}.resConfUnit{unit}.conv{c}", f, f, 3);
        }
        Conv("scratch.output_conv1", half, f, 3);
        foreach (string decoder in new[] { "output_conv2", "sky_output_conv2" })
        {
            Conv($"scratch.{decoder}.0", 32, half, 3);
            Conv($"scratch.{decoder}.2", 1, 32, 1);
        }
        return w;
    }

    /// <summary>The torch.hub-named backbone of <paramref name="preset"/>; blocks from <paramref name="qkNormFrom"/> on carry the per-head Q/K LayerNorm.</summary>
    public static Dictionary<string, Tensor> Backbone(Random r, Dinov2Preset preset, int qkNormFrom)
    {
        int hidden = preset.HiddenSize, inter = preset.IntermediateSize, headDim = hidden / preset.NumHeads, patch = preset.PatchSize;
        string p = "model.backbone.pretrained.";
        Dictionary<string, Tensor> w = new()
        {
            [p + "cls_token"] = Make(r, 0.5, 1, 1, hidden), [p + "camera_token"] = Make(r, 0.5, 1, 2, hidden),
            [p + "pos_embed"] = Make(r, 0.5, 1, 1 + preset.NumPatches, hidden),
            [p + "patch_embed.proj.weight"] = Make(r, 1.0 / Math.Sqrt(3 * patch * patch), hidden, 3, patch, patch), [p + "patch_embed.proj.bias"] = Make(r, 0.05, hidden),
            [p + "norm.weight"] = Ones(r, hidden), [p + "norm.bias"] = Make(r, 0.05, hidden),
        };
        for (int i = 0; i < preset.NumLayers; i++)
        {
            string b = $"{p}blocks.{i}.";
            w[b + "norm1.weight"] = Ones(r, hidden); w[b + "norm1.bias"] = Make(r, 0.05, hidden);
            w[b + "norm2.weight"] = Ones(r, hidden); w[b + "norm2.bias"] = Make(r, 0.05, hidden);
            w[b + "attn.qkv.weight"] = Make(r, 1.0 / Math.Sqrt(hidden), 3 * hidden, hidden); w[b + "attn.qkv.bias"] = Make(r, 0.05, 3 * hidden);
            w[b + "attn.proj.weight"] = Make(r, 1.0 / Math.Sqrt(hidden), hidden, hidden); w[b + "attn.proj.bias"] = Make(r, 0.05, hidden);
            w[b + "ls1.gamma"] = Make(r, 0.5, hidden); w[b + "ls2.gamma"] = Make(r, 0.5, hidden);
            w[b + "mlp.fc1.weight"] = Make(r, 1.0 / Math.Sqrt(hidden), inter, hidden); w[b + "mlp.fc1.bias"] = Make(r, 0.05, inter);
            w[b + "mlp.fc2.weight"] = Make(r, 1.0 / Math.Sqrt(inter), hidden, inter); w[b + "mlp.fc2.bias"] = Make(r, 0.05, hidden);
            if (i < qkNormFrom) continue;
            foreach (string name in new[] { "q_norm", "k_norm" })
            {
                w[$"{b}attn.{name}.weight"] = Ones(r, headDim);
                w[$"{b}attn.{name}.bias"] = Make(r, 0.05, headDim);
            }
        }
        return w;
    }

    public static Tensor Make(Random random, double scale, params long[] shape)
    {
        Tensor tensor = new(new TensorShape(shape), DType.F32);
        Span<float> span = tensor.AsSpan<float>();
        for (int i = 0; i < span.Length; i++) span[i] = (float)((random.NextDouble() * 2 - 1) * scale);
        return tensor;
    }

    public static Tensor Ones(Random random, params long[] shape)
    {
        Tensor tensor = Make(random, 0.1, shape);
        Span<float> span = tensor.AsSpan<float>();
        for (int i = 0; i < span.Length; i++) span[i] += 1f;
        return tensor;
    }

    private static string WriteSmallFile()
    {
        string folder = Directory.CreateTempSubdirectory("hartsy-da3-random-").FullName;
        string path = Path.Combine(folder, "model.safetensors");
        Dictionary<string, Tensor> weights = Model(Da3Preset.Small, seed: 2026);
        SafeTensorsWriter.Save(path, weights);
        foreach (Tensor tensor in weights.Values) tensor.Dispose();
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            try { Directory.Delete(folder, recursive: true); } catch (IOException) { }
        };
        return path;
    }
}
