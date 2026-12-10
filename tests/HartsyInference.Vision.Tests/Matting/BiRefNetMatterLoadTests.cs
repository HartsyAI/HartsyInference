using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.Vision.Matting.BiRefNet;

namespace HartsyInference.Vision.Tests.Matting;

/// <summary>Loading a whole BiRefNet-v2 and running it, without the published file: random weights under the names and shapes of
/// <c>birefnet_v2_lite_dis5k_bf16.safetensors</c>. What the network computes is the parity tests' subject; these hold how the matter loads and that the
/// network runs end to end at a size whose windows are padded.</summary>
public sealed class BiRefNetMatterLoadTests
{
    private const int Width = 544, Height = 96;   // decoder maps of 17×3 to 136×24 cells: the attention windows are padded on both sides

    [Fact]
    public void V2WithRandomWeights_GivesAMatteOfTheImagesSize()
    {
        using IBackend backend = new CpuBackend();
        using BiRefNetMatter matter = new(BiRefNetInputSize.Fixed(Width, Height));
        matter.LoadWeights(RandomV2Lite(1));

        float[] matte = matter.Matte(backend, Image(), 50, 30);

        Assert.Equal(50 * 30, matte.Length);
        Assert.All(matte, alpha => Assert.InRange(alpha, 0f, 1f));
        Assert.True(matte.Distinct().Count() > 1);
    }

    [Fact]
    public void AFailedLoad_KeepsTheNetworkLoadedBefore()
    {
        using IBackend backend = new CpuBackend();
        using BiRefNetMatter matter = new(BiRefNetInputSize.Fixed(Width, Height));
        matter.LoadWeights(RandomV2Lite(1));
        float[] before = matter.Matte(backend, Image(), 50, 30);
        Dictionary<string, Tensor> incomplete = RandomV2Lite(2);
        incomplete.Remove("decoder.conv_out1.weight");   // the last tensor the network reads

        Assert.Throws<KeyNotFoundException>(() => matter.LoadWeights(incomplete));

        Assert.Equal(before, matter.Matte(backend, Image(), 50, 30));
    }

    [Fact]
    public void AFailedFirstLoad_LeavesTheMatterWithoutANetwork()
    {
        using IBackend backend = new CpuBackend();
        using BiRefNetMatter matter = new();
        Dictionary<string, Tensor> incomplete = RandomV2Lite(1);
        incomplete.Remove("decoder.conv_out1.weight");

        Assert.Throws<KeyNotFoundException>(() => matter.LoadWeights(incomplete));

        InvalidOperationException refused = Assert.Throws<InvalidOperationException>(() => matter.Matte(backend, Image(), 50, 30));
        Assert.Contains("LoadWeights", refused.Message);
    }

    private static byte[] Image() => [.. Enumerable.Range(0, 50 * 30 * 3).Select(i => (byte)(i * 37 % 251))];

    private static Dictionary<string, Tensor> RandomV2Lite(int seed)
    {
        string file = Path.Combine(AppContext.BaseDirectory, "Fixtures", "birefnet_v2_lite_shapes.json");
        Dictionary<string, long[]> shapes = JsonSerializer.Deserialize<Dictionary<string, long[]>>(File.ReadAllText(file))!;
        Random random = new(seed);
        Dictionary<string, Tensor> weights = [];
        foreach ((string name, long[] shape) in shapes)
        {
            Tensor tensor = new(new TensorShape(shape), DType.F32);
            foreach (ref float value in tensor.AsSpan<float>()) value = shape.Length == 1 ? random.NextSingle() : (random.NextSingle() - 0.5f) * 0.2f;
            weights[name] = tensor;
        }
        return BiRefNetCheckpointConverter.Convert(weights);
    }
}
