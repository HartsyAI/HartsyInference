using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.Vision.Matting.BiRefNet;

namespace HartsyInference.Vision.Tests.Matting;

public sealed class BiRefNetV2ProfileTests
{
    [Fact]
    public void LiteBorrowsF32ExceptForReshapedLinearLayersAndWidensBf16Once()
    {
        string file = Path.Combine(AppContext.BaseDirectory, "Fixtures", "birefnet_v2_lite_shapes.json");
        Dictionary<string, long[]> shapes = JsonSerializer.Deserialize<Dictionary<string, long[]>>(File.ReadAllText(file))!;
        BiRefNetHostProfile f32 = Inspect(shapes, DType.F32);
        Assert.Equal(192, f32.JoinedChannels);
        Assert.Equal(528, f32.GateChannels);
        Assert.Equal(4 * 2 * 64 * 128 * sizeof(float), f32.OwnedBytes);
        Assert.Equal(f32.OwnedBytes, f32.LoadPeakBytes);
        BiRefNetHostProfile bf16 = Inspect(shapes, DType.BF16);
        Assert.True(bf16.OwnedBytes > 12 * 384 * 384 * sizeof(float));
        Assert.Equal(bf16.OwnedBytes, bf16.LoadPeakBytes);
        // DINOv3 ignores an optional mask token during inference.
        shapes["bb.embeddings.mask_token"] = [1, 1, 384];
        Assert.Equal(bf16, Inspect(shapes, DType.BF16));
        shapes["decoder.inward_refs.4.gate.branch_3x3.1.weight"] = [32, 48, 1, 1];
        Assert.Throws<InvalidDataException>(() => Inspect(shapes, DType.BF16));
    }

    private static BiRefNetHostProfile Inspect(Dictionary<string, long[]> shapes, DType dtype)
    {
        Dictionary<string, Tensor> weights = [];
        try
        {
            foreach ((string name, long[] shape) in shapes) weights.Add(name, new Tensor(new TensorShape(shape), dtype));
            return Assert.IsType<BiRefNetHostProfile>(BiRefNetHostProfile.Inspect(BiRefNetCheckpointConverter.Convert(weights), 0));
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }
}
