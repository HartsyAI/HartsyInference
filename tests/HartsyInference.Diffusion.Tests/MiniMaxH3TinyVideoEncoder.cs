using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Diffusion.Tests.Duo;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A video VAE encoder on random weights: four channels through four stages that halve space each and halve time
/// twice, as the released stack does, with 32-pixel tiles.</summary>
internal sealed class MiniMaxH3TinyVideoEncoder : IDisposable
{
    private const int Width = 4, LatentMoments = 48;
    private readonly Dictionary<string, Tensor> _weights = [];

    public MiniMaxH3TinyVideoEncoder()
    {
        int seed = 100;
        Add("encoder.conv_in.weight", [Width, 3, 3, 3, 3], ref seed);
        Add("encoder.conv_in.bias", [Width], ref seed);
        for (int i = 0; i < 4; i++)
        {
            string p = $"encoder.down.{i}.block.0";
            Add($"{p}.norm1.weight", [Width], ref seed, offset: 1f);
            Add($"{p}.norm1.bias", [Width], ref seed);
            Add($"{p}.norm2.weight", [Width], ref seed, offset: 1f);
            Add($"{p}.norm2.bias", [Width], ref seed);
            Add($"{p}.conv1.weight", [Width, Width, 3, 3, 3], ref seed);
            Add($"{p}.conv1.bias", [Width], ref seed);
            Add($"{p}.conv2.weight", [Width, Width, 3, 3, 3], ref seed);
            Add($"{p}.conv2.bias", [Width], ref seed);
            Add($"encoder.down.{i}.downsample.conv.weight", [Width, Width, 3, 3, 3], ref seed);
            Add($"encoder.down.{i}.downsample.conv.bias", [Width], ref seed);
        }
        Add("encoder.norm_out.weight", [Width], ref seed, offset: 1f);
        Add("encoder.norm_out.bias", [Width], ref seed);
        Add("encoder.conv_out.weight", [LatentMoments, Width, 3, 3, 3], ref seed);
        Add("encoder.conv_out.bias", [LatentMoments], ref seed);
        Add("quant_conv.weight", [LatentMoments, LatentMoments, 1, 1, 1], ref seed);
        Add("quant_conv.bias", [LatentMoments], ref seed);
        Encoder = new MiniMaxH3VideoVaeEncoder(new MiniMaxH3VideoVaeConfig
        {
            EncoderBaseChannels = Width,
            EncoderChannelMult = [1, 1, 1, 1],
            EncoderSpaceDown = [2, 2, 2, 2],
            EncoderTimeDown = [1, 2, 2, 1],
            EncoderResBlocks = 1,
            EncoderNormGroups = 2,
            TileSize = 32,
            TileOverlapMin = 16,
        });
        Encoder.LoadWeights(_weights);
    }

    public MiniMaxH3VideoVaeEncoder Encoder { get; }

    public void Dispose()
    {
        Encoder.Dispose();
        foreach (Tensor tensor in _weights.Values)
        {
            tensor.Dispose();
        }
    }

    private void Add(string key, long[] shape, ref int seed, float offset = 0f)
    {
        TensorShape tensorShape = new(shape);
        float[] values = MiniMaxH3DuoForwardTests.Values(seed++, (int)tensorShape.ElementCount, 0.2f);
        for (int i = 0; i < values.Length; i++)
        {
            values[i] += offset;
        }
        _weights[key] = MiniMaxH3DuoForwardTests.MakeTensor(tensorShape, values);
    }
}
