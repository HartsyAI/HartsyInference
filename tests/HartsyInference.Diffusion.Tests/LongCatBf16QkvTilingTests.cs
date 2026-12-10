using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The BF16 route's self-attention projection on CPU (ProjectSelfBf16) run over row tiles matches the untiled one, bit for bit: the projection is
/// row-wise, so a tile height that leaves a short last tile at the seam must not change the forward. The knob is on and every qkv weight is BF16, so the
/// route is the host BF16 one and not the shared projection.</summary>
[Collection(GlobalKnobStore.Name)]
public sealed class LongCatBf16QkvTilingTests : IDisposable
{
    private readonly LongCatConfig _config = LongCatTestData.Tiny;
    private readonly Dictionary<string, Tensor> _weights;
    private readonly CpuBackend _backend = new();

    public LongCatBf16QkvTilingTests()
    {
        _weights = LongCatTestData.Weights(_config, 61);
        foreach (string key in _weights.Keys.Where(k => k.EndsWith(".attn.qkv.weight", StringComparison.Ordinal)).ToList())
        {
            Tensor f32 = _weights[key];
            _weights[key] = f32.CastTo(DType.BF16);
            f32.Dispose();
        }
    }

    public void Dispose()
    {
        LongCatTestData.DisposeAll(_weights);
        _backend.Dispose();
    }

    [Fact]
    public void ATiledBf16QkvMatchesTheUntiledForwardBitForBit()
    {
        using Tensor latent = LongCatTestData.Latent(_config, 5, 4, 4, 2);
        using Tensor text = LongCatTestData.Encoder(_config, 5, 5);
        LongCatConditioning conditioning = new(NumCondLatents: 1);

        // 20 tokens (5 frames × 4): tiles of 3 leave a short last tile at every seam.
        float[] untiled = Forward(latent, text, conditioning, tileRows: int.MaxValue);
        float[] tiled = Forward(latent, text, conditioning, tileRows: 3);
        Assert.Equal(untiled.Length, tiled.Length);
        for (int i = 0; i < untiled.Length; i++)
            Assert.Equal(BitConverter.SingleToInt32Bits(untiled[i]), BitConverter.SingleToInt32Bits(tiled[i]));
    }

    private float[] Forward(Tensor latent, Tensor text, LongCatConditioning conditioning, int tileRows)
    {
        using LongCatTransformer transformer = new(_config);
        using (KnobProfile.Create("bf16-qkv-tiling").With(EngineKnobs.LongcatBf16Residual, true).Push())
        {
            transformer.LoadWeights(_weights);
        }
        for (int b = 0; b < transformer.BlockCount; b++)
            ((LongCatBlock)transformer.GetBlock(b)).SetQkvTileRows(tileRows);
        using Tensor output = transformer.Forward(_backend, latent, text, conditioning.FrameTimesteps(300f, 5), in conditioning);
        return output.AsReadOnlySpan<float>().ToArray();
    }
}
