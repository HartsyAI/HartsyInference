using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests.Duo;

/// <summary>L3 parity (tiny config): the Duo reference-image encode against upstream inclusionAI/Duo's own code. The fixtures are written by
/// <c>tests/python-reference/duo_l3_reference_oracle.py tiny</c>, which runs <c>media_features.read_image</c> and
/// <c>StreamingVideoCodec.encode_reference</c> on a seeded encoder with the release's layout (16x spatial, 4x temporal, reflect padding, per-frame
/// GroupNorm, a channel change) and tiles small enough that the tile blend runs on both axes with uneven overlaps.</summary>
public sealed class DuoReferenceEncodeParityTests(ITestOutputHelper output)
{
    private const int Width = 224, Height = 96;
    private static readonly string Folder = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Duo");

    [Fact]
    public void FixtureIsTheUpstreamRecord()
    {
        using SafeTensorsLoader io = Open("duo_l3_reference_io.safetensors");
        Assert.Equal("inclusionAI/Duo", io.Metadata!["source"]);
        Assert.Equal("068e357ede2bdea233b408645301e522f560da73", io.Metadata["commit"]);
        Assert.Equal((Height, Width), (int.Parse(io.Metadata["height"]), int.Parse(io.Metadata["width"])));
    }

    /// <summary><c>ImageOps.fit(..., LANCZOS)</c> crops with a fractional box and resamples in PIL's fixed point; the bytes must be equal for a
    /// source wider than the output (crop top and bottom), one taller (crop the sides), and one Pillow resizes vertical pass first.</summary>
    [Theory]
    [InlineData("wide", Width, Height)]
    [InlineData("tall", Width, Height)]
    [InlineData("towering", 96, 128)]
    public void FitMatchesPilByteForByte(string tag, int width, int height)
    {
        using SafeTensorsLoader io = Open("duo_l3_reference_io.safetensors");
        ImageData image = ImageDataCodec.DecodeUpright(File.ReadAllBytes(Path.Combine(Folder, $"duo_l3_portrait_{tag}.png")));

        byte[] fitted = DuoReferenceImage.Fit(image.Rgb, image.Width, image.Height, width, height);

        using Tensor expected = io.GetTensor($"{tag}.fitted");
        Assert.Equal(DType.U8, expected.DType);
        Assert.Equal(expected.AsReadOnlySpan<byte>().ToArray(), fitted);
    }

    [Fact]
    public void TheEncodedLatentMatchesUpstreamInFloat32()
    {
        using SafeTensorsLoader io = Open("duo_l3_reference_io.safetensors");
        using SafeTensorsLoader weights = Open("duo_l3_reference_weights.safetensors");
        MiniMaxH3VideoVaeEncoder encoder = Encoder(weights);
        using Tensor fitted = io.GetTensor("wide.fitted");
        using CpuBackend backend = new();

        using Tensor latent = DuoReferenceImage.EncodeLatent(backend, encoder, fitted.AsReadOnlySpan<byte>(), Width, Height);

        using Tensor expected = io.GetTensor("wide.latent_f32");
        Assert.Equal((1L, 24L, 1L, (long)Height / 16, (long)Width / 16),
            (latent.Shape[0], latent.Shape[1], latent.Shape[2], latent.Shape[3], latent.Shape[4]));
        (double relRms, float maxAbs) = Compare(latent.AsReadOnlySpan<float>(), expected.AsReadOnlySpan<float>());
        output.WriteLine($"latent vs upstream: relRMS {relRms:E2}, max |diff| {maxAbs:E2}");
        Assert.True(relRms <= 1e-5, $"relRMS {relRms:E2}");
    }

    /// <summary>The wired path rounds to bfloat16 as upstream's feature dtype does, then packs <c>(t, h/2, w/2) x (channel, 2, 2)</c> as
    /// <c>sequence.video_rows</c> does. Packing upstream's own latent must give its rows exactly; the rounded rows may differ from upstream's only
    /// where the float32 latents straddle a bfloat16 rounding boundary, by one bfloat16 step.</summary>
    [Fact]
    public void TheRowsArePackedAndRoundedAsUpstreamFeedsThem()
    {
        using SafeTensorsLoader io = Open("duo_l3_reference_io.safetensors");
        using SafeTensorsLoader weights = Open("duo_l3_reference_weights.safetensors");
        MiniMaxH3Config config = new();
        using Tensor upstreamLatent = io.GetTensor("wide.latent_f32");
        using Tensor upstreamRows = io.GetTensor("wide.rows");
        using Tensor reshaped = new(new TensorShape([1L, 24, 1, Height / 16, Width / 16]), DType.F32);
        upstreamLatent.AsReadOnlySpan<float>().CopyTo(reshaped.AsSpan<float>());
        using Tensor packed = MiniMaxH3Latents.PackVideo(reshaped, config);
        Assert.Equal(upstreamRows.AsReadOnlySpan<float>().ToArray(), packed.AsReadOnlySpan<float>().ToArray());

        using Tensor fitted = io.GetTensor("wide.fitted");
        using CpuBackend backend = new();
        float[] rows = DuoReferenceImage.EncodeRows(backend, Encoder(weights), fitted.AsReadOnlySpan<byte>(), Width, Height, config);

        using Tensor bf16Latent = io.GetTensor("wide.latent_bf16");
        using Tensor bf16Shaped = new(reshaped.Shape, DType.F32);
        bf16Latent.AsReadOnlySpan<float>().CopyTo(bf16Shaped.AsSpan<float>());
        using Tensor expected = MiniMaxH3Latents.PackVideo(bf16Shaped, config);
        ReadOnlySpan<float> want = expected.AsReadOnlySpan<float>();
        Assert.Equal(want.Length, rows.Length);
        int differing = 0;
        for (int i = 0; i < rows.Length; i++)
        {
            Assert.Equal(rows[i], BFloat16Bits.ToFloat(BFloat16Bits.FromFloat(rows[i])));
            if (rows[i] != want[i])
            {
                differing++;
                int step = Math.Abs(BFloat16Bits.FromFloat(rows[i]) - BFloat16Bits.FromFloat(want[i]));
                Assert.True(step == 1, $"row value {i}: {rows[i]} vs upstream {want[i]}");
            }
        }
        output.WriteLine($"bfloat16 rows: {differing} of {rows.Length} values one step apart from upstream's");
        Assert.True(differing <= rows.Length / 100, $"{differing} rounded values differ");
    }

    private static MiniMaxH3VideoVaeEncoder Encoder(SafeTensorsLoader weights)
    {
        MiniMaxH3VideoVaeEncoder encoder = new(new MiniMaxH3VideoVaeConfig
        {
            EncoderChannelMult = [1, 1, 1, 1, 2], EncoderSpaceDown = [2, 2, 2, 2, 1], EncoderTimeDown = [1, 2, 2, 1, 1], EncoderResBlocks = 1,
            TileSize = 64, TileOverlapMin = 16,
        });
        encoder.LoadWeights(weights.GetAllTensors());
        return encoder;
    }

    private static (double RelRms, float MaxAbs) Compare(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        float maxAbs = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
            maxAbs = MathF.Max(maxAbs, MathF.Abs((float)d));
        }
        return (Math.Sqrt(diff / norm), maxAbs);
    }

    private static SafeTensorsLoader Open(string name)
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Folder, name));
        return loader;
    }
}
