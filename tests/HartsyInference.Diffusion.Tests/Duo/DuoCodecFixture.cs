using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Music;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The one builder of the tiny seeded H3 codecs of the Duo parity fixtures: the L3b video and audio decoders
/// (<c>duo_l3b_codec_stream.safetensors</c>, the audio geometry from <c>duo_l3b_codec_stream.json</c>) and the L3 video encoder
/// (<c>duo_l3_reference_weights.safetensors</c>). <see cref="Duo.DuoCodecStreamParityTests"/>, <see cref="Duo.DuoReferenceEncodeParityTests"/>
/// and the ownership and cast tests all build them here. Each builder disposes its half-built object when its weight load throws.</summary>
internal static class DuoCodecFixture
{
    public static string Folder => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Duo");

    public static SafeTensorsLoader Open(string name)
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(Folder, name));
        return loader;
    }

    public static MiniMaxH3VideoVaeDecoder VideoDecoder(SafeTensorsLoader io)
    {
        MiniMaxH3VideoVaeDecoder decoder = new(new MiniMaxH3VideoVaeConfig { Heads = 2, DimHead = 8, NumLayers = 1, TileSize = 64, TileOverlapMin = 16 });
        try
        {
            decoder.LoadWeights(Weights(io, "video.w."));
            return decoder;
        }
        catch
        {
            decoder.Dispose();
            throw;
        }
    }

    /// <summary>The audio decoder on <paramref name="widened"/> F32 copies of the fixture's BF16 parameters, which it borrows; the caller
    /// disposes them after the decoder.</summary>
    public static MiniMaxH3AudioVaeDecoder AudioDecoder(SafeTensorsLoader io, List<Tensor> widened, MiniMaxH3AudioVaeConfig? config = null) =>
        AudioDecoder(WidenedAudioWeights(io, widened), config);

    /// <summary>The audio decoder geometry the fixture's oracle wrote (<c>audio.config</c> of <c>duo_l3b_codec_stream.json</c>).</summary>
    public static MiniMaxH3AudioVaeConfig AudioConfig(JsonElement meta)
    {
        JsonElement config = meta.GetProperty("audio").GetProperty("config");
        return new MiniMaxH3AudioVaeConfig
        {
            DecoderInputChannels = config.GetProperty("latent_dim").GetInt32(),
            DecoderDim = config.GetProperty("decoder_dim").GetInt32(),
        };
    }

    /// <summary><see cref="AudioConfig(JsonElement)"/> read from the fixture's own record.</summary>
    public static MiniMaxH3AudioVaeConfig AudioConfig()
    {
        using JsonDocument meta = JsonDocument.Parse(File.ReadAllText(Path.Combine(Folder, "duo_l3b_codec_stream.json")));
        return AudioConfig(meta.RootElement);
    }

    /// <summary>The fixture's audio parameters widened to F32: the fixture stores them as BF16 to stay small, and the engine reads the F32 release.
    /// The decoder borrows some of them, so the copies (which join <paramref name="widened"/>) must outlive it.</summary>
    public static Dictionary<string, Tensor> WidenedAudioWeights(SafeTensorsLoader io, List<Tensor> widened)
    {
        Dictionary<string, Tensor> weights = Weights(io, "audio.w.");
        foreach (string key in weights.Keys.ToList())
        {
            if (weights[key].DType != DType.F32)
            {
                Tensor wide = weights[key].CastTo(DType.F32);
                widened.Add(wide);
                weights[key] = wide;
            }
        }
        return weights;
    }

    /// <summary>The audio decoder on <paramref name="weights"/>, of <paramref name="config"/> or else the fixture's recorded geometry.</summary>
    public static MiniMaxH3AudioVaeDecoder AudioDecoder(IReadOnlyDictionary<string, Tensor> weights, MiniMaxH3AudioVaeConfig? config = null)
    {
        MiniMaxH3AudioVaeDecoder decoder = new(config ?? AudioConfig());
        try
        {
            decoder.LoadWeights(weights);
            return decoder;
        }
        catch
        {
            decoder.Dispose();
            throw;
        }
    }

    public static MiniMaxH3VideoVaeEncoder VideoEncoder(IReadOnlyDictionary<string, Tensor> weights)
    {
        MiniMaxH3VideoVaeEncoder encoder = new(new MiniMaxH3VideoVaeConfig
        {
            EncoderChannelMult = [1, 1, 1, 1, 2], EncoderSpaceDown = [2, 2, 2, 2, 1], EncoderTimeDown = [1, 2, 2, 1, 1], EncoderResBlocks = 1,
            TileSize = 64, TileOverlapMin = 16,
        });
        try
        {
            encoder.LoadWeights(weights);
            return encoder;
        }
        catch
        {
            encoder.Dispose();
            throw;
        }
    }

    public static Dictionary<string, Tensor> Weights(SafeTensorsLoader io, string prefix) =>
        io.GetAllTensors().Where(kv => kv.Key.StartsWith(prefix, StringComparison.Ordinal)).ToDictionary(kv => kv.Key[prefix.Length..], kv => kv.Value);

    /// <summary>An F32 tensor of seeded values in [-scale/2, scale/2).</summary>
    public static Tensor Seeded(TensorShape shape, int seed, float scale = 1f)
    {
        Random random = new(seed);
        Tensor tensor = new(shape, DType.F32);
        try
        {
            Span<float> values = tensor.AsSpan<float>();
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = ((float)random.NextDouble() - 0.5f) * scale;
            }
            return tensor;
        }
        catch
        {
            // A fault sweep fails this buffer too; the half-made tensor is not the caller's yet.
            tensor.Dispose();
            throw;
        }
    }
}
