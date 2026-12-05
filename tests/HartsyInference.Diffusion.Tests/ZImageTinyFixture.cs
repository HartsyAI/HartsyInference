using System.Runtime.InteropServices;
using System.Security.Cryptography;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Seeded tiny Z-Image DiT (2 main layers, 1 refiner pair, hidden 256, 2 heads of 128) and the transformer
/// weight dictionary in the converter's key naming. Shared by the Z-Image unit tests; never a real checkpoint.</summary>
internal static class ZImageTinyFixture
{
    internal const int Hidden = 256;
    internal const int Heads = 2;
    internal const int FfnDim = 256;
    internal const int Layers = 2;
    internal const int Refiners = 1;
    internal const int CapFeat = 64;
    internal const int PatchDim = 16 * 2 * 2;

    /// <summary>The tiny config. <paramref name="headDim"/> 128 (the default, two heads) or 32 (eight heads, with the RoPE axes
    /// scaled to sum to 32). The 32 case reaches the attention rows that need a head dim of at least 32.</summary>
    internal static ZImageConfig Config(int headDim = 128) => new()
    {
        IsBase = true,
        HiddenSize = Hidden,
        NumHeads = Hidden / headDim,
        HeadDim = headDim,
        AxesDims = headDim == 128 ? [32, 48, 48] : [8, 12, 12],
        NumLayers = Layers,
        NumRefinerLayers = Refiners,
        FfnDim = FfnDim,
        CapFeatDim = CapFeat,
    };

    /// <summary>Every transformer weight the tiny config loads, with small seeded values. Norm scales are near 1.</summary>
    internal static Dictionary<string, Tensor> Weights(int seed, int headDim = 128)
    {
        Dictionary<string, Tensor> w = new();
        Random rng = new(seed);
        void Mat(string name, params int[] shape) => w[name] = Fill(shape, rng, 0.05f);
        void Vec(string name, int n) => w[name] = Fill([n], rng, 0.05f);
        void Norm(string name, int n) => w[name] = Fill([n], rng, 0.05f, offset: 1f);

        Mat("t_embedder.mlp.0.weight", 256, 256); Vec("t_embedder.mlp.0.bias", 256);
        Mat("t_embedder.mlp.2.weight", 256, 256); Vec("t_embedder.mlp.2.bias", 256);
        Norm("cap_embedder.0.weight", CapFeat);
        Mat("cap_embedder.1.weight", Hidden, CapFeat); Vec("cap_embedder.1.bias", Hidden);
        Mat("x_embedder.weight", Hidden, PatchDim); Vec("x_embedder.bias", Hidden);
        Mat("final_layer.adaLN_modulation.1.weight", Hidden, 256); Vec("final_layer.adaLN_modulation.1.bias", Hidden);
        Mat("final_layer.linear.weight", PatchDim, Hidden); Vec("final_layer.linear.bias", PatchDim);
        Mat("cap_pad_token", 1, Hidden);
        Mat("x_pad_token", 1, Hidden);

        for (int i = 0; i < Refiners; i++)
        {
            AddBlock(w, rng, $"context_refiner.{i}", adaLN: false, headDim);
            AddBlock(w, rng, $"noise_refiner.{i}", adaLN: true, headDim);
        }
        for (int i = 0; i < Layers; i++)
            AddBlock(w, rng, $"layers.{i}", adaLN: true, headDim);
        return w;
    }

    private static void AddBlock(Dictionary<string, Tensor> w, Random rng, string p, bool adaLN, int headDim)
    {
        if (adaLN)
        {
            w[$"{p}.adaLN_modulation.0.weight"] = Fill([4 * Hidden, 256], rng, 0.05f);
            w[$"{p}.adaLN_modulation.0.bias"] = Fill([4 * Hidden], rng, 0.05f);
        }
        w[$"{p}.attention.qkv.weight"] = Fill([3 * Hidden, Hidden], rng, 0.05f);
        w[$"{p}.attention.out.weight"] = Fill([Hidden, Hidden], rng, 0.05f);
        w[$"{p}.attention.q_norm.weight"] = Fill([headDim], rng, 0.05f, offset: 1f);
        w[$"{p}.attention.k_norm.weight"] = Fill([headDim], rng, 0.05f, offset: 1f);
        w[$"{p}.attention_norm1.weight"] = Fill([Hidden], rng, 0.05f, offset: 1f);
        w[$"{p}.attention_norm2.weight"] = Fill([Hidden], rng, 0.05f, offset: 1f);
        w[$"{p}.ffn_norm1.weight"] = Fill([Hidden], rng, 0.05f, offset: 1f);
        w[$"{p}.ffn_norm2.weight"] = Fill([Hidden], rng, 0.05f, offset: 1f);
        w[$"{p}.feed_forward.w1.weight"] = Fill([FfnDim, Hidden], rng, 0.05f);
        w[$"{p}.feed_forward.w2.weight"] = Fill([Hidden, FfnDim], rng, 0.05f);
        w[$"{p}.feed_forward.w3.weight"] = Fill([FfnDim, Hidden], rng, 0.05f);
    }

    internal static Tensor Fill(int[] shape, Random rng, float scale, float offset = 0f)
    {
        Tensor t = new(new TensorShape(shape.Select(x => (long)x).ToArray()), DType.F32);
        Span<float> s = t.AsSpan<float>();
        for (int i = 0; i < s.Length; i++)
            s[i] = offset + ((float)rng.NextDouble() * 2f - 1f) * scale;
        return t;
    }

    internal static Tensor Fill(TensorShape shape, int seed, float scale = 1f)
    {
        Tensor t = new(shape, DType.F32);
        Span<float> s = t.AsSpan<float>();
        Random rng = new(seed);
        for (int i = 0; i < s.Length; i++)
            s[i] = ((float)rng.NextDouble() * 2f - 1f) * scale;
        return t;
    }

    /// <summary>Writes finite garbage into every pad row [realLen, paddedLen) of a padded [B, paddedLen, hidden] tensor; the body of a
    /// <c>PadFillHook</c> that must not change any valid token.</summary>
    internal static void ScribblePad(Tensor t, int realLen, int paddedLen)
    {
        int hidden = (int)t.Shape[2];
        int batch = (int)t.Shape[0];
        Span<float> s = t.AsSpan<float>();
        Random rng = new(99);
        for (int b = 0; b < batch; b++)
            for (int row = realLen; row < paddedLen; row++)
                for (int d = 0; d < hidden; d++)
                    s[(b * paddedLen + row) * hidden + d] = ((float)rng.NextDouble() * 2f - 1f) * 1000f;
    }

    /// <summary>SHA-256 over the raw F32 bytes of a tensor, for bit-exact golden comparisons.</summary>
    internal static string Digest(Tensor t)
    {
        Span<float> s = t.AsSpan<float>();
        byte[] hash = SHA256.HashData(MemoryMarshal.AsBytes(s));
        return Convert.ToHexString(hash);
    }
}
