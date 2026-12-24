using System.Buffers.Binary;
using System.Numerics;
using HartsyInference.Core.Imaging;

namespace HartsyInference.Engine.Features;

/// <summary>Map-specific assets and output precision from Comfy's image_tatami_i2mat workflow. Each pass uses just its own adapter.</summary>
internal sealed record TatamiMap(string Name, string Conditioning, string Vae, int Channels, int Bits)
{
    internal const string Revision = "d80a590524a01086eb7b2dd6af3bdcbc0a3dd085";
    internal const string BaseModel = "diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors";
    internal string Adapter => $"loras/comfy_tatami_{Name}.safetensors";
    internal string Embedding => $"embeddings/marigold_v2_{Conditioning}_conditioning.safetensors";
    internal string Autoencoder => $"vae/marigold_v2_{Vae}_vae.safetensors";

    internal static TatamiMap Resolve(string name) => name switch
    {
        "basecolor" or "roughness" => new(name, "albedo", "albedo", name == "basecolor" ? 3 : 1, 8),
        "height" or "ao" => new(name, "depth", "depth_log_stage2", 1, name == "height" ? 16 : 8),
        "normal" => new(name, "normals", "normals", 3, 8),
        _ => throw new ArgumentException("Expected basecolor, normal, roughness, height or ao.", nameof(name)),
    };

    /// <summary>Converts the decoder's interleaved RGB floats in [0,1] to a material map without an RGB8 intermediate.</summary>
    internal byte[] EncodePng(ReadOnlySpan<float> rgb, int width, int height, CancellationToken cancel = default)
    {
        if (width < 1 || height < 1 || (long)width * height != rgb.Length / 3 || rgb.Length % 3 != 0)
            throw new ArgumentException("Expected three decoded components per pixel.", nameof(rgb));
        int pixels = rgb.Length / 3;
        float lo = float.PositiveInfinity, hi = float.NegativeInfinity;
        if (Name == "height")
        {
            for (int i = 0; i < pixels; i++)
            {
                if ((i & 4095) == 0) cancel.ThrowIfCancellationRequested();
                float d = Mean(rgb.Slice(3 * i, 3));
                lo = MathF.Min(lo, d);
                hi = MathF.Max(hi, d);
            }
        }
        byte[] samples = new byte[checked(pixels * Channels * (Bits / 8))];
        for (int i = 0; i < pixels; i++)
        {
            if ((i & 4095) == 0) cancel.ThrowIfCancellationRequested();
            ReadOnlySpan<float> pixel = rgb.Slice(3 * i, 3);
            if (!float.IsFinite(pixel[0]) || !float.IsFinite(pixel[1]) || !float.IsFinite(pixel[2]))
                throw new InvalidDataException("The material decoder produced a non-finite pixel.");
            switch (Name)
            {
                case "height":
                    float depth = (hi - Mean(pixel)) / MathF.Max(hi - lo, 1e-6f);
                    BinaryPrimitives.WriteUInt16BigEndian(samples.AsSpan(2 * i), (ushort)(Math.Clamp(depth, 0, 1) * 65535));
                    break;
                case "basecolor":
                    for (int c = 0; c < 3; c++) samples[3 * i + c] = ToByte(Srgb.FromLinear(pixel[c]));
                    break;
                case "normal":
                    Vector3 n = new Vector3(pixel) * 2f - Vector3.One;
                    n = (n / MathF.Max(n.Length(), 1e-12f) + Vector3.One) * 0.5f;
                    for (int c = 0; c < 3; c++) samples[3 * i + c] = ToByte(n[c]);
                    break;
                case "ao":
                case "roughness":
                    samples[i] = ToByte(0.299f * pixel[0] + 0.587f * pixel[1] + 0.114f * pixel[2]);
                    break;
            }
        }
        return Channels == 1 ? PngEncoder.EncodeGray(samples, width, height, Bits) : PngEncoder.Encode(samples, width, height);
    }

    private static byte ToByte(float sample) => (byte)(Math.Clamp(sample, 0, 1) * 255);
    private static float Mean(ReadOnlySpan<float> pixel) => (pixel[0] + pixel[1] + pixel[2]) / 3;
}
