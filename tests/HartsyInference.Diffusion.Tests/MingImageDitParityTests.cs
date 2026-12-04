using System.Text.RegularExpressions;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>Tiny Ming-Image DiT parity against the fixture reference (<c>Fixtures/Ming</c>, from <c>tools/ming-reference/dit_reference.py</c>).
/// The reference is a re-implementation, not upstream-executed (see <c>meta.json</c>), so these tests hold the engine to the
/// reference's own outputs, not to upstream.
/// <para>Acceptance, written before the first run: relative L2 ≤ 1e-3 and max absolute error ≤ 5e-3 on the 1×16×8×12 output.
/// The weights are the fixture's BF16 tensors, read as the engine reads them, so no F32 re-rounding is involved.</para>
/// <para>Geometry: 4×6 packed image tokens (24, padded to 32) and a 256-row caption stream plus a directvlm stream of L rows.
/// L=20 gives 276 caption rows (padded to 288); L=32 gives 288 (no caption pad). Both run the ZeroMasked route.</para></summary>
public sealed unsafe class MingImageDitParityTests
{
    private const double RelL2Tolerance = 1e-3;
    private const float MaxAbsTolerance = 5e-3f;

    internal static string Fixture(string name) => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ming", name);

    /// <summary>The fixture's dit_config.json, expressed as an engine config. The timestep MLP is 256 → 1024 → 64, so the AdaLN width is 64.</summary>
    internal static ZImageConfig Config() => new()
    {
        IsBase = true,
        PadStrategy = ZImagePadStrategy.ZeroMasked,
        HiddenSize = 64,
        NumHeads = 4,
        HeadDim = 16,
        NumLayers = 2,
        NumRefinerLayers = 1,
        FfnDim = 170,
        CapFeatDim = 48,
        AdaLNEmbedDim = 64,
        AxesDims = [4, 6, 6],
        RopeTheta = 256f,
        TimestepScale = 1000f,
        NormEps = 1e-5f,
        InChannels = 16,
        PatchSize = 2,
        FramePatchSize = 1,
        SeqMultiOf = 32,
    };

    /// <summary>Converter-named weights (the embedder aliases are renamed by the converter), with the diffusers attention
    /// layout fused into the engine's <c>qkv</c> / <c>out</c> / <c>q_norm</c> / <c>k_norm</c> names. The fusion is a row
    /// concatenation of <c>to_q</c>, <c>to_k</c>, <c>to_v</c>, which is the layout <c>ZImageBlock.SplitQkv</c> expects.</summary>
    internal static Dictionary<string, Tensor> EngineWeights(SafeTensorsLoader loader)
    {
        Dictionary<string, Tensor> raw = new();
        foreach (string key in loader.Descriptors.Keys)
            raw[key] = loader.GetTensor(key);

        Dictionary<string, Tensor> weights = ZImageCheckpointConverter.Convert(raw).Transformer;
        foreach (string prefix in new[] { "layers.0.", "layers.1.", "noise_refiner.0.", "context_refiner.0." })
            FuseAttention(weights, prefix);
        return weights;
    }

    private static void FuseAttention(Dictionary<string, Tensor> w, string p)
    {
        Tensor q = w[p + "attention.to_q.weight"], k = w[p + "attention.to_k.weight"], v = w[p + "attention.to_v.weight"];
        Tensor qkv = new(new TensorShape(q.Shape[0] + k.Shape[0] + v.Shape[0], q.Shape[1]), q.DType);
        long bytes = q.ElementCount * q.DType.SizeInBytes;
        byte* dst = (byte*)qkv.DataPointer;
        Buffer.MemoryCopy(q.DataPointer, dst, bytes, bytes);
        Buffer.MemoryCopy(k.DataPointer, dst + bytes, bytes, bytes);
        Buffer.MemoryCopy(v.DataPointer, dst + 2 * bytes, bytes, bytes);

        w[p + "attention.qkv.weight"] = qkv;
        w.Remove(p + "attention.to_q.weight");
        w.Remove(p + "attention.to_k.weight");
        w.Remove(p + "attention.to_v.weight");
        w[p + "attention.out.weight"] = w[p + "attention.to_out.0.weight"];
        w.Remove(p + "attention.to_out.0.weight");
        w[p + "attention.q_norm.weight"] = w[p + "attention.norm_q.weight"];
        w.Remove(p + "attention.norm_q.weight");
        w[p + "attention.k_norm.weight"] = w[p + "attention.norm_k.weight"];
        w.Remove(p + "attention.norm_k.weight");
    }

    /// <summary>Reads a little-endian float32 <c>.npy</c> (v1 or v2 header) into an F32 tensor of the header's shape.</summary>
    private static Tensor Npy(string name, out int[] shape)
    {
        byte[] file = File.ReadAllBytes(Fixture(name));
        int headerLen = file[6] == 1 ? BitConverter.ToUInt16(file, 8) : (int)BitConverter.ToUInt32(file, 8);
        int dataStart = (file[6] == 1 ? 10 : 12) + headerLen;
        string header = System.Text.Encoding.ASCII.GetString(file, file[6] == 1 ? 10 : 12, headerLen);
        Assert.Contains("'<f4'", header);
        Assert.Contains("'fortran_order': False", header);
        shape = Regex.Matches(Regex.Match(header, @"'shape': \(([^)]*)\)").Groups[1].Value, @"\d+")
            .Select(m => int.Parse(m.Value)).ToArray();

        long count = 1;
        foreach (int d in shape) count *= d;
        Assert.Equal(count * 4, file.Length - dataStart);

        Tensor t = new(new TensorShape(shape.Select(d => (long)d).ToArray()), DType.F32);
        Span<float> dst = t.AsSpan<float>();
        for (long i = 0; i < count; i++)
            dst[(int)i] = BitConverter.ToSingle(file, dataStart + (int)i * 4);
        return t;
    }

    internal static Tensor Npy(string name)
    {
        Tensor t = Npy(name, out _);
        return t;
    }

    private static (float MaxAbs, double RelL2) Compare(Tensor actual, Tensor expected)
    {
        ReadOnlySpan<float> a = actual.AsSpan<float>(), e = expected.AsSpan<float>();
        Assert.Equal(e.Length, a.Length);
        float maxAbs = 0;
        double num = 0, den = 0;
        for (int i = 0; i < e.Length; i++)
        {
            float d = a[i] - e[i];
            maxAbs = Math.Max(maxAbs, MathF.Abs(d));
            num += (double)d * d;
            den += (double)e[i] * e[i];
        }
        return (maxAbs, Math.Sqrt(num / den));
    }

    [Theory]
    [InlineData(20)]
    [InlineData(32)]
    public void ZeroMaskedDit_MatchesFixtureReference_ForBothCaptionStreamLengths(int l)
    {
        using IBackend cpu = new CpuBackend();
        using SafeTensorsLoader loader = new();
        loader.Load(Fixture("dit.safetensors"));
        using ZImageTransformer transformer = new(Config());
        transformer.LoadWeights(EngineWeights(loader));

        Tensor x = Npy($"dit_L{l}_x.npy");               // [16, 1, 8, 12] = C, F, H, W with F = 1
        Tensor cap = Npy($"dit_L{l}_cap_feats.npy");     // [256, 48] primary stream
        Tensor cap2 = Npy($"dit_L{l}_cap_feats_2.npy"); // [L, 64] directvlm stream at the DiT width
        Tensor expected = Npy($"dit_L{l}_out.npy");      // [16, 1, 8, 12]
        float sigma = Npy("dit_t.npy").AsSpan<float>()[0];

        Tensor latent = new(new TensorShape(1, 16, 8, 12), DType.F32);
        x.AsSpan<float>().CopyTo(latent.AsSpan<float>());
        Tensor caption = new(new TensorShape(1, 256, 48), DType.F32);
        cap.AsSpan<float>().CopyTo(caption.AsSpan<float>());
        Tensor extra = new(new TensorShape(1, l, 64), DType.F32);
        cap2.AsSpan<float>().CopyTo(extra.AsSpan<float>());

        Tensor classic = transformer.Forward(cpu, latent, caption, sigma, captionExtra: extra);
        (float maxAbs, double relL2) = Compare(classic, expected);

        Tensor packedLatent = transformer.PatchifyLatent(cpu, latent);
        Tensor packedOut = transformer.ForwardPacked(cpu, packedLatent, caption, sigma, hPacked: 4, wPacked: 6, captionExtra: extra);
        Tensor unpacked = transformer.UnpatchifyPacked(packedOut, 16, 4, 6);
        (float packedMaxAbs, double packedRelL2) = Compare(unpacked, expected);

        Assert.True(relL2 <= RelL2Tolerance && maxAbs <= MaxAbsTolerance,
            $"L={l} classic: relL2 {relL2:E3}, maxAbs {maxAbs:E3}");
        Assert.True(packedRelL2 <= RelL2Tolerance && packedMaxAbs <= MaxAbsTolerance,
            $"L={l} packed: relL2 {packedRelL2:E3}, maxAbs {packedMaxAbs:E3}");
    }
}
