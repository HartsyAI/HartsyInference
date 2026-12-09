using System.Text.RegularExpressions;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The tiny Ming-Image DiT fixture (<c>Fixtures/Ming</c>, from <c>tools/ming-reference/dit_reference.py</c>), shared by the CPU
/// parity test and the CUDA test. The reference is a re-implementation, not upstream-executed (see <c>meta.json</c>).</summary>
internal static class MingImageFixture
{
    internal static string Path(string name) => System.IO.Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ming", name);

    /// <summary>The fixture's dit_config.json as an engine config, on the ZeroMasked route. <paramref name="isBase"/> true keeps the
    /// token stream in F32; false takes the F16-capable activation dtype of the non-base presets (the F16 route).</summary>
    internal static ZImageConfig Config(bool isBase = true) => new()
    {
        IsBase = isBase,
        PadStrategy = ZImagePadStrategy.ZeroMasked,
        HiddenSize = 64,
        NumHeads = 4,
        HeadDim = 16,
        NumLayers = 2,
        NumRefinerLayers = 1,
        FfnDim = 170,
        CapFeatDim = 48,
        AxesDims = [4, 6, 6],
        RopeTheta = 256f,
        TimestepScale = 1000f,
        NormEps = 1e-5f,
        InChannels = 16,
        PatchSize = 2,
        FramePatchSize = 1,
        SeqMultiOf = 32,
    };

    /// <summary>Converter-named weights from <c>dit.safetensors</c>, with the split diffusers attention fused by the shared
    /// <see cref="CheckpointConvertUtils.FuseSplitAttention"/>. Production loading of the bf16 split-QKV Ming DiT is not wired in
    /// this PR (the Quants milestone); the fixture reaches the engine only through this path.</summary>
    internal static Dictionary<string, Tensor> EngineWeights(SafeTensorsLoader loader)
    {
        Dictionary<string, Tensor> raw = new();
        foreach (string key in loader.Descriptors.Keys)
            raw[key] = loader.GetTensor(key);

        Dictionary<string, Tensor> weights = ZImageCheckpointConverter.Convert(raw).Transformer;
        CheckpointConvertUtils.FuseSplitAttention(weights);
        return weights;
    }

    /// <summary>Reads a little-endian float32 <c>.npy</c> (v1 or v2 header) into an F32 tensor of the header's shape.</summary>
    internal static Tensor Npy(string name, string? directory = null)
    {
        byte[] file = File.ReadAllBytes(directory is null ? Path(name) : System.IO.Path.Combine(directory, name));
        int headerLen = file[6] == 1 ? BitConverter.ToUInt16(file, 8) : (int)BitConverter.ToUInt32(file, 8);
        int dataStart = (file[6] == 1 ? 10 : 12) + headerLen;
        string header = System.Text.Encoding.ASCII.GetString(file, file[6] == 1 ? 10 : 12, headerLen);
        Assert.Contains("'<f4'", header);
        Assert.Contains("'fortran_order': False", header);
        int[] shape = Regex.Matches(Regex.Match(header, @"'shape': \(([^)]*)\)").Groups[1].Value, @"\d+")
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

    /// <summary>Max absolute error and relative L2 of <paramref name="actual"/> against <paramref name="expected"/>.</summary>
    internal static (float MaxAbs, double RelL2) Compare(Tensor actual, Tensor expected)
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
}
