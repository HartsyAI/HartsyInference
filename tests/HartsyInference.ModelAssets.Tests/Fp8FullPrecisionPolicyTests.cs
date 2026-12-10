using System.Text;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>A per-tensor fp8 weight whose <c>.comfy_quant</c> (or the file-level config) declares <c>full_precision_matrix_mult</c> leaves
/// <see cref="CheckpointConvertUtils.ApplyFp8ScaledDequant"/> marked <see cref="Tensor.SkipNativeFp8Gemm"/>, as MiniMax-H3's <c>mlp.fc2</c>
/// declares; one whose descriptor is absent, false or silent stays eligible for the native fp8 GEMM. The per-layer blob outranks the
/// file-level config, and a caller that turns the policy off gets no mark.</summary>
public sealed class Fp8FullPrecisionPolicyTests : IDisposable
{
    private const string Layer = "blocks.0.mlp.fc2";
    private const string Weight = Layer + ".weight";

    private readonly List<Tensor> _owned = [];

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
    }

    [Theory]
    [InlineData("""{"format":"float8_e4m3fn","full_precision_matrix_mult":true}""", true)]
    [InlineData("""{"format":"float8_e4m3fn","params":{"full_precision_matrix_mult":true}}""", true)]
    [InlineData("""{"format":"float8_e4m3fn","full_precision_matrix_mult":false}""", false)]
    [InlineData("""{"format":"float8_e4m3fn"}""", false)]
    public void TheLayersOwnDescriptorDecidesTheMark(string json, bool marked)
    {
        Dictionary<string, Tensor> file = Fp8Layer(json);

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file);

        Tensor weight = folded[Weight];
        Assert.Equal(marked, weight.SkipNativeFp8Gemm);
        // The rest of the fold is unchanged: the scale is on the weight and the companions are gone.
        Assert.Equal(0.25f, weight.Fp8ScaleFactor);
        Assert.DoesNotContain(Layer + ".comfy_quant", folded.Keys);
        Assert.DoesNotContain(Layer + ".weight_scale", folded.Keys);
    }

    [Fact]
    public void WithoutADescriptorTheWeightIsNotMarked()
    {
        Dictionary<string, Tensor> file = Fp8Layer(json: null);

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file);

        Assert.False(folded[Weight].SkipNativeFp8Gemm);
        Assert.Equal(0.25f, folded[Weight].Fp8ScaleFactor);
    }

    [Fact]
    public void TheFileLevelConfigMarksALayerWithNoBlob()
    {
        Dictionary<string, Tensor> file = Fp8Layer(json: null);

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file,
            fileMetadata: FileLevel(fullPrecision: true));

        Assert.True(folded[Weight].SkipNativeFp8Gemm);
    }

    [Fact]
    public void TheLayersOwnBlobOutranksTheFileLevelConfig()
    {
        Dictionary<string, Tensor> file = Fp8Layer("""{"format":"float8_e4m3fn"}""");

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file,
            fileMetadata: FileLevel(fullPrecision: true));

        Assert.False(folded[Weight].SkipNativeFp8Gemm);
    }

    [Fact]
    public void ACallerThatTurnsThePolicyOffGetsNoMark()
    {
        Dictionary<string, Tensor> file = Fp8Layer("""{"format":"float8_e4m3fn","full_precision_matrix_mult":true}""");

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, honourFullPrecisionPolicy: false);

        Assert.False(folded[Weight].SkipNativeFp8Gemm);
    }

    /// <summary>A recipe's choice (Krea 2's <c>numerics.krea2FullPrecision</c>) reaches the fp8 layers on a backend that cannot hold nvfp4
    /// packed, where the options fall back to the defaults otherwise.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TheResidentNvfp4FallbackKeepsTheRecipesPolicy(bool honour)
    {
        using HartsyInference.Core.Backends.Cpu.CpuBackend cpu = new();

        CheckpointOpenOptions options = CheckpointOpenOptions.ForResidentNvfp4([cpu], honourFullPrecisionPolicy: honour);

        Assert.False(options.ResidentNvfp4);
        Assert.Equal(honour, options.HonourFullPrecisionPolicy);
    }

    [Fact]
    public void OnlyTheDeclaringLayerIsMarked()
    {
        Dictionary<string, Tensor> file = Fp8Layer("""{"format":"float8_e4m3fn","full_precision_matrix_mult":true}""");
        const string other = "blocks.0.mlp.fc1";
        file[other + ".weight"] = Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3));
        file[other + ".weight_scale"] = Scalar(0.5f);
        file[other + ".comfy_quant"] = Blob("""{"format":"float8_e4m3fn"}""");

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file);

        Assert.True(folded[Weight].SkipNativeFp8Gemm);
        Assert.False(folded[other + ".weight"].SkipNativeFp8Gemm);
    }

    /// <summary>One fp8 Linear as a ComfyUI fp8 file stores it: the weight, its scalar <c>.weight_scale</c>, and the <c>.comfy_quant</c>
    /// blob when <paramref name="json"/> is given.</summary>
    private Dictionary<string, Tensor> Fp8Layer(string? json)
    {
        Dictionary<string, Tensor> file = new(StringComparer.Ordinal)
        {
            [Weight] = Own(new Tensor(new TensorShape(8, 16), DType.F8E4M3)),
            [Layer + ".weight_scale"] = Scalar(0.25f),
        };
        if (json is not null)
            file[Layer + ".comfy_quant"] = Blob(json);
        return file;
    }

    private static Dictionary<string, string> FileLevel(bool fullPrecision) => new(StringComparer.Ordinal)
    {
        ["_quantization_metadata"] = """{"format_version":"1.0","layers":{""" + $"\"{Layer}\"" + """:{"format":"float8_e4m3fn","full_precision_matrix_mult":"""
            + (fullPrecision ? "true" : "false") + "}}}",
    };

    private Tensor Blob(string json)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(json);
        Tensor blob = Own(new Tensor(new TensorShape(bytes.Length), DType.U8));
        bytes.CopyTo(blob.AsSpan<byte>());
        return blob;
    }

    private Tensor Scalar(float value)
    {
        Tensor scalar = Own(new Tensor(new TensorShape(1), DType.F32));
        scalar.AsSpan<float>()[0] = value;
        return scalar;
    }

    private Tensor Own(Tensor tensor)
    {
        _owned.Add(tensor);
        return tensor;
    }
}
