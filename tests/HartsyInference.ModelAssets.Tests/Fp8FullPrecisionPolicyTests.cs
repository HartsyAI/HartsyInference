using System.Collections.Concurrent;
using System.Text;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters.Utils;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Nvfp4;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>A per-tensor fp8 weight whose <c>.comfy_quant</c> (or the file-level config) declares <c>full_precision_matrix_mult</c> leaves
/// <see cref="CheckpointConvertUtils.ApplyFp8ScaledDequant"/> marked <see cref="Tensor.SkipNativeFp8Gemm"/> when the caller opts in
/// (<see cref="CheckpointOpenOptions.HonourFp8FullPrecision"/>, MiniMax-H3's recipe), and only then. A descriptor that is absent, false,
/// silent or unreadable leaves the weight eligible for the native fp8 GEMM, the per-layer blob outranks the file-level config, an unreadable
/// file-level config does not stop the file loading, and the mark survives the converters' splits and fusions.</summary>
public sealed class Fp8FullPrecisionPolicyTests : IDisposable
{
    private const string Layer = "blocks.0.mlp.fc2";
    private const string Weight = Layer + ".weight";
    private const string Declared = """{"format":"float8_e4m3fn","full_precision_matrix_mult":true}""";

    private readonly List<Tensor> _owned = [];
    private readonly string _folder = Directory.CreateTempSubdirectory("fp8-full-precision-").FullName;

    public void Dispose()
    {
        foreach (Tensor tensor in _owned) tensor.Dispose();
        Directory.Delete(_folder, recursive: true);
    }

    [Theory]
    [InlineData(Declared, true)]
    [InlineData("""{"format":"float8_e4m3fn","params":{"full_precision_matrix_mult":true}}""", true)]
    [InlineData("""{"format":"float8_e4m3fn","full_precision_matrix_mult":false}""", false)]
    [InlineData("""{"format":"float8_e4m3fn"}""", false)]
    [InlineData("""{"format":"float8_e4m3fn","full_precision_matrix_mult":"true"}""", false)]
    [InlineData("""{"format":"float8_e4m3fn","full_precision_matrix_mult":1}""", false)]
    [InlineData("""{"format":"float8_e4m3fn","full_precision_matrix_mult":tru""", false)]
    [InlineData("""not json""", false)]
    public void TheLayersOwnDescriptorDecidesTheMark(string json, bool marked)
    {
        Dictionary<string, Tensor> file = Fp8Layer(json);

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, honourFp8FullPrecision: true);

        Tensor weight = folded[Weight];
        Assert.Equal(marked, weight.SkipNativeFp8Gemm);
        // The rest of the fold is unchanged: the scale is on the weight and the companions are gone.
        Assert.Equal(0.25f, weight.Fp8ScaleFactor);
        Assert.DoesNotContain(Layer + ".comfy_quant", folded.Keys);
        Assert.DoesNotContain(Layer + ".weight_scale", folded.Keys);
    }

    /// <summary>The default leaves every fp8 layer as main runs it, declared or not; the nvfp4 switch does not reach fp8 either way.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WithoutTheOptInADeclaredLayerIsNotMarked(bool honourNvfp4Policy)
    {
        Dictionary<string, Tensor> file = Fp8Layer(Declared);

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file,
            fileMetadata: FileLevel(fullPrecision: true), honourFullPrecisionPolicy: honourNvfp4Policy);

        Assert.False(folded[Weight].SkipNativeFp8Gemm);
    }

    [Fact]
    public void WithoutADescriptorTheWeightIsNotMarked()
    {
        Dictionary<string, Tensor> file = Fp8Layer(json: null);

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, honourFp8FullPrecision: true);

        Assert.False(folded[Weight].SkipNativeFp8Gemm);
        Assert.Equal(0.25f, folded[Weight].Fp8ScaleFactor);
    }

    [Fact]
    public void TheFileLevelConfigMarksALayerWithNoBlob()
    {
        Dictionary<string, Tensor> file = Fp8Layer(json: null);

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file,
            fileMetadata: FileLevel(fullPrecision: true), honourFp8FullPrecision: true);

        Assert.True(folded[Weight].SkipNativeFp8Gemm);
    }

    [Fact]
    public void TheLayersOwnBlobOutranksTheFileLevelConfig()
    {
        Dictionary<string, Tensor> file = Fp8Layer("""{"format":"float8_e4m3fn"}""");

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file,
            fileMetadata: FileLevel(fullPrecision: true), honourFp8FullPrecision: true);

        Assert.False(folded[Weight].SkipNativeFp8Gemm);
    }

    /// <summary>An unreadable file-level config does not stop an fp8 file loading: its layers read as undeclared, with one warning. The
    /// nvfp4 layout decision, which reads the same config, still refuses it.</summary>
    [Theory]
    [InlineData("not json")]
    [InlineData("""{"format_version":"1.0"}""")]
    public void AnUnreadableFileLevelConfigLoadsTheFp8LayersUndeclared(string marker)
    {
        Dictionary<string, Tensor> file = Fp8Layer(json: null);
        const string other = "blocks.0.mlp.fc1";
        file[other + ".weight"] = Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3));
        file[other + ".weight_scale"] = Scalar(0.5f);
        Dictionary<string, string> metadata = new(StringComparer.Ordinal) { ["_quantization_metadata"] = marker };
        ConcurrentQueue<string> warnings = new();
        Logs.SetLogger((level, message) => { if (level == LogLevel.Warning) warnings.Enqueue(message); });
        try
        {
            Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, fileMetadata: metadata,
                honourFp8FullPrecision: true);

            Assert.False(folded[Weight].SkipNativeFp8Gemm);
            Assert.False(folded[other + ".weight"].SkipNativeFp8Gemm);
            Assert.Equal(0.25f, folded[Weight].Fp8ScaleFactor);
        }
        finally
        {
            Logs.SetLogger((_, message) => Console.Error.WriteLine(message));
        }
        Assert.Single(warnings, message => message.Contains("file-level quantization config is unreadable", StringComparison.Ordinal));
        Assert.Throws<HartsyInferenceException>(() => Nvfp4LayoutNormalizer.FileLevelLayers(metadata));
    }

    /// <summary>A marker that parses but repeats a layer key fails, if at all, inside System.Text.Json rather than in the marker reader; an fp8
    /// file carrying one still loads.</summary>
    [Fact]
    public void AMarkerWithARepeatedLayerKeyDoesNotStopAnFp8FileLoading()
    {
        Dictionary<string, Tensor> file = Fp8Layer(json: null);
        Dictionary<string, string> metadata = new(StringComparer.Ordinal)
        {
            ["_quantization_metadata"] = """{"layers":{""" + $"\"{Layer}\":{Declared},\"{Layer}\":{Declared}" + "}}",
        };

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, fileMetadata: metadata,
            honourFp8FullPrecision: true);

        Assert.Equal(0.25f, folded[Weight].Fp8ScaleFactor);
    }

    [Fact]
    public void OnlyTheDeclaringLayerIsMarked()
    {
        Dictionary<string, Tensor> file = Fp8Layer(Declared);
        const string other = "blocks.0.mlp.fc1";
        file[other + ".weight"] = Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3));
        file[other + ".weight_scale"] = Scalar(0.5f);
        file[other + ".comfy_quant"] = Blob("""{"format":"float8_e4m3fn"}""");

        Dictionary<string, Tensor> folded = CheckpointConvertUtils.ApplyFp8ScaledDequant(file, honourFp8FullPrecision: true);

        Assert.True(folded[Weight].SkipNativeFp8Gemm);
        Assert.False(folded[other + ".weight"].SkipNativeFp8Gemm);
    }

    /// <summary>MiniMax-H3's converters honour the declaration by default, for a dictionary that reaches them unfolded.</summary>
    [Fact]
    public void MiniMaxH3ConvertersHonourTheDeclaration()
    {
        Dictionary<string, Tensor> dit = Fp8Layer(Declared);
        HartsyInference.ModelAssets.CheckpointConverters.MiniMaxH3CheckpointConverter.ConvertedWeights converted =
            HartsyInference.ModelAssets.CheckpointConverters.MiniMaxH3CheckpointConverter.Convert(dit, castToF32: false);
        Assert.True(converted.Transformer[Weight].SkipNativeFp8Gemm);

        Dictionary<string, Tensor> control = Fp8Layer(Declared);
        Dictionary<string, Tensor> controlConverted =
            HartsyInference.ModelAssets.CheckpointConverters.MiniMaxH3ControlNetCheckpointConverter.Convert(control);
        Assert.True(controlConverted[Weight].SkipNativeFp8Gemm);
    }

    [Fact]
    public void TheResidentNvfp4OptionsLeaveFp8LayersAsTheyWere()
    {
        using HartsyInference.Core.Backends.Cpu.CpuBackend cpu = new();

        Assert.False(CheckpointOpenOptions.ForResidentNvfp4([cpu]).HonourFp8FullPrecision);
        Assert.False(CheckpointOpenOptions.ForResidentNvfp4([cpu], honourFullPrecisionPolicy: true).HonourFp8FullPrecision);
        Assert.False(new CheckpointOpenOptions().HonourFp8FullPrecision);
    }

    /// <summary>The real load path: a safetensors file opened through <see cref="CheckpointSource.Open"/> marks the layer its blob declares
    /// and the layer the file-level config declares, with the open options' opt-in, and neither without it.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CheckpointSourceMarksDeclaredLayersOnlyWhenAsked(bool optIn)
    {
        const string fileLevelLayer = "blocks.1.mlp.fc2";
        const string plainLayer = "blocks.1.mlp.fc1";
        Dictionary<string, Tensor> tensors = Fp8Layer(Declared);
        tensors[fileLevelLayer + ".weight"] = Own(new Tensor(new TensorShape(8, 16), DType.F8E4M3));
        tensors[fileLevelLayer + ".weight_scale"] = Scalar(0.5f);
        tensors[plainLayer + ".weight"] = Own(new Tensor(new TensorShape(8, 16), DType.F8E4M3));
        tensors[plainLayer + ".weight_scale"] = Scalar(0.5f);
        string path = Path.Combine(_folder, "fp8.safetensors");
        SafeTensorsWriter.Save(path, tensors, new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["_quantization_metadata"] = """{"format_version":"1.0","layers":{""" + $"\"{fileLevelLayer}\"" + ":" + Declared
                + "," + $"\"{plainLayer}\"" + """:{"format":"float8_e4m3fn"}}}""",
        });

        using CheckpointSource source = CheckpointSource.Open(path, new CheckpointOpenOptions { HonourFp8FullPrecision = optIn });

        Assert.Equal(optIn, source.Weights[Weight].SkipNativeFp8Gemm);
        Assert.Equal(optIn, source.Weights[fileLevelLayer + ".weight"].SkipNativeFp8Gemm);
        Assert.False(source.Weights[plainLayer + ".weight"].SkipNativeFp8Gemm);
        Assert.Equal(0.25f, source.Weights[Weight].Fp8ScaleFactor);
        Assert.DoesNotContain(Layer + ".comfy_quant", source.Weights.Keys);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AQkvSplitCarriesTheMarkToEveryPart(bool marked)
    {
        Tensor fused = Own(new Tensor(new TensorShape(12, 16), DType.F8E4M3) { Fp8ScaleFactor = 0.5f, SkipNativeFp8Gemm = marked });
        Dictionary<string, Tensor> output = new(StringComparer.Ordinal);

        CheckpointConvertUtils.SplitQkvWeight(fused, 4, "blocks.0", "attn.to_q", "attn.to_k", "attn.to_v", output);

        foreach (Tensor part in output.Values) Own(part);
        Assert.Equal(3, output.Count);
        Assert.All(output.Values, part => Assert.Equal(marked, part.SkipNativeFp8Gemm));
        Assert.All(output.Values, part => Assert.Equal(0.5f, part.Fp8ScaleFactor));
    }

    /// <summary>A fusion takes one route for all its rows: kept off the native fp8 GEMM if any part is.</summary>
    [Theory]
    [InlineData(false, false, false)]
    [InlineData(true, false, true)]
    [InlineData(false, true, true)]
    public void ARowFusionIsMarkedWhenAnyPartIs(bool first, bool second, bool fused)
    {
        Tensor a = Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3) { SkipNativeFp8Gemm = first });
        Tensor b = Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3) { SkipNativeFp8Gemm = second });

        Tensor concatenated = Own(CheckpointConvertUtils.ConcatRowsHost(a, b));

        Assert.Equal(fused, concatenated.SkipNativeFp8Gemm);

        Dictionary<string, Tensor> split = new(StringComparer.Ordinal)
        {
            ["layers.0.attention.to_q.weight"] = Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3) { SkipNativeFp8Gemm = first }),
            ["layers.0.attention.to_k.weight"] = Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3) { SkipNativeFp8Gemm = second }),
            ["layers.0.attention.to_v.weight"] = Own(new Tensor(new TensorShape(4, 16), DType.F8E4M3)),
        };
        CheckpointConvertUtils.FuseSplitAttention(split);
        Tensor qkv = Own(split["layers.0.attention.qkv.weight"]);
        Assert.Equal(fused, qkv.SkipNativeFp8Gemm);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void AHalvesSwapCarriesTheMark(bool marked)
    {
        Tensor input = Own(new Tensor(new TensorShape(8, 16), DType.F8E4M3) { SkipNativeFp8Gemm = marked });

        Tensor swapped = Own(CheckpointConvertUtils.SwapScaleShiftHalves(input));

        Assert.Equal(marked, swapped.SkipNativeFp8Gemm);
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
        if (!_owned.Contains(tensor)) _owned.Add(tensor);
        return tensor;
    }
}
