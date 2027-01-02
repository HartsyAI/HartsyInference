using System.Globalization;
using System.Security.Cryptography;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.BlockScale;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Metadata;
using HartsyInference.ModelAssets.Nvfp4;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

/// <summary>What a quantized copy of a safetensors checkpoint carries and writes: the source's identity, a digest that
/// describes the copy's own payload, and for NVFP4 the ComfyUI companions, the layer marker and values that decode back
/// to the source within the format's error. Synthetic BF16 weights; no real checkpoint is read.</summary>
public sealed class CheckpointQuantizerOutputTests : IDisposable
{
    /// <summary>1024 x 1024 is 2^20 elements, the smallest weight the quantizers touch.</summary>
    private const int Side = 1024;

    private readonly string _dir = Path.Combine(Path.GetTempPath(), "hartsy-quant-" + Guid.NewGuid().ToString("N"));

    public CheckpointQuantizerOutputTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, recursive: true); } catch (IOException) { }
    }

    private static float[] Wave(int count) => Enumerable.Range(0, count).Select(i => MathF.Sin(i * 0.013f) * 2f).ToArray();

    private static Tensor Bf16(float[] values, params long[] shape)
    {
        using Tensor f32 = new(new TensorShape(shape), DType.F32);
        values.AsSpan().CopyTo(f32.AsSpan<float>());
        return f32.CastTo(DType.BF16);
    }

    private static Dictionary<string, string> Identity() => new(StringComparer.Ordinal)
    {
        ["modelspec.architecture"] = "iris-z-small",
        ["modelspec.license"] = "other",
        ["modelspec.title"] = "Iris-Z-small (bf16)",
        ["modelspec.hash_sha256"] = "0x" + new string('0', 64),
        ["hartsy.engine_id"] = "iris-z-small",
    };

    /// <summary>One eligible weight, one rank-1 norm and one weight below the element gate, all BF16.</summary>
    private string WriteSource(Dictionary<string, string>? metadata)
    {
        Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal)
        {
            ["layer.weight"] = Bf16(Wave(Side * Side), Side, Side),
            ["layer.norm.weight"] = Bf16(Wave(Side), Side),
            ["tiny.weight"] = Bf16(Wave(4 * Side), 4, Side),
        };
        string path = Path.Combine(_dir, "source.safetensors");
        SafeTensorsWriter.Save(path, tensors, metadata);
        foreach (Tensor tensor in tensors.Values)
        {
            tensor.Dispose();
        }
        return path;
    }

    private static string PayloadSha256(string path)
    {
        using FileStream stream = File.OpenRead(path);
        Span<byte> lengthPrefix = stackalloc byte[8];
        stream.ReadExactly(lengthPrefix);
        stream.Seek(8 + BitConverter.ToInt64(lengthPrefix), SeekOrigin.Begin);
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    }

    private static QuantizationJob Job(string source, string output, QuantizationTargetKind kind) => new()
    {
        SourcePath = source,
        OutputPath = output,
        Target = new QuantizationTarget(kind),
    };

    [Theory]
    [InlineData(QuantizationTargetKind.FlowBf16)]
    [InlineData(QuantizationTargetKind.FlowFp8)]
    public void FlowConversionRejectsUnrelatedOrInvalidWeightsBeforeWriting(QuantizationTargetKind format)
    {
        string source = WriteSource(null);
        string output = Path.Combine(_dir, "invalid.safetensors");
        QuantizationJob job = Job(source, output, format);
        Assert.Throws<HartsyInferenceException>(() => CheckpointQuantizer.Quantize(job));

        using Tensor matrix = new(new TensorShape(2, 2), DType.F32);
        matrix.AsSpan<float>().Fill(1f);
        Dictionary<string, Tensor> weights = new()
        {
            ["blocks.0.self_attn.to_qkv.weight"] = matrix,
            ["blocks.0.mlp.mlp.0.weight"] = matrix,
            ["blocks.0.mlp.mlp.0.weight_scale"] = matrix,
        };
        SafeTensorsWriter.Save(source, weights);
        Assert.Throws<HartsyInferenceException>(() => CheckpointQuantizer.Quantize(job));
        weights.Remove("blocks.0.mlp.mlp.0.weight_scale");
        matrix.AsSpan<float>()[1] = float.NaN;
        SafeTensorsWriter.Save(source, weights);
        Assert.Throws<HartsyInferenceException>(() => CheckpointQuantizer.Quantize(job));
        Assert.False(File.Exists(output));
    }

    [Fact]
    public void DreamLite2GgufPreservesSpatialAndTimeProjections()
    {
        string source = Path.Combine(_dir, "dreamlite2.safetensors");
        string output = Path.Combine(_dir, "dreamlite2.gguf");
        using Tensor matrix = Bf16(Wave(256 * 256), 256, 256);
        SafeTensorsWriter.Save(source, new Dictionary<string, Tensor>
        {
            ["dl2_down_blocks_L0.0.pw1.weight"] = matrix,
            ["time_embed.linear.weight"] = matrix,
            ["transformer_blocks.0.attn1.to_q.weight"] = matrix,
            ["full_attention_blocks_before.0.ff.fc1.weight"] = matrix,
        }, null);
        foreach (GgufQuantPolicy policy in new[] { GgufQuantPolicy.Q4_K_S, GgufQuantPolicy.Q4_K_M,
            GgufQuantPolicy.Q5_K_M, GgufQuantPolicy.Q6_K, GgufQuantPolicy.Q8_0 })
        {
            QuantizationReport report = CheckpointQuantizer.Quantize(new QuantizationJob
            {
                SourcePath = source, OutputPath = output, Architecture = "dreamlite2", Overwrite = true,
                Target = new QuantizationTarget(QuantizationTargetKind.Gguf, policy, policy.BackboneDType.Name),
            });
            Assert.Equal(2, report.QuantizedCount);
            using CheckpointSource opened = CheckpointSource.Open(output);
            Assert.Equal(DType.F16, opened.Weights["dl2_down_blocks_L0.0.pw1.weight"].DType);
            Assert.Equal(DType.F16, opened.Weights["time_embed.linear.weight"].DType);
            Assert.Equal(policy.BackboneDType, opened.Weights["transformer_blocks.0.attn1.to_q.weight"].DType);
        }
    }

    [Fact]
    public void Fp8ScaledCopyKeepsTheIdentityAndDigestsItsOwnPayload()
    {
        string source = WriteSource(Identity());
        string output = Path.Combine(_dir, "out", "fp8.safetensors");

        CheckpointQuantizer.Quantize(Job(source, output, QuantizationTargetKind.Fp8Scaled));

        CheckpointHeader header = CheckpointHeader.Read(output);
        Assert.Equal("iris-z-small", header.Metadata["modelspec.architecture"]);
        Assert.Equal("other", header.Metadata["modelspec.license"]);
        Assert.Equal("Iris-Z-small (fp8-scaled)", header.Metadata["modelspec.title"]);
        Assert.Equal("fp8-scaled", header.Metadata["hartsy.quant"]);
        Assert.Equal(DType.F8E4M3, header.Descriptors["layer.weight"].DType);
        Assert.Equal("0x" + PayloadSha256(output), header.Metadata[ArtifactMetadata.HashKey]);
    }

    [Fact]
    public void FP8CopyOfAnUnidentifiedSourceWritesNoMetadata()
    {
        string source = WriteSource(metadata: null);
        string output = Path.Combine(_dir, "out", "fp8.safetensors");

        CheckpointQuantizer.Quantize(Job(source, output, QuantizationTargetKind.Fp8Scaled));

        Assert.Empty(CheckpointHeader.Read(output).Metadata);
    }

    [Fact]
    public void OutputEstimateFollowsTheTargetsStorageAndNotTheSourceFile()
    {
        string source = WriteSource(Identity());
        using CheckpointSource opened = CheckpointSource.Open(source);

        Assert.Equal(1058820, CheckpointQuantizer.EstimateOutputBytes(opened, new QuantizationTarget(QuantizationTargetKind.Fp8Scaled)));
        Assert.Equal(1073152, CheckpointQuantizer.EstimateOutputBytes(opened, new QuantizationTarget(QuantizationTargetKind.Int8ConvRot)));
        Assert.Equal(600068, CheckpointQuantizer.EstimateOutputBytes(opened, new QuantizationTarget(QuantizationTargetKind.Nvfp4)));
        Assert.Equal(1120512, CheckpointQuantizer.EstimateOutputBytes(opened, new QuantizationTarget(QuantizationTargetKind.Gguf, GgufQuantPolicy.Q8_0, "Q8_0")));
        Assert.True(CheckpointQuantizer.EstimateOutputBytes(opened, new QuantizationTarget(QuantizationTargetKind.Fp8Scaled)) < new FileInfo(source).Length);
    }

    [Fact]
    public void QuantizedCopyRecordsItsOwnLineageAndWriter()
    {
        Dictionary<string, string> inherited = new(StringComparer.Ordinal)
        {
            ["modelspec.architecture"] = "iris-z-small",
            ["modelspec.license"] = "FLUX Non-Commercial License",
            ["modelspec.title"] = "Iris-Z-small (bf16)",
            ["modelspec.hash_sha256"] = "0x" + new string('0', 64),
            ["hartsy.precision"] = "bf16",
            ["hartsy.converter"] = "HartsyInference.SafeTensorsMergeService",
            ["hartsy.source_file"] = "transformer-00001-of-00004.safetensors,transformer-00002-of-00004.safetensors",
            ["hartsy.source_sha256"] = "251dbeb527e896fff1714cedd678a8f28bd30ba0654431270748875b8c3a466a",
        };
        string source = WriteSource(inherited);
        string output = Path.Combine(_dir, "out", "fp8.safetensors");

        CheckpointQuantizer.Quantize(Job(source, output, QuantizationTargetKind.Fp8Scaled));

        IReadOnlyDictionary<string, string> meta = CheckpointHeader.Read(output).Metadata;
        Assert.Equal("fp8-scaled", meta["hartsy.precision"]);
        Assert.Equal("HartsyInference.CheckpointQuantizer", meta["hartsy.converter"]);
        Assert.Equal("source.safetensors", meta["hartsy.source_file"]);
        Assert.Equal("transformer-00001-of-00004.safetensors,transformer-00002-of-00004.safetensors", meta["hartsy.parent_source_file"]);
        Assert.Equal("251dbeb527e896fff1714cedd678a8f28bd30ba0654431270748875b8c3a466a", meta["hartsy.parent_source_sha256"]);
        Assert.False(meta.ContainsKey("hartsy.source_sha256"));
        Assert.Equal(DateTime.UtcNow.ToString("yyyy-MM-dd", CultureInfo.InvariantCulture), meta["modelspec.date"]);
    }

    [Fact]
    public void TitleKeepsItsOwnParenthesisAndTakesTheQuantLabel()
    {
        string source = WriteSource(new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["modelspec.architecture"] = "lance",
            ["modelspec.title"] = "Lance (Image)",
            ["modelspec.hash_sha256"] = "0x" + new string('0', 64),
        });
        string output = Path.Combine(_dir, "out", "fp8.safetensors");

        CheckpointQuantizer.Quantize(Job(source, output, QuantizationTargetKind.Fp8Scaled));

        Assert.Equal("Lance (Image) (fp8-scaled)", CheckpointHeader.Read(output).Metadata["modelspec.title"]);
    }

    [Fact]
    public void GgufCopyIsLabelledByItsPresetAndKeepsTheIdentity()
    {
        string source = WriteSource(Identity());
        string output = Path.Combine(_dir, "out", "q8.gguf");

        CheckpointQuantizer.Quantize(new QuantizationJob
        {
            SourcePath = source,
            OutputPath = output,
            Architecture = "flux",
            Target = new QuantizationTarget(QuantizationTargetKind.Gguf, GgufQuantPolicy.Q8_0, "Q8_0"),
        });

        CheckpointHeader header = CheckpointHeader.Read(output);
        Assert.Equal("Q8_0", header.Metadata["hartsy.quant"]);
        Assert.Equal("Iris-Z-small (Q8_0)", header.Metadata["modelspec.title"]);
        Assert.Equal("iris-z-small", header.Metadata["modelspec.architecture"]);
        Assert.Equal("other", header.Metadata["modelspec.license"]);
    }

    [Fact]
    public void NvfpCopyWritesComfyCompanionsAndTheLayerMarker()
    {
        string source = WriteSource(Identity());
        string output = Path.Combine(_dir, "out", "nvfp4.safetensors");

        QuantizationReport report = CheckpointQuantizer.Quantize(Job(source, output, QuantizationTargetKind.Nvfp4));

        Assert.Equal(1, report.QuantizedCount);
        CheckpointHeader header = CheckpointHeader.Read(output);
        // Two FP4 values per byte; one E4M3 block scale per 16 values; one F32 tensor scale.
        Assert.Equal(Side * Side / 2, header.Descriptors["layer.weight"].ByteLength);
        Assert.Equal(Side * (Side / Nvfp4Codec.GroupSize), header.Descriptors["layer.weight_scale"].ByteLength);
        Assert.Equal(sizeof(float), header.Descriptors["layer.weight_scale_2"].ByteLength);
        // Ineligible tensors stay BF16, and the norm keeps its name and shape.
        Assert.Equal(DType.BF16, header.Descriptors["tiny.weight"].DType);
        Assert.Equal(DType.BF16, header.Descriptors["layer.norm.weight"].DType);
        Assert.Contains("\"layer\"", header.Metadata["_quantization_metadata"]);
        Assert.Contains("nvfp4", header.Metadata["_quantization_metadata"]);
        Assert.Equal("nvfp4", header.Metadata["hartsy.quant"]);
    }

    [Fact]
    public void NvfpCopyDecodesBackToTheSourceWithinTheFormatsError()
    {
        float[] values = Wave(Side * Side);
        string source = WriteSource(Identity());
        string output = Path.Combine(_dir, "out", "nvfp4.safetensors");
        CheckpointQuantizer.Quantize(Job(source, output, QuantizationTargetKind.Nvfp4));

        // The default open decodes each ComfyUI NVFP4 group back to a dense weight and folds its scales in, which is
        // the path a CPU load takes. The scale companions must be gone from the decoded view.
        using CheckpointSource copy = CheckpointSource.Open(output);
        Assert.False(copy.Weights.ContainsKey("layer.weight_scale"));
        using Tensor dense = copy.Weights["layer.weight"].CastTo(DType.F32);
        float[] decoded = dense.AsSpan<float>().ToArray();

        // E2M1 steps are at most 2 blocks-scale units apart at the top of the range, so a value is off by at most a sixth of
        // its block's maximum. The block scales are themselves E4M3, which adds a little more; 0.2 of the tensor's maximum
        // leaves room for that without letting a wrong layout through.
        float maxAbs = values.Max(MathF.Abs);
        Assert.Equal(values.Length, decoded.Length);
        float worst = 0f;
        for (int i = 0; i < values.Length; i++)
        {
            worst = MathF.Max(worst, MathF.Abs(decoded[i] - values[i]));
        }
        Assert.True(worst <= 0.2f * maxAbs, $"worst abs error {worst} exceeds 0.2 x max {maxAbs}");
    }
}
