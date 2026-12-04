using System.Text.Json;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Duo;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Duo;

/// <summary>The int8 ConvRot repack of a BF16 Duo merge on a tiny two-block backbone (hidden 16, 2 heads of 8, ffn 32, ConvRot group 16): which
/// tensors become int8 (mlp.fc2 unrotated at full precision, the others rotated), that the rows decode to the merge within the int8 step, that the engine's checkpoint reader folds the companions onto the
/// weight, the manifest it carries, and what it refuses.</summary>
public sealed class DuoQuantizerTests : IDisposable
{
    private const int Heads = 2, HeadDim = 8, Inner = Heads * HeadDim, Hidden = 16, Ffn = 32, Rank = 2, Group = 16;
    private static readonly string[] _linears = ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"];
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"duo-quant-{Guid.NewGuid():N}");

    public void Dispose()
    {
        if (Directory.Exists(_root))
        {
            Directory.Delete(_root, recursive: true);
        }
    }

    [Fact]
    public void TheBlockLinearsBecomeInt8RowsAndEverythingElseIsCopiedAsMerged()
    {
        (string merged, string quantized) = MergeAndQuantize();

        Dictionary<string, (DType DType, long[] Shape)> output = Headers(quantized);
        Dictionary<string, (DType DType, long[] Shape)> source = Headers(merged);
        foreach (string layer in _linears)
        {
            for (int block = 0; block < 2; block++)
            {
                string key = $"blocks.{block}.{layer}";
                Assert.Equal(DType.I8, output[key + ".weight"].DType);
                Assert.Equal(source[key + ".weight"].Shape, output[key + ".weight"].Shape);
                Assert.Equal(DType.F32, output[key + ".weight_scale"].DType);
                Assert.Equal(new[] { source[key + ".weight"].Shape[0], 1L }, output[key + ".weight_scale"].Shape);
                Assert.Equal(DType.U8, output[key + ComfyQuantDescriptor.Suffix].DType);
            }
        }
        Assert.DoesNotContain(output.Keys, k => k.Contains(".adaln_proj.", StringComparison.Ordinal) && k.StartsWith("blocks.", StringComparison.Ordinal));
        using SafeTensorsShardLoader before = Shards(merged), after = Shards(quantized);
        foreach (string key in source.Keys.Where(k => !DuoQuantizer.IsQuantizedLinear(k, out _)))
        {
            Assert.Equal(Bytes(before.GetTensor(key)), Bytes(after.GetTensor(key)));
        }

        using JsonDocument index = JsonDocument.Parse(File.ReadAllText(Path.Combine(quantized, "model.safetensors.index.json")));
        Assert.Equal(output.Keys.Order(StringComparer.Ordinal),
            index.RootElement.GetProperty("weight_map").EnumerateObject().Select(p => p.Name).Order(StringComparer.Ordinal));
    }

    [Fact]
    public unsafe void TheRowsDecodeToTheMergeWithinHalfAnInt8StepPerRotatedElement()
    {
        (string merged, string quantized) = MergeAndQuantize();
        using SafeTensorsShardLoader before = Shards(merged), after = Shards(quantized);
        double largest = 0;
        foreach (string layer in _linears)
        {
            string key = $"blocks.1.{layer}";
            using Tensor reference = before.GetTensor(key + ".weight").CastTo(DType.F32);
            Tensor levels = after.GetTensor(key + ".weight"), scales = after.GetTensor(key + ".weight_scale");
            int rows = (int)levels.Shape[0], columns = (int)levels.Shape[1];
            for (int row = 0; row < rows; row++)
            {
                float scale = scales.AsReadOnlySpan<float>()[row];
                float[] decoded = new float[columns];
                for (int c = 0; c < columns; c++)
                {
                    decoded[c] = levels.AsReadOnlySpan<sbyte>()[(row * columns) + c] * scale;
                }
                if (layer != "mlp.fc2")
                {
                    Int8ConvRotCodec.ApplyRotationInPlace(decoded, Group);
                }
                double squared = 0;
                for (int c = 0; c < columns; c++)
                {
                    double error = decoded[c] - reference.AsReadOnlySpan<float>()[(row * columns) + c];
                    squared += error * error;
                }
                // The rotation is orthonormal, so a row's L2 error is at most that of half a step on every stored element.
                double bound = Math.Sqrt(columns) * scale / 2;
                Assert.True(Math.Sqrt(squared) <= bound * (1 + 1e-5), $"{key} row {row}: {Math.Sqrt(squared)} > {bound}");
                largest = Math.Max(largest, Math.Sqrt(squared));
            }
        }
        Assert.True(largest > 0, "No row moved: the weights were not quantized.");
    }

    [Fact]
    public void TheCheckpointReaderFoldsTheCompanionsOntoPackedInt8Weights()
    {
        (_, string quantized) = MergeAndQuantize();
        using CheckpointSource source = CheckpointSource.OpenShards(HfCheckpointDirectory.WeightFiles(quantized));
        Dictionary<string, Tensor> transformer = MiniMaxH3CheckpointConverter.Convert(
            new Dictionary<string, Tensor>(source.Weights, StringComparer.Ordinal), castToF32: false).Transformer;

        Assert.DoesNotContain(transformer.Keys, k => k.EndsWith(".weight_scale", StringComparison.Ordinal) || k.EndsWith(ComfyQuantDescriptor.Suffix, StringComparison.Ordinal));
        foreach (string layer in _linears)
        {
            Tensor weight = transformer[$"blocks.0.{layer}.weight"];
            Assert.Equal(DType.I8, weight.DType);
            QuantWeightInfo info = Assert.IsType<QuantWeightInfo>(weight.QuantInfo);
            Assert.Equal("int8_tensorwise", info.Format);
            Assert.Equal(layer == "mlp.fc2" ? 0 : Group, info.ConvRotGroupSize);
            Assert.Equal(weight.Shape[0], info.RowScale!.ElementCount);
            Assert.Equal(layer == "mlp.fc2", info.FullPrecisionMatMul);
        }
        Assert.Equal(DType.BF16, transformer["token_refiner.blocks.0.attn.qkv_proj.weight"].DType);
    }

    [Fact]
    public void TheManifestCarriesTheMergesLoraAndSettingsAndNamesTheQuantization()
    {
        (string merged, string quantized) = MergeAndQuantize();
        DuoRepackManifest.Contents merge = DuoRepackManifest.Read(merged), quant = DuoRepackManifest.Read(quantized);

        Assert.Equal(DuoRepackManifest.QuantizeTool, quant.Notes[DuoRepackManifest.ToolNote]);
        Assert.Equal("int8_tensorwise", quant.Notes[DuoRepackManifest.QuantNote]);
        Assert.Equal("16", quant.Notes[DuoRepackManifest.ConvRotGroupNote]);
        Assert.Equal("mlp.fc2", quant.Notes[DuoRepackManifest.FullPrecisionNote]);
        foreach (string note in new[] { DuoRepackManifest.FamilyNote, DuoRepackManifest.AlphaNote, DuoRepackManifest.InputQkvNote,
            DuoRepackManifest.HeadsNote, DuoRepackManifest.HeadDimNote, DuoRepackManifest.DropAdalnNote })
        {
            Assert.Equal(merge.Notes[note], quant.Notes[note]);
        }
        Assert.Equal(merge.Sources[DuoRepackManifest.LoraSha256Source], quant.Sources[DuoRepackManifest.LoraSha256Source]);
        Assert.Equal(merge.Sources[DuoRepackManifest.BackboneIdentitySource], quant.Sources[DuoRepackManifest.BackboneIdentitySource]);
        Assert.Equal(DuoRepackManifest.HashFile(Path.Combine(merged, DuoRepackManifest.FileName)), quant.Sources[DuoRepackManifest.MergedManifestSource]);
        Assert.Equal(HfCheckpointDirectory.WeightFiles(quantized).Select(Path.GetFileName).Append("model.safetensors.index.json").Order(StringComparer.Ordinal),
            quant.Files.Select(f => f.RelativePath).Order(StringComparer.Ordinal));
    }

    [Fact]
    public void AMergeThatKeptItsAdalnAQuantizedSourceOrAChangedShardIsRefused()
    {
        string kept = Merge(dropAdaln: false);
        Assert.Throws<InvalidDataException>(() => DuoQuantizer.QuantizeMerged(kept, Path.Combine(_root, "q1"), Options()));

        (string merged, string quantized) = MergeAndQuantize();
        Assert.Throws<InvalidDataException>(() => DuoQuantizer.QuantizeMerged(quantized, Path.Combine(_root, "q2"), Options()));

        string shard = HfCheckpointDirectory.WeightFiles(merged)[0];
        File.AppendAllText(shard, " ");
        Assert.Throws<InvalidDataException>(() => DuoQuantizer.QuantizeMerged(merged, Path.Combine(_root, "q3"), Options()));
        Assert.False(Directory.Exists(Path.Combine(_root, "q3")));
    }

    [Fact]
    public void TheMergeFolderIsNeverWrittenAndAnOutputThatHoldsFilesIsRefused()
    {
        string merged = Merge(dropAdaln: true);
        string[] before = Directory.GetFiles(merged).Select(f => $"{f}={new FileInfo(f).Length}").ToArray();
        Assert.Throws<ArgumentException>(() => DuoQuantizer.QuantizeMerged(merged, merged, Options()));
        string busy = Path.Combine(_root, "busy");
        Directory.CreateDirectory(busy);
        File.WriteAllText(Path.Combine(busy, "keep.txt"), "x");
        Assert.Contains("delete the partial output", Assert.Throws<ArgumentException>(() => DuoQuantizer.QuantizeMerged(merged, busy, Options())).Message,
            StringComparison.Ordinal);
        string inside = Path.Combine(merged, "int8");
        Assert.Throws<ArgumentException>(() => DuoQuantizer.QuantizeMerged(merged, inside, Options()));
        Assert.Throws<ArgumentException>(() => DuoQuantizer.QuantizeMerged(merged + Path.DirectorySeparatorChar, merged, Options()));
        Assert.False(Directory.Exists(inside));
        Assert.Equal(before, Directory.GetFiles(merged).Select(f => $"{f}={new FileInfo(f).Length}").ToArray());
    }

    [Fact]
    public void AGroupThatDoesNotDivideAnInputOrAnUnknownLayerIsRefusedBeforeAnythingIsWritten()
    {
        string merged = Merge(dropAdaln: true);
        string output = Path.Combine(_root, "q");
        Assert.Throws<InvalidDataException>(() => DuoQuantizer.QuantizeMerged(merged, output, Options() with { GroupSize = 64 }));
        Assert.False(Directory.Exists(output));
        Assert.Throws<ArgumentException>(() => DuoQuantizer.QuantizeMerged(merged, output, Options() with { GroupSize = 8 }));
        Assert.Throws<ArgumentException>(() => DuoQuantizer.QuantizeMerged(merged, output, Options() with { FullPrecision = ["mlp.fc3"] }));
    }

    [Fact]
    public void TheCommandLineOptionsDefaultToGroup256AndNoFullPrecisionLayer()
    {
        DuoQuantizeOptions defaults = DuoQuantizeOptions.FromArguments(null, null);
        Assert.Equal(256, defaults.GroupSize);
        Assert.Empty(defaults.FullPrecision);
        Assert.Empty(DuoQuantizeOptions.FromArguments("256", "none").FullPrecision);
        DuoQuantizeOptions named = DuoQuantizeOptions.FromArguments("64", "mlp.fc2, attn.out_proj");
        Assert.Equal(64, named.GroupSize);
        Assert.Equal(["mlp.fc2", "attn.out_proj"], named.FullPrecision);
        Assert.Throws<ArgumentException>(() => DuoQuantizeOptions.FromArguments("two", null));
    }

    [Theory]
    [InlineData("blocks.0.attn.qkv_proj.weight", true)]
    [InlineData("blocks.49.mlp.fc2.weight", true)]
    [InlineData("blocks.7.attn.out_proj.weight", true)]
    [InlineData("blocks.7.mlp.fc1.weight", true)]
    [InlineData("token_refiner.blocks.0.attn.qkv_proj.weight", false)]
    [InlineData("blocks.0.adaln_proj.linear.weight", false)]
    [InlineData("blocks.0.attn.qkv_proj.bias", false)]
    [InlineData("blocks.x.mlp.fc1.weight", false)]
    [InlineData("final_layer.video_out.weight", false)]
    [InlineData("condition_proj.weight", false)]
    public void OnlyTheFourLinearsOfTheMainBlocksAreQuantized(string key, bool quantized) =>
        Assert.Equal(quantized, DuoQuantizer.IsQuantizedLinear(key, out _));

    private static DuoQuantizeOptions Options() => new() { GroupSize = Group, FullPrecision = ["mlp.fc2"] };

    private (string Merged, string Quantized) MergeAndQuantize()
    {
        string merged = Merge(dropAdaln: true);
        string quantized = Path.Combine(_root, "quantized");
        IReadOnlyList<string> written = DuoQuantizer.QuantizeMerged(merged, quantized, Options());
        DuoRepackManifest.WriteQuantized(quantized, written, merged, Options(), new Dictionary<string, string>());
        return (merged, quantized);
    }

    private string Merge(bool dropAdaln)
    {
        string backbone = Path.Combine(_root, "backbone"), dcp = Path.Combine(_root, "dcp");
        if (!Directory.Exists(backbone))
        {
            WriteBackbone(backbone);
            WriteLora(dcp);
        }
        string merged = Path.Combine(_root, dropAdaln ? "merged" : "merged-kept");
        using DuoLoraSource lora = DuoLoraSource.FromDcp(dcp);
        DuoMergeOptions options = new() { Heads = Heads, HeadDim = HeadDim, DropBlockAdalnProj = dropAdaln };
        IReadOnlyList<string> written = DuoRepacker.MergeBackbone(backbone, lora, merged, options);
        DuoRepackManifest.WriteMerge(merged, written, backbone, dcp, lora, options, new Dictionary<string, string>());
        return merged;
    }

    private static void WriteBackbone(string folder)
    {
        Directory.CreateDirectory(folder);
        List<(string, DcpFixture.Tensor1)> shared =
        [
            ("video_patch_proj.weight", DcpFixture.F32([Hidden, 6], Gaussian(Hidden * 6, 1))),
            ("condition_proj.weight", DcpFixture.Bf16([Hidden, 5], Gaussian(Hidden * 5, 2))),
            ("token_refiner.blocks.0.attn.qkv_proj.weight", DcpFixture.Bf16([3 * Inner, Hidden], Gaussian(3 * Inner * Hidden, 3))),
            ("final_layer.video_out.weight", DcpFixture.F32([6, Hidden], Gaussian(6 * Hidden, 4))),
        ];
        List<(string, DcpFixture.Tensor1)> blocks = [];
        for (int block = 0; block < 2; block++)
        {
            int seed = 100 * (block + 1);
            blocks.Add(($"blocks.{block}.norm1.weight", DcpFixture.F32([Hidden], Gaussian(Hidden, seed))));
            blocks.Add(($"blocks.{block}.adaln_proj.linear.weight", DcpFixture.Bf16([18 * Hidden, 6], Gaussian(18 * Hidden * 6, seed + 1))));
            blocks.Add(($"blocks.{block}.attn.qkv_proj.weight", DcpFixture.Bf16([3 * Inner, Hidden], Gaussian(3 * Inner * Hidden, seed + 2))));
            blocks.Add(($"blocks.{block}.attn.q_norm.weight", DcpFixture.F32([HeadDim], Gaussian(HeadDim, seed + 3))));
            blocks.Add(($"blocks.{block}.attn.out_proj.weight", DcpFixture.Bf16([Hidden, Inner], Gaussian(Hidden * Inner, seed + 4))));
            blocks.Add(($"blocks.{block}.mlp.fc1.weight", DcpFixture.Bf16([2 * Ffn, Hidden], Gaussian(2 * Ffn * Hidden, seed + 5))));
            blocks.Add(($"blocks.{block}.mlp.fc2.weight", DcpFixture.Bf16([Hidden, Ffn], Gaussian(Hidden * Ffn, seed + 6))));
        }
        WriteShard(Path.Combine(folder, "model-00001-of-00002.safetensors"), shared);
        WriteShard(Path.Combine(folder, "model-00002-of-00002.safetensors"), blocks);
    }

    private static void WriteLora(string folder)
    {
        (string Module, int In, int Out)[] modules =
        [
            ("transformer_blocks.0.attn.to_q", Hidden, Inner), ("transformer_blocks.1.attn.to_v", Hidden, Inner),
            ("transformer_blocks.0.ff.net.0.proj", Hidden, 2 * Ffn), ("transformer_blocks.1.attn.to_out.0", Inner, Hidden),
        ];
        Dictionary<string, DcpFixture.Tensor1> tensors = [];
        int seed = 500;
        foreach ((string module, int inDim, int outDim) in modules)
        {
            tensors[$"models.student.{module}.lora_A.default.weight"] = DcpFixture.F32([Rank, inDim], Gaussian(Rank * inDim, seed++));
            tensors[$"models.student.{module}.lora_B.default.weight"] = DcpFixture.F32([outDim, Rank], Gaussian(outDim * Rank, seed++));
        }
        DcpFixture.Write(folder, tensors);
    }

    private static unsafe void WriteShard(string path, List<(string Name, DcpFixture.Tensor1 Tensor)> tensors)
    {
        List<SafeTensorsStreamWriter.Entry> entries = [];
        foreach ((string name, DcpFixture.Tensor1 source) in tensors)
        {
            DcpFixture.Tensor1 t = source;
            entries.Add(new SafeTensorsStreamWriter.Entry(name, t.DType, new TensorShape(t.Shape), () =>
            {
                Tensor tensor = new(new TensorShape(t.Shape), t.DType);
                t.Bytes.CopyTo(new Span<byte>(tensor.DataPointer, t.Bytes.Length));
                return (tensor, true);
            }));
        }
        SafeTensorsStreamWriter.Write(path, entries);
    }

    private static Dictionary<string, (DType DType, long[] Shape)> Headers(string folder)
    {
        Dictionary<string, (DType, long[])> all = new(StringComparer.Ordinal);
        foreach (string shard in HfCheckpointDirectory.WeightFiles(folder))
        {
            foreach ((string key, SafeTensorDescriptor descriptor) in SafeTensorHeaderReader.Read(shard).Tensors)
            {
                all[key] = (descriptor.DType, Enumerable.Range(0, descriptor.Shape.Rank).Select(i => descriptor.Shape[i]).ToArray());
            }
        }
        return all;
    }

    private static SafeTensorsShardLoader Shards(string folder)
    {
        SafeTensorsShardLoader loader = new();
        foreach (string shard in HfCheckpointDirectory.WeightFiles(folder))
        {
            loader.LoadShard(shard);
        }
        return loader;
    }

    private static unsafe byte[] Bytes(Tensor tensor) =>
        new ReadOnlySpan<byte>(tensor.DataPointer, (int)tensor.DType.ComputeByteCount(tensor.ElementCount)).ToArray();

    private static float[] Gaussian(int count, int seed)
    {
        Random random = new(seed);
        float[] values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = (float)(Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble()) * 0.25);
        }
        return values;
    }
}
