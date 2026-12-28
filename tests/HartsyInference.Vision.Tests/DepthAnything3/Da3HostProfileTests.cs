using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Tests.Shared;
using HartsyInference.Vision.DepthAnything3;
using HartsyInference.Vision.Dinov2;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.DepthAnything3;

[CollectionDefinition(nameof(Da3HostCounters), DisableParallelization = true)]
public sealed class Da3HostCounters;

/// <summary>Compare process-wide native and mapping counters before and after load, without relying on finalization.</summary>
[Collection(nameof(Da3HostCounters))]
public sealed class Da3HostProfileTests(ITestOutputHelper output)
{
    [Fact]
    public void SyntheticOfficialAndSplitLayoutsRetainOnlyPermutedQk()
    {
        string path = Da3RandomWeights.SmallCheckpoint();
        CheckLoad(path, Da3Preset.Small);
        using SafeTensorsLoader loader = new();
        loader.Load(path);
        Dictionary<string, Tensor> weights = loader.GetAllTensors();
        Dictionary<string, Tensor> split = Dinov2HubKeys.Remap(weights, "model.backbone.pretrained.", Da3Preset.Small.Backbone);
        Dictionary<string, Tensor> repack = split.ToDictionary(p => "backbone." + p.Key, p => p.Value);
        repack.Add("backbone.embeddings.camera_token", weights["model.backbone.pretrained.camera_token"]);
        foreach ((string key, Tensor tensor) in weights)
            if (!key.StartsWith("model.backbone.", StringComparison.Ordinal)) repack.Add(key["model.".Length..], tensor);

        // Split checkpoints can omit LayerScale. The official remapper requires it.
        Assert.True(repack.Remove("backbone.encoder.layer.0.layer_scale1.lambda1"));
        Assert.True(repack.Remove("backbone.encoder.layer.1.layer_scale2.lambda1"));
        Dictionary<string, SafeTensorDescriptor> descriptors = [];
        foreach ((string key, Tensor tensor) in repack)
        {
            Assert.True(TensorFileExtents.TryGet(tensor, out _, out long offset));
            descriptors.Add(key, new SafeTensorDescriptor
            {
                Name = key, Shape = tensor.Shape, DType = tensor.DType, DataOffset = offset,
                ByteLength = Tensor.ComputeByteSize(tensor.Shape, tensor.DType),
            });
        }
        long length = new FileInfo(path).Length;
        descriptors["marker"] = new SafeTensorDescriptor
        {
            Name = "marker", Shape = new TensorShape(0), DType = DType.F32, DataOffset = length, ByteLength = 0,
        };
        Da3HostProfile profile = Assert.IsType<Da3HostProfile>(Da3HostProfile.FromHeader(descriptors, length));
        Assert.Equal(9_469_952L, profile.OwnedBytes);
        long before = NativeBuffer.LiveBytes;
        using (Da3Model model = new(profile.Preset))
        {
            model.LoadWeights(repack);
            Assert.Equal(profile.OwnedBytes, NativeBuffer.LiveBytes - before);
        }
        Assert.Equal(before, NativeBuffer.LiveBytes);

        const string gate = "backbone.encoder.layer.0.mlp.weights_in.weight";
        descriptors[gate] = new SafeTensorDescriptor
        {
            Name = gate, Shape = new TensorShape(3, 384), DType = DType.F32, DataOffset = 0, ByteLength = 3 * 384 * sizeof(float),
        };
        Assert.Contains(gate, Assert.Throws<InvalidDataException>(() => Da3HostProfile.FromHeader(descriptors, length)).Message);
        descriptors.Remove(gate);

        const string query = "backbone.encoder.layer.4.attention.attention.query.weight";
        SafeTensorDescriptor original = descriptors[query];
        descriptors[query] = new SafeTensorDescriptor
        {
            Name = query, Shape = original.Shape, DType = DType.BF16, DataOffset = original.DataOffset,
            ByteLength = original.ByteLength / 2,
        };
        Assert.Null(Da3HostProfile.FromHeader(descriptors, length));
        const string norm = "backbone.encoder.layer.5.attention.q_norm.weight";
        SafeTensorDescriptor saved = descriptors[norm];
        descriptors.Remove(norm);
        Assert.Contains(norm, Assert.Throws<InvalidDataException>(() => Da3HostProfile.FromHeader(descriptors, length)).Message);
        descriptors[norm] = saved;
        descriptors[query] = new SafeTensorDescriptor
        {
            Name = query, Shape = original.Shape, DType = DType.F32, DataOffset = original.DataOffset,
            ByteLength = original.ByteLength - sizeof(float),
        };
        Assert.Throws<InvalidDataException>(() => Da3HostProfile.FromHeader(descriptors, length));
        descriptors[query] = new SafeTensorDescriptor
        {
            Name = query, Shape = new TensorShape(192, 768), DType = DType.F32, DataOffset = original.DataOffset,
            ByteLength = original.ByteLength,
        };
        Assert.Contains(query, Assert.Throws<InvalidDataException>(() => Da3HostProfile.FromHeader(descriptors, length)).Message);
        descriptors.Remove(query);
        Assert.Contains(query, Assert.Throws<InvalidDataException>(() => Da3HostProfile.FromHeader(descriptors, length)).Message);
    }

    [Theory]
    [InlineData("""{"stub":{"dtype":"F32","shape":[384,384],"data_offsets":[0,0]}}""", 0)]
    [InlineData("""{"stub":{"dtype":"F32","shape":[384,384],"data_offsets":[0,0]}}""", 4)]
    [InlineData("""{"half":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"stub":{"dtype":"F32","shape":[2],"data_offsets":[2,6]}}""", 6)]
    [InlineData("""{"stub":{"dtype":"BF16","shape":[2],"data_offsets":[0,2]}}""", 2)]
    public void OpenMappingRejectsMismatchedPayloadEvenBeforeRecognizingTheLayout(string header, int payload)
    {
        string path = Path.GetTempFileName();
        try
        {
            using (BinaryWriter writer = new(File.Create(path)))
            {
                byte[] json = System.Text.Encoding.UTF8.GetBytes(header);
                writer.Write((long)json.Length);
                writer.Write(json);
                writer.Write(new byte[payload]);
            }
            using SafeTensorsLoader loader = new();
            loader.Load(path);
            Assert.Contains("stub", Assert.Throws<InvalidDataException>(() => Da3HostProfile.Read(loader)).Message);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(-2L, -2L)]
    [InlineData(4294967680L, 1L)] // Casting the first dimension to int would silently produce 384.
    [InlineData(2147483647L, 2147483647L)]
    public void InvalidDimensionsCannotWrapIntoValidSpans(long rows, long columns)
    {
        SafeTensorDescriptor bad = new()
        {
            Name = "bad", Shape = new TensorShape(rows, columns), DType = DType.F32, DataOffset = 0,
            ByteLength = unchecked(rows * columns * sizeof(float)),
        };
        Dictionary<string, SafeTensorDescriptor> header = new() { [bad.Name] = bad };
        Assert.Contains("invalid shape", Assert.Throws<InvalidDataException>(() => Da3HostProfile.FromHeader(header, long.MaxValue)).Message);
    }

    [Fact]
    public void MixedSingleViewCannotLoadRotaryNorms()
    {
        // These keys identify the single-view preset. Its attention has no rotary tables.
        Dictionary<string, SafeTensorDescriptor> header = [];
        long offset = 0;
        void Add(string name, int width, DType type)
        {
            long size = type.ComputeByteCount(width);
            header[name] = new SafeTensorDescriptor
            {
                Name = name, Shape = new TensorShape(width), DType = type, DataOffset = offset, ByteLength = size,
            };
            offset += size;
        }
        Add("backbone.embeddings.cls_token", 1024, DType.F16);
        Add("head.scratch.sky_output_conv2.0.weight", 32, DType.F32);
        for (int i = 0; i < 24; i++) Add($"backbone.encoder.layer.{i}.norm1.weight", 1024, DType.F32);
        Add("backbone.encoder.layer.23.attention.q_norm.weight", 64, DType.F32);
        Assert.Contains("q_norm", Assert.Throws<InvalidDataException>(() => Da3HostProfile.FromHeader(header, offset)).Message);
    }

    [Theory]
    [InlineData("model.head.projects.0.weight", 46)]
    [InlineData("model.head.scratch.layer1_rn.weight", 60)]
    public void DualHeadPositionEmbeddingRejectsWidthsBeforeForward(string name, int width)
    {
        SafeTensorHeader source = SafeTensorHeaderReader.Read(Da3RandomWeights.SmallCheckpoint());
        Dictionary<string, SafeTensorDescriptor> header = new(source.Tensors);
        SafeTensorDescriptor original = header[name];
        TensorShape shape = new(width, original.Shape[1], original.Shape[2], original.Shape[3]);
        header[name] = new SafeTensorDescriptor
        {
            Name = name, Shape = shape, DType = DType.F32, DataOffset = original.DataOffset,
            ByteLength = Tensor.ComputeByteSize(shape, DType.F32),
        };
        Assert.Contains("position embeddings", Assert.Throws<InvalidDataException>(() => Da3HostProfile.FromHeader(header, source.FileLength)).Message);
    }

    [Fact]
    public void LateCameraFailureReleasesPermutationsAndPermitsRetry()
    {
        Da3Preset preset = Tiny();
        Dictionary<string, Tensor> weights = Da3RandomWeights.Model(preset, 3);
        const string key = "model.cam_dec.fc_fov.0.bias";
        Dictionary<string, Tensor> broken = new(weights);
        broken.Remove(key);
        try
        {
            using Da3Model model = new(preset);
            long before = Baseline();
            Assert.Throws<KeyNotFoundException>(() => model.LoadWeights(broken));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            model.LoadWeights(weights);
            Assert.True(NativeBuffer.LiveBytes > before);
            model.Dispose();
            Assert.Equal(before, NativeBuffer.LiveBytes);
        }
        finally
        {
            foreach (Tensor weight in weights.Values) weight.Dispose();
        }
    }

    [Fact]
    public void SingleViewTapFailureReleasesPatchCopiesAndRemainingSequences()
    {
        Da3Preset preset = Tiny() with { AltStart = -1, CatToken = false };
        Dictionary<string, Tensor> weights = Da3RandomWeights.SingleViewModel(preset, 3);
        try
        {
            using CpuBackend backend = new();
            int size = preset.Backbone.ImageSize;
            using Tensor pixels = new(new TensorShape(1, 3, size, size), DType.F32);
            pixels.AsSpan<float>().Clear(); // Materialize the caller's RGB storage before comparing native bytes.
            using Da3SingleViewModel model = new(preset);
            model.LoadWeights(weights);
            long before = Baseline();
            OperationCanceledException stop = new();
            Assert.Same(stop, Assert.Throws<OperationCanceledException>(() => model.Forward(backend, pixels, (name, _) =>
            {
                if (name == "feat_1") throw stop;
            })));
            Assert.Equal(before, NativeBuffer.LiveBytes);
            Assert.Equal(size * size, model.Forward(backend, pixels).Depth.Length);
        }
        finally
        {
            foreach (Tensor weight in weights.Values) weight.Dispose();
        }
    }

    [Fact]
    public void SingleViewBorrowsWeightsAndReleasesOnlyInterpolatedPositions()
    {
        Da3Preset preset = Tiny() with { AltStart = -1, CatToken = false };
        Dictionary<string, Tensor> weights = Da3RandomWeights.SingleViewModel(preset, 3);
        try
        {
            using CpuBackend backend = new();
            using Tensor pixels = new(new TensorShape(1, 3, 28, 42), DType.F32);
            using Da3SingleViewModel model = new(preset);
            long before = Baseline();
            model.LoadWeights(weights);
            Assert.Equal(before, NativeBuffer.LiveBytes);
            model.Forward(backend, pixels);
            long live = NativeBuffer.LiveBytes;
            model.Dispose();
            Assert.Equal((1L + 2 * 3) * preset.Backbone.HiddenSize * sizeof(float), live - NativeBuffer.LiveBytes);
            Assert.Throws<InvalidOperationException>(() => model.Forward(backend, pixels));
        }
        finally
        {
            foreach (Tensor weight in weights.Values) weight.Dispose();
        }
    }

    private static Da3Preset Tiny() => new()
    {
        Name = "tiny", AltStart = 2, OutLayers = [2, 3, 4, 5], Features = 8, OutChannels = [4, 8, 12, 16],
        Backbone = new Dinov2Preset { Name = "tiny", HiddenSize = 32, NumLayers = 6, NumHeads = 2, IntermediateSize = 64, ImageSize = 56, PatchSize = 14 },
    };

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_DA3_WEIGHTS")]
    public void Small() => CheckLocal("HARTSY_DA3_WEIGHTS", Da3Preset.Small);

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_DA3_BASE_WEIGHTS")]
    public void Base() => CheckLocal("HARTSY_DA3_BASE_WEIGHTS", Da3Preset.Base);

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_DA3_COMFY_WEIGHTS")]
    public void ComfySmall() => CheckLocal("HARTSY_DA3_COMFY_WEIGHTS", Da3Preset.Small);

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_DA3_MONO_WEIGHTS")]
    public void MonoLarge() => CheckLocal("HARTSY_DA3_MONO_WEIGHTS", Da3Preset.SingleViewLarge);

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_DA3_METRIC_WEIGHTS")]
    public void MetricLarge() => CheckLocal("HARTSY_DA3_METRIC_WEIGHTS", Da3Preset.SingleViewLarge);

    [Trait("Category", "Integration")]
    [RealWeightsFact("HARTSY_DA3_COMFY_MONO_WEIGHTS")]
    public void ComfyMonoLarge() => CheckLocal("HARTSY_DA3_COMFY_MONO_WEIGHTS", Da3Preset.SingleViewLarge);

    private void CheckLocal(string variable, Da3Preset expected) => CheckLoad(Environment.GetEnvironmentVariable(variable)!, expected);

    private static long Baseline()
    {
        GC.Collect();
        GC.WaitForPendingFinalizers();
        return NativeBuffer.LiveBytes;
    }

    private void CheckLoad(string path, Da3Preset expected)
    {
        long native = Baseline(), mapped = MmapHandle.LiveMappedBytes;
        Da3HostProfile profile = Assert.IsType<Da3HostProfile>(Da3HostProfile.Read(path));
        Assert.Equal(expected.Name, profile.Preset.Name);
        Assert.Equal(expected.IsSingleView, profile.SingleView);
        Assert.Equal(profile.PeakBytes, profile.OwnedBytes);
        Assert.Equal(native, NativeBuffer.LiveBytes);
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
        using (SafeTensorsLoader loader = new())
        {
            loader.Load(path);
            Da3HostProfile open = Assert.IsType<Da3HostProfile>(Da3HostProfile.Read(loader));
            Assert.Equal(profile.MappedBytes, open.MappedBytes);
            Assert.Equal(profile.OwnedBytes, open.OwnedBytes);
            Assert.Equal(profile.MappedBytes, MmapHandle.LiveMappedBytes - mapped);
            Dictionary<string, Tensor> weights = loader.GetAllTensors();
            Da3Preset preset = Da3Preset.FromWeights(weights);
            if (preset.IsSingleView)
            {
                using Da3SingleViewModel model = new(preset);
                model.LoadWeights(weights);
                Assert.Equal(0L, profile.OwnedBytes);
                Assert.Equal(native, NativeBuffer.LiveBytes);
            }
            else
            {
                using Da3Model model = new(preset);
                model.LoadWeights(weights);
                Assert.Equal(profile.OwnedBytes, NativeBuffer.LiveBytes - native);
                model.LoadWeights(weights);
                Assert.Equal(profile.OwnedBytes, NativeBuffer.LiveBytes - native);
            }
            Assert.Equal(native, NativeBuffer.LiveBytes);
            output.WriteLine($"{preset.Name} mapped={profile.MappedBytes} private={profile.OwnedBytes} released={NativeBuffer.LiveBytes - native == 0}");
        }
        Assert.Equal(mapped, MmapHandle.LiveMappedBytes);
    }
}
