using System.IO.Compression;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tests.Duo;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

/// <summary>Check materialization from metadata alone, without opening a production checkpoint.</summary>
public sealed class Sam3MemoryProfileTests
{
    private const string Trunk = "detector.backbone.vision_backbone.trunk.";
    private const string Language = "detector.backbone.language_backbone.";
    private const long Normalized = 1008L * 1008 * 12;
    private const long Rope = 5_308_416;

    [Fact]
    public void ZipMetadataDoesNotRequireReadingAStorageEntry()
    {
        byte[] state = new PickleBuilder(false).Dict([(b => b.Str(Trunk + "pos_embed"), b => b.Global("torch._utils", "_rebuild_tensor_v2").Tuple(
            x => x.Tuple(y => y.Str("storage"), y => y.Global("torch", "FloatStorage"), y => y.Str("0"),
                y => y.Str("cpu"), y => y.Int(3)).Op((byte)'Q'),
            x => x.Int(0), x => x.Tuple(y => y.Int(3)), x => x.Tuple(y => y.Int(1)), x => x.Bool(false),
            x => x.Global("collections", "OrderedDict").Op((byte)')').Op((byte)'R')).Op((byte)'R'))]).Finish();
        string path = Path.GetTempFileName();
        try
        {
            using (FileStream file = File.Create(path))
            using (ZipArchive archive = new(file, ZipArchiveMode.Create))
            using (Stream pickle = archive.CreateEntry("archive/data.pkl").Open()) pickle.Write(state);
            Sam3MemoryProfile profile = Sam3MemoryProfile.Read(path)!.Value;
            Assert.Equal(12, profile.SourceBytes);
            Assert.Equal(0, profile.WidenedBytes);
            Assert.Equal(Rope + 12, profile.RetainedBytes);
            Assert.Equal(0, profile.MappingBytes);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void SafetensorsContentAtAPicklePathIsCopiedBeforeWidening()
    {
        string path = Path.Combine(Path.GetTempPath(), Guid.NewGuid() + ".pt");
        try
        {
            using Tensor input = new(new TensorShape(3), DType.F16);
            input.AsSpan<Half>().Clear();
            SafeTensorsWriter.Save(path, new Dictionary<string, Tensor> { [Trunk + "ln_pre.bias"] = input });
            Sam3MemoryProfile profile = Sam3MemoryProfile.Read(path)!.Value;
            Assert.Equal(new FileInfo(path).Length, profile.MappingBytes);
            Assert.Equal(6, profile.SourceBytes);
            Assert.Equal(12, profile.WidenedBytes);
            Assert.Equal(Rope + 18, profile.RetainedBytes);
        }
        finally { File.Delete(path); }
    }

    [Fact]
    public void AliasedAndUnusedWeightsStayPrivateButOnlySelectedBackboneCopiesWiden()
    {
        Sam3MemoryProfile profile = Sam3MemoryProfile.FromDescriptors(
        [
            TensorInfo("model." + Trunk + "pos_embed", DType.F16),
            TensorInfo("tracker.shared", DType.F16),
            TensorInfo(Trunk + "ln_pre.bias", DType.F32),
            TensorInfo(Trunk + "blocks.0.attn.freqs_cis", DType.F16),
            TensorInfo("detector.backbone.vision_backbone.convs.0.conv_3x3.weight", DType.BF16),
            TensorInfo("detector.backbone.vision_backbone.convs.3.conv_3x3.weight", DType.F16),
            TensorInfo(Language + "encoder.text_projection", DType.F16),
            TensorInfo(Language + "encoder.token_embedding.weight", DType.BF16),
        ]);
        Assert.Equal(7 * 8 + 16, profile.SourceBytes);
        Assert.Equal(3 * 16, profile.WidenedBytes);
        Assert.Equal(Rope, profile.RopeBytes);
        Assert.Equal(profile.SourceBytes + profile.WidenedBytes + Rope, profile.RetainedBytes);
    }

    [Fact]
    public void TheLastReorderAndTheLaterNormalizedInputDoNotOverlap()
    {
        Sam3MemoryProfile profile = Sam3MemoryProfile.FromDescriptors(
        [
            TensorInfo("tracker.first", DType.F32),
            new PytorchTensorDescriptor { Name = "tracker.last", Shape = new TensorShape(10_000_000), DType = DType.F32, RequiresReorder = true },
        ]);
        Assert.Equal(80_000_016, profile.ArchivePeakBytes);
        PartialHostAdmission cold = profile.Admission(2, 1, cached: false);
        Assert.Equal(profile.ArchivePeakBytes + 24, cold.Weights.OwnedBytes + cold.WorkspaceBytes);
        Assert.Equal(2 * Normalized + 24, profile.Admission(2, 1, cached: true).WorkspaceBytes);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ResizeOverlapsTheLargerOfTheSourceBytesAndTheNormalizedGrid(bool cached)
    {
        Sam3MemoryProfile profile = new(50_000_000, 1_000_000, Rope, 50_000_000, 0);
        Assert.Equal(24 + 2 * Normalized, profile.Admission(2, 1, cached).WorkspaceBytes);
        const long interleaved = 3840L * 2160 * 3;
        Assert.Equal(4 * interleaved + interleaved + Normalized, profile.Admission(3840, 2160, cached).WorkspaceBytes);
    }

    [Fact]
    public void TheInputImageOverlapsTheTransientMappingButNormalizationDoesNot()
    {
        Sam3MemoryProfile profile = new(50_000_000, 1_000_000, Rope, 50_000_000, 50_000_192);
        MemoryPolicy noStorage = new() { StorageOffload = "off" };
        PartialHostAdmission cold = profile.Admission(2, 1, cached: false);
        Assert.Equal(profile.SourceBytes + 24 + profile.MappingBytes,
            RecipeMemoryAdmission.CheckHostLimit(cold.Weights with { CpuWorkspaceBytes = cold.WorkspaceBytes }, noStorage, false, false));
        Assert.Equal(0, profile.Admission(2, 1, cached: true).Weights.MappedBytes);
    }

    [Fact]
    public void InvalidExtentsCannotWrapToASmallAdmission()
    {
        Assert.Throws<InvalidDataException>(() => Sam3MemoryProfile.FromDescriptors(
            [new PytorchTensorDescriptor { Name = "x", Shape = new TensorShape(-1), DType = DType.F32 }]));
        Assert.Throws<OverflowException>(() => Sam3MemoryProfile.FromDescriptors(
            [new PytorchTensorDescriptor { Name = "x", Shape = new TensorShape(long.MaxValue), DType = DType.F32 }]));
    }

    private static PytorchTensorDescriptor TensorInfo(string name, DType type) =>
        new() { Name = name, Shape = new TensorShape(4), DType = type, StorageKey = "alias" };
}
