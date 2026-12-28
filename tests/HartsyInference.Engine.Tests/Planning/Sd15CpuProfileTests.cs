using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.Services;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit;

namespace HartsyInference.Engine.Tests.HostMemory;

[Collection(HostMemoryCountersCollection.Name)]
public sealed class Sd15CpuProfileTests : IDisposable
{
    private const string Text = "cond_stage_model.transformer.text_model.";
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"sd15-cpu-{Guid.NewGuid():N}.safetensors");
    private readonly ModelSpec _spec;
    private readonly long _owned;

    public Sd15CpuProfileTests()
    {
        using Tensor half = new(new TensorShape(4), DType.F16);
        using Tensor bfloat = new(new TensorShape(2), DType.BF16);
        using Tensor mapped = new(new TensorShape(8), DType.F32);
        Dictionary<string, Tensor> tensors = new()
        {
            ["model.diffusion_model.input_blocks.0.0.weight"] = half,
            ["first_stage_model.decoder.conv_in.weight"] = half,
            [Text + "embeddings.token_embedding.weight"] = half,
            [Text + "embeddings.position_embedding.weight"] = bfloat,
            [Text + "final_layer_norm.weight"] = mapped,
            [Text + "final_layer_norm.bias"] = mapped,
            [Text + "embeddings.position_ids"] = half,
            [Text + "unused.weight"] = half,
        };
        string[] modules = ["layer_norm1", "layer_norm2", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.out_proj", "mlp.fc1", "mlp.fc2"];
        for (int i = 0; i < ClipTextEncoderConfig.Sd15.NumLayers; i++)
        {
            foreach (string module in modules)
            {
                tensors.Add($"{Text}encoder.layers.{i}.{module}.weight", half);
                tensors.Add($"{Text}encoder.layers.{i}.{module}.bias", bfloat);
            }
        }
        SafeTensorsWriter.Save(_path, tensors);
        _spec = new ModelSpec { Requested = "sd15", Modality = Modality.Image, LocalPath = _path };
        _owned = (1 + ClipTextEncoderConfig.Sd15.NumLayers * modules.Length) * 6 * sizeof(float);
    }

    public void Dispose() => File.Delete(_path);

    [Fact]
    public async Task PreviewCountsOnlyTheClipCopiesTheRealLoaderOwns()
    {
        using InferenceEngine engine = new("cpu");
        engine.HostMemoryProbe = () => new(8L << 30, 4L << 30, 6L << 30);
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(_spec, new(512, 512));
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Contains("workspace", preview.Reason);
        HostMemoryEstimate estimate = preview.Host!.Estimate;
        Assert.False(estimate.Declared);
        Assert.Equal(_owned, estimate.OwnedBytes);
        Assert.Equal(new FileInfo(_path).Length, estimate.MappedBytes);
        Assert.Equal(estimate.MappedBytes, estimate.AdditionalMappedBytes(cached: true));
        Assert.Null(CheckpointMemoryProfile.ForStagedCpu(_spec));

        using SafeTensorsLoader loader = new();
        loader.Load(_path);
        ClipTextEncoder encoder = new(ClipTextEncoderConfig.Sd15);
        encoder.LoadWeights(Sd15CheckpointConverter.Convert(loader.GetAllTensors()).ClipL);
        Tensor[] copies = encoder.EnumerateWeights().Where(static weight => weight.OwnsMemory).ToArray();
        try
        {
            Assert.All(copies, weight => Assert.Equal(DType.F32, weight.DType));
            Assert.Equal(estimate.OwnedBytes, copies.Sum(static weight => weight.ElementCount * sizeof(float)));
        }
        finally
        {
            foreach (Tensor tensor in copies) tensor.Dispose();
        }
    }

    [Fact]
    public async Task UnsupportedCheckpointExtraCannotBypassACpuRamLimit()
    {
        // An extra training tensor takes this file outside the ordinary floating-point profile.
        // The converter ignores it, so losing that profile cannot grant a more permissive load.
        string path = _path + ".extra.safetensors";
        try
        {
            using (SafeTensorsLoader source = new())
            using (Tensor extra = new(new TensorShape(1), DType.I64))
            {
                source.Load(_path);
                Dictionary<string, Tensor> tensors = source.GetAllTensors();
                tensors.Add("global_step", extra);
                SafeTensorsWriter.Save(path, tensors);
            }
            ModelSpec spec = _spec with { LocalPath = path };
            using InferenceEngine engine = new("cpu");
            engine.HostMemoryProbe = () => new(8L << 30, 4L << 30, 6L << 30);
            Assert.Null(CheckpointMemoryProfile.For(spec).Sd15Cpu);
            MemoryPolicy memory = new() { RamLimit = "3 GiB" };
            MemoryFit preview = await engine.MemoryEstimation.AssessAsync(spec, new(512, 512) { Memory = memory });
            Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
            Assert.Contains("host memory policy cannot be guaranteed", preview.Reason);
            NotSupportedException rejected = Assert.Throws<NotSupportedException>(() =>
                engine.GetOrConstructRecipe(spec, new ImageRequest { Prompt = "", Memory = memory }));
            Assert.Equal(preview.Reason, rejected.Message);
            Assert.Empty(engine.LoadedPipelineKeys);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task LimitBelowTheMinimumIsRefusedAndALargerLimitIsNotCertified(bool forbidStorage)
    {
        using InferenceEngine engine = new("cpu");
        HostMemoryReading machine = new(8L << 30, 4L << 30, 6L << 30);
        engine.HostMemoryProbe = () => machine;
        long minimum = _owned + (forbidStorage ? new FileInfo(_path).Length : 0);
        MemoryPolicy policy = new() { RamLimit = $"{minimum - 1}", StorageOffload = forbidStorage ? "off" : null };
        MemoryFit denied = await engine.MemoryEstimation.AssessAsync(_spec, new(512, 512) { Memory = policy });
        Assert.Equal(MemoryFitVerdict.Infeasible, denied.Verdict);
        OutOfHostMemoryException error = Assert.Throws<OutOfHostMemoryException>(() => Admit(engine, policy, machine));
        Assert.Equal(minimum, error.RequiredBytes);
        Assert.Equal(error.Message, denied.Reason);
        Assert.Contains("full generation peak is unknown", denied.Reason);

        policy = policy with { RamLimit = "2GiB" };
        MemoryFit unknown = await engine.MemoryEstimation.AssessAsync(_spec, new(512, 512) { Memory = policy });
        Assert.Equal(MemoryFitVerdict.Unknown, unknown.Verdict);
        Assert.Equal(unknown.Reason, Assert.Throws<NotSupportedException>(() => Admit(engine, policy, machine)).Message);
    }

    [Fact]
    public async Task ColdClaimsRespectCommitAndAnonymousRoomAndDoNotRepeatOnCacheHits()
    {
        using InferenceEngine engine = new("cpu");
        HostMemoryReading machine = new(8L << 30, 0, _owned) { AnonymousRoomBytes = _owned };
        engine.HostMemoryProbe = () => machine;
        using (MemoryReservation? lease = Admit(engine, new(), machine))
        {
            Assert.NotNull(lease);
            Assert.Equal(0L, MemoryReservation.Available("host", _owned));
            Assert.Equal(0L, MemoryReservation.Available("commit", _owned));
            Assert.Null(Admit(engine, new(), machine, cached: true));
            Assert.Equal(MemoryFitVerdict.Infeasible, (await engine.MemoryEstimation.AssessAsync(_spec, new(512, 512))).Verdict);
        }
        Assert.Equal(_owned, MemoryReservation.Available("host", _owned));
        Assert.Equal(_owned, MemoryReservation.Available("commit", _owned));
        machine = machine with { AvailableCommitBytes = 0 };
        Assert.Contains("commit", Assert.Throws<OutOfHostMemoryException>(() => Admit(engine, new(), machine)).Message);
    }

    private MemoryReservation? Admit(InferenceEngine engine, MemoryPolicy memory, HostMemoryReading machine, bool cached = false) =>
        RecipeMemoryAdmission.Admit(_spec, new(512, 512), machine,
            HostMemoryDevice.Of(engine.Backend, 0, VramPolicy.For(VramTier.Auto)), engine.Backend, memory,
            PlacementConfig.Single, cached, 0, CancellationToken.None, _ => engine.Backend);
}
