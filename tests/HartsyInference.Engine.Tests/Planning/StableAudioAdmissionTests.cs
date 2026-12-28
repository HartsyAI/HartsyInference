using HartsyInference.Audio.Models.Codecs.Oobleck;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.PlacementChecks;
using HartsyInference.ModelAssets.SafeTensors;
using Table = System.Collections.Generic.Dictionary<string, HartsyInference.ModelAssets.SafeTensors.SafeTensorDescriptor>;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class StableAudioAdmissionTests
{
    private static readonly ModelSpec Spec = new() { Requested = "stableaudio", Modality = Modality.Music };
    private static readonly MusicRequest Work = new() { Prompt = "click", Duration = 1, InferSteps = 1 };
    private static readonly HostMemoryReading Plenty = new(16L << 30, 8L << 30, 8L << 30);
    private const long Retained = 624_179_200L + 32 * sizeof(float);
    private const long Workspace = (3L * 128 * 524288 + 2L * 64 * 256) * sizeof(float);

    private static SafeTensorDescriptor TensorInfo(string name, TensorShape shape, DType? type = null) => new()
    {
        Name = name, Shape = shape, DType = type ?? DType.F32, DataOffset = 0,
        ByteLength = Tensor.ComputeByteSize(shape, type ?? DType.F32),
    };

    private static (Table Dit, Table Vae, Table Cond, Table Text) Headers()
    {
        Table dit = [], vae = [], cond = [], text = [];
        void Add(Table table, string key, TensorShape shape) => table.Add(key, TensorInfo(key, shape));
        Add(dit, "transformer.project_in.weight", new(1024, 64));
        Add(dit, "transformer.project_out.weight", new(64, 1024));
        Add(dit, "transformer.rotary_pos_emb.inv_freq", new(32));
        Add(dit, "transformer.layers.0.ff.ff.0.proj.weight", new(8192, 1024));
        Add(dit, "transformer.layers.0.cross_attn.to_kv.weight", new(2048, 1024));
        Add(dit, "transformer.layers.0.self_attn.q_norm.weight", new(128));
        Add(dit, "to_global_embed.0.weight", new(1024, 768));
        for (int i = 0; i < 16; i++) Add(dit, $"transformer.layers.{i}.self_attn.to_qkv.weight", new(3072, 1024));
        Add(cond, "conditioners.seconds_total.embedder.embedding.0.weights", new(128));
        Add(cond, "conditioners.seconds_total.embedder.embedding.1.weight", new(768, 257));
        Add(cond, "conditioners.seconds_total.embedder.embedding.1.bias", new(768));
        Add(text, "shared.weight", new(32128, 768));
        Add(text, "encoder.final_layer_norm.weight", new(768));
        Add(text, "encoder.block.11.layer.1.DenseReluDense.wi.weight", new(3072, 768));
        Add(text, "decoder.final_layer_norm.weight", new(768));
        foreach ((string key, TensorShape shape, bool _) in StableAudioHostProfile.VaeWeights(OobleckConfig.StableAudioOpen))
        {
            string named = key.Replace("decoder.layers.1.layers.1.", "decoder.block.0.conv_t1.")
                .Replace("encoder.layers.0.", "encoder.conv1.").Replace("decoder.layers.6.", "decoder.snake1.");
            Add(vae, named, shape);
        }
        return (dit, vae, cond, text);
    }

    private static StableAudioHostProfile Profile()
    {
        (Table dit, Table vae, Table cond, Table text) = Headers();
        return Assert.IsType<StableAudioHostProfile>(StableAudioHostProfile.Read(dit, vae, cond, text));
    }

    [Fact]
    public void ReleasedOobleckShapesCountBothFusedStacksAndSnakeCopiesButNoBiasCopies()
    {
        (Table dit, Table vae, Table cond, Table text) = Headers();
        Assert.Equal(365, vae.Count);
        Assert.Equal(624_450_056L, vae.Values.Sum(x => x.ByteLength));
        StableAudioHostProfile profile = Assert.IsType<StableAudioHostProfile>(StableAudioHostProfile.Read(dit, vae, cond, text));
        Assert.Equal(Retained, profile.OwnedBytes);
        Assert.Equal(new[] { dit, vae, cond, text }.Sum(table => table.Values.Sum(t => t.ByteLength)), profile.MappedBytes);
        MemoryFit fit = profile.Preview(Work, Plenty, new(), VramTier.Auto, cached: false, assumed: false);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        Assert.Equal(Retained, fit.Host!.Load!.RequiredBytes);
        Assert.Equal(Retained, fit.Host.Load.CommitBytes);
        Assert.Equal(Retained + Workspace, fit.Host.Music!.RequiredBytes);
        MemoryPhase phase = Assert.Single(fit.Estimate!.Phases);
        Assert.Equal(Retained + profile.MappedBytes, phase.WeightBytes);
        Assert.Equal(Retained + Workspace, phase.FloorBytes);
        MemoryFit resident = profile.Preview(Work, Plenty, new() { StorageOffload = "off" }, VramTier.Auto, false, false);
        Assert.Equal(Retained + profile.MappedBytes + Workspace, resident.Host!.Music!.RequiredBytes);
        Assert.Equal(Retained, resident.Host.Load!.CommitBytes);
    }

    [Fact]
    public void DifferentLayoutOrPrecisionStaysUnknown()
    {
        (Table dit, Table vae, Table cond, Table text) = Headers();
        Assert.Null(StableAudioHostProfile.Read(dit, vae, new Table(), text));
        Assert.Null(StableAudioHostProfile.Read(dit, vae, cond, new Table()));
        const string key = "transformer.project_in.weight";
        dit[key] = TensorInfo(key, new(1536, 64));
        Assert.Null(StableAudioHostProfile.Read(dit, vae, cond, text));
        dit[key] = TensorInfo(key, new(1024, 64), DType.F16);
        Assert.Null(StableAudioHostProfile.Read(dit, vae, cond, text));
        dit[key] = TensorInfo(key, new(1024, 64));
        vae.Remove("decoder.block.0.conv_t1.weight_v");
        Assert.Null(StableAudioHostProfile.Read(dit, vae, cond, text));
    }

    [Theory]
    [InlineData(1, 44100)]
    [InlineData(10, 441000)]
    [InlineData(11.5, 507150)]
    public async Task FullWindowPrecedesStereoTrimAndIgnoresGuidance(double seconds, int samples)
    {
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => Plenty };
        engine.MusicInternal.StableAudioInventoryReader = Profile;
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Duration = seconds });
        Assert.Equal("stableaudio", fit.Estimate!.FamilyId);
        Assert.Equal(MemoryFitVerdict.Unknown, fit.Verdict);
        MusicWorkspaceBudget music = fit.Host!.Music!;
        Assert.Equal(256, music.Capacity);
        Assert.Equal(1, music.Batch);
        Assert.False(music.AssumedDefaults);
        Assert.Equal(Workspace, music.WorkspaceBytes);
        Assert.Contains(samples.ToString(System.Globalization.CultureInfo.InvariantCulture), fit.Reason);
        Assert.Equal((524288L + samples) * 2 * sizeof(float), StableAudioHostProfile.Geometry(seconds).TrimBytes);
        MemoryFit defaults = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { CfgScale = 7 });
        Assert.True(defaults.Host!.Music!.AssumedDefaults);
        Assert.Equal(1, defaults.Host.Music.Batch);
        Assert.Contains("441000", defaults.Reason);
    }

    [Fact]
    public async Task CapsBelowTheMinimumFailBeforeLoadingAndLargerCapsRemainUnverified()
    {
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => Plenty };
        engine.MusicInternal.StableAudioInventoryReader = Profile;
        engine.MusicInternal.RunnerLoader = (_, _, _, _) => throw new InvalidOperationException("Unexpected load");
        MemoryPolicy memory = new() { RamLimit = "1GiB" };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Duration = 1, Memory = memory });
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        OutOfHostMemoryException refusal = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Music.GenerateAsync(Spec, Work with { Memory = memory }));
        Assert.Equal(Retained + Workspace, refusal.RequiredBytes);
        Assert.Equal(fit.Reason, refusal.Message);
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec, Work with { Memory = new() { RamLimit = "8GiB" } }));
        engine.MusicInternal.StableAudioInventoryReader = () => null;
        MemoryFit unknown = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Duration = 1 });
        Assert.Equal(MemoryFitVerdict.Unknown, unknown.Verdict);
        Assert.Null(unknown.Host);
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec, Work with { Memory = memory }));
    }

    [Fact]
    public async Task ColdAndWarmLeaseTrackRealCopiesThenOnlyTheFixedWorkspace()
    {
        HostMemoryReading machine = Plenty;
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => machine };
        StableAudioHostProfile profile = Profile();
        (long host, long commit) = MemoryReservation.PendingHost();
        int loads = 0, calls = 0;
        engine.MusicInternal.RunnerLoader = (_, context, _, _) =>
        {
            loads++;
            context.BeforeMusicLoad!(profile);
            Assert.Equal((host + Retained + Workspace, commit + Retained + Workspace), MemoryReservation.PendingHost());
            return Task.FromResult<IMusicRunner>(new MusicRunner(44100, (_, _, _, _) =>
            {
                calls++;
                Assert.Equal((host + Workspace, commit + Workspace), MemoryReservation.PendingHost());
                return MusicAudio.Stereo([0.1f, 0.2f], [0.3f, 0.4f]);
            }) { HostProfile = profile });
        };
        await engine.Music.GenerateAsync(Spec, Work);
        engine.MusicInternal.StableAudioInventoryReader = () => throw new InvalidOperationException("Unexpected reread");
        MemoryFit warm = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Duration = 10 });
        Assert.True(warm.Host!.Music!.Cached);
        Assert.Equal(Workspace, warm.Host.Music.RequiredBytes);
        Assert.Throws<OutOfHostMemoryException>(() => engine.Music.Validate(Spec, Work with { Memory = new() { RamLimit = "1GiB" } }));
        machine = Plenty with { AvailableCommitBytes = Workspace - 1 };
        await Assert.ThrowsAsync<OutOfHostMemoryException>(() => engine.Music.GenerateAsync(Spec, Work));
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
        machine = Plenty;
        await engine.Music.GenerateAsync(Spec, Work with { Duration = 10, Memory = new() { Retention = "unload" } });
        Assert.Equal(1, loads);
        Assert.Equal(2, calls);
        Assert.Equal((host, commit), MemoryReservation.PendingHost());
        Assert.False(engine.AudioRuntime.HasResidentRunners);
    }
}
