using HartsyInference.Audio.Models.Music;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Tests.PlacementChecks;
using ShapeTable = System.Collections.Generic.Dictionary<string,
    (HartsyInference.Core.Tensors.DType Type, HartsyInference.Core.Tensors.TensorShape Shape)>;

namespace HartsyInference.Engine.Tests.MemoryAdmission;

[Collection(GlobalLogSink.Name)]
public sealed class AudioGenAdmissionTests
{
    private static readonly ModelSpec Spec = new() { Requested = "audiogen:medium", Modality = Modality.Music };
    private static readonly MusicRequest Work = new() { Prompt = "rain", Duration = 1, CfgScale = 1 };
    private static readonly HostMemoryReading Plenty = new(8L << 30, 4L << 30, 4L << 30);
    private const long Kv = 2L * sizeof(float) * 48 * 1536 * 53;
    private const long Ffn = 6144L * 1536 * sizeof(float);

    private static (ShapeTable Decoder, ShapeTable Codec, ShapeTable Text) Headers()
    {
        ShapeTable decoder = new()
        {
            ["emb.0.weight"] = (DType.F16, new(2049, 1536)),
            ["out_norm.weight"] = (DType.F32, new(1536)),
            ["transformer.layers.47.self_attn.in_proj_weight"] = (DType.F16, new(4608, 1536)),
            ["transformer.layers.0.cross_attention.in_proj_weight"] = (DType.F32, new(4608, 1536)),
            ["transformer.layers.0.linear1.weight"] = (DType.F16, new(6144, 1536)),
            ["condition_provider.conditioners.description.output_proj.weight"] = (DType.F16, new(1536, 1024)),
        };
        ShapeTable text = new()
        {
            ["encoder.final_layer_norm.weight"] = (DType.F32, new(1024)),
            ["shared.weight"] = (DType.F16, new(128, 1024)),
            ["decoder.block.0.layer.0.SelfAttention.q.weight"] = (DType.F16, new(1024, 1024)),
        };
        ShapeTable codec = new();
        foreach (string root in new[] { "encoder.model.", "decoder.model." })
        {
            codec[root + "0.conv.conv.weight"] = (DType.F32, new(1, 1, 1));
            codec[root + "15.conv.conv.weight"] = (DType.F32, new(1, 1, 1));
            foreach (int index in new[] { 3, 6, 9, 12 })
            {
                bool encoder = root == "encoder.model.";
                string conv = root + index + (encoder ? ".conv.conv" : ".convtr.convtr");
                codec[conv + ".weight_g"] = (DType.F16, new(2, 1, 1));
                codec[conv + ".weight_v"] = (DType.F16, new(2, 1, 3));
                string block = root + (encoder ? index - 2 : index + 1);
                codec[block + ".block.1.conv.conv.weight"] = (DType.F32, new(1, 1, 1));
                codec[block + ".block.3.conv.conv.weight"] = (DType.F32, new(1, 1, 1));
            }
        }
        return (decoder, codec, text);
    }

    private static MusicGenHostProfile Profile()
    {
        (ShapeTable decoder, ShapeTable codec, ShapeTable text) = Headers();
        return Assert.IsType<MusicGenHostProfile>(AudioGenInventory.Measure(decoder, codec, text));
    }

    [Fact]
    public void EagerCopiesIncludeRetainedSourcesSplitAttentionCastsAndFusions()
    {
        (ShapeTable decoder, ShapeTable codec, ShapeTable text) = Headers();
        MusicGenHostProfile profile = Profile();
        long source = decoder.Values.Concat(codec.Values).Concat(text.Values).Sum(w => Tensor.ComputeByteSize(w.Shape, w.Type));
        long split = 4608L * 1536 * (sizeof(ushort) + sizeof(float));
        long casts = sizeof(float) * (2049L * 1536 + 128L * 1024 + 8 * (2 + 6));
        Assert.Equal(0, profile.MappedBytes);
        Assert.Equal(source + split + casts, profile.MaterializedBytes);
        Assert.Equal(8L * 6 * sizeof(float), profile.FusedBytes);
        Assert.Equal(Ffn, profile.DecoderCastBytes);
        Assert.Equal(Kv + Ffn, profile.Plan(Work).Admission.WorkspaceBytes);
        Assert.Equal(2 * Kv + Ffn, profile.Plan(Work with { CfgScale = 3 }).Admission.WorkspaceBytes);
        decoder["transformer.layers.0.linear1.weight"] = (DType.F32, new(6144, 1536));
        Assert.Equal(Kv, AudioGenInventory.Measure(decoder, codec, text)!.Plan(Work).Admission.WorkspaceBytes);
        decoder["transformer.layers.47.linear2.weight"] = (DType.BF16, new(1536, 6144));
        Assert.Equal(Kv + Ffn, AudioGenInventory.Measure(decoder, codec, text)!.Plan(Work).Admission.WorkspaceBytes);
        decoder["transformer.layers.47.self_attn.in_proj_weight"] = (DType.F16, new(1536, 1536));
        Assert.Null(AudioGenInventory.Measure(decoder, codec, text));
        Assert.Null(AudioGenInventory.Measure(Headers().Decoder, codec, []));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PrivateConversionsFollowRunnerOwnershipEvenAfterPartialFailure(bool fail)
    {
        using Tensor source = new(new TensorShape(6, 2), DType.F16);
        using Tensor norm = new(new TensorShape(2), DType.F16);
        using Tensor matrix = new(new TensorShape(2, 2), DType.F16);
        source.AsSpan<Half>().Fill((Half)2);
        norm.AsSpan<Half>().Fill((Half)3);
        Dictionary<string, Tensor> decoder = new()
        {
            ["transformer.layers.0.self_attn.in_proj_weight"] = source,
            ["out_norm.weight"] = norm,
            ["transformer.layers.0.linear1.weight"] = matrix,
        };
        List<IDisposable> released = [];
        LoadScope.Freed.Value = released.Add;
        try
        {
            using LoadScope owner = new();
            if (fail)
            {
                decoder.Add("transformer.layers.0.cross_attention.in_proj_weight", matrix);
                Assert.Throws<InvalidDataException>(() => AudioGenInventory.PrepareDecoder(decoder, owner));
            }
            else
            {
                Dictionary<string, Tensor> weights = AudioGenInventory.PrepareDecoder(decoder, owner);
                Assert.Same(matrix, weights["model.decoder.layers.0.fc1.weight"]);
                Assert.Equal((Half)2, weights["model.decoder.layers.0.self_attn.k_proj.weight"].AsReadOnlySpan<Half>()[0]);
                Assert.Equal(3f, weights["model.decoder.layer_norm.weight"].AsReadOnlySpan<float>()[0]);
                Dictionary<string, Tensor> tower = AudioGenInventory.PrepareTower(new()
                {
                    ["shared.weight"] = norm,
                    ["encoder.block.0.layer.0.SelfAttention.q.weight"] = matrix,
                }, owner, text: true);
                Assert.Same(matrix, tower["encoder.block.0.layer.0.SelfAttention.q.weight"]);
                Assert.Equal(DType.F32, tower["shared.weight"].DType);
            }
        }
        finally
        {
            LoadScope.Freed.Value = null;
        }
        Assert.Equal(fail ? 4 : 5, released.Count);
        Assert.DoesNotContain(source, released);
        Assert.DoesNotContain(norm, released);
        Assert.DoesNotContain(matrix, released);
        Assert.Equal((Half)2, source.AsReadOnlySpan<Half>()[0]);
    }

    [Fact]
    public async Task HeaderPreviewAndColdRefusalAgreeBeforeAcquiringWeights()
    {
        MusicGenHostProfile profile = Profile();
        long total = profile.OwnedBytes + Kv + Ffn;
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => Plenty };
        engine.MusicInternal.AudioGenInventoryReader = () => profile;
        engine.MusicInternal.MusicGenInventoryReader = () => throw new InvalidOperationException("Wrong checkpoint");
        engine.MusicInternal.RunnerLoader = (_, _, _, _) => throw new InvalidOperationException("Unexpected load");
        MemoryPolicy cap = new() { RamLimit = (total - 1).ToString(System.Globalization.CultureInfo.InvariantCulture) };
        MemoryFit fit = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Duration = 1, CfgScale = 1, Memory = cap });
        Assert.Equal(MemoryFitVerdict.Infeasible, fit.Verdict);
        Assert.Equal("audiogen", fit.Estimate!.FamilyId);
        MemoryPhase phase = Assert.Single(fit.Estimate.Phases);
        Assert.False(phase.Streamable);
        Assert.Equal(phase.ResidentBytes, phase.FloorBytes);
        Assert.Equal(total, fit.Host!.Music!.RequiredBytes);
        OutOfHostMemoryException error = await Assert.ThrowsAsync<OutOfHostMemoryException>(() =>
            engine.Music.GenerateAsync(Spec, Work with { Memory = cap }));
        Assert.Equal(total, error.RequiredBytes);
        Assert.Equal(fit.Reason, error.Message);
        Assert.Throws<NotSupportedException>(() => engine.Music.Validate(Spec, Work with { Memory = new() { RamLimit = "2GiB" } }));
    }

    [Fact]
    public async Task WarmUsesTheLoadedInventoryAndChargesOnlyIncrementalWorkspace()
    {
        using InferenceEngine engine = new("cpu") { HostMemoryProbe = () => Plenty };
        MusicGenHostProfile profile = Profile();
        (long ram, long commit) = MemoryReservation.PendingHost();
        int runs = 0;
        engine.MusicInternal.RunnerLoader = (_, context, _, _) =>
        {
            context.BeforeMusicGenLoad!(profile);
            long cold = profile.OwnedBytes + Kv + Ffn;
            Assert.Equal((ram + cold, commit + cold), MemoryReservation.PendingHost());
            return Task.FromResult<IMusicRunner>(new MusicRunner(MusicGenConfig.AudioGen.CodecSampleRate, (_, _, _, _) =>
            {
                long workspace = ++runs * Kv + Ffn;
                Assert.Equal((ram + workspace, commit + workspace), MemoryReservation.PendingHost());
                return MusicAudio.Mono([0.25f, -0.25f]);
            }) { MusicGenInventory = profile });
        };
        await engine.Music.GenerateAsync(Spec, Work);
        engine.MusicInternal.AudioGenInventoryReader = () => throw new InvalidOperationException("Reread");
        MemoryFit preview = await engine.MemoryEstimation.AssessAsync(Spec, new(1, 1) { Duration = 1, CfgScale = 3 });
        Assert.True(preview.Host!.Music!.Cached);
        Assert.Equal(MemoryFitVerdict.Unknown, preview.Verdict);
        Assert.Equal(2 * Kv + Ffn, preview.Host.Music.RequiredBytes);
        await engine.Music.GenerateAsync(Spec, Work with { CfgScale = 3, Memory = new() { Retention = "unload" } });
        Assert.Equal(2, runs);
        Assert.False(engine.AudioRuntime.HasResidentRunners);
        Assert.Equal((ram, commit), MemoryReservation.PendingHost());
    }
}
