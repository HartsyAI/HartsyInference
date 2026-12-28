using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Engine.Tests.Services;

public sealed class DeFormerWiringTests
{
    private static readonly FxSeparateRequest Request = new() { Audio = new AudioClip { Data = [1], Format = "wav" } };

    [Theory]
    [InlineData("deformer_s")]
    [InlineData("deformer_m")]
    public async Task LocalOnlyForBothEntryPoints(string id)
    {
        using InferenceEngine engine = new("cpu");
        StemSeparatorInfo model = Assert.Single(ModelCatalog.StemSeparators, item => item.Id == id);
        Assert.Equal("deformer", model.Family);
        Assert.Equal(44100, model.SampleRate);
        Assert.Equal(new[] { id + ".safetensors", id + ".pt" }, model.CheckpointFiles);
        Assert.Equal("drums,bass,vocals,piano,ac_guitar,e_guitar,wind,pitched_perc,keys,sitar,sfx,strings", string.Join(",", model.Sources));
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), model.CheckpointFiles[0]);
        ModelSpec spec = new() { Requested = "deformer:" + id, Modality = Modality.Fx, LocalPath = missing };
        Assert.Throws<FileNotFoundException>(() => engine.Fx.SeparateLocal(model, missing, [0], [0]));
        await Assert.ThrowsAsync<FileNotFoundException>(() => engine.Fx.SeparateAsync(spec, Request));
        await Assert.ThrowsAsync<FileNotFoundException>(() => engine.Fx.SeparateAsync(spec with { Requested = "deformer" }, Request));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Fx.SeparateAsync(spec, Request with { Shifts = 1 }));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Fx.SeparateAsync(spec, Request with { Segment = 1 }));
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Fx.SeparateAsync(spec, Request with { LookaheadFrames = 2 }));
        await Assert.ThrowsAsync<ArgumentOutOfRangeException>(() => engine.Fx.SeparateAsync(spec, Request with { Overlap = double.NaN }));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Fx.SeparateAsync(spec, Request, new CancellationToken(true)));
    }

    /// <summary>A renamed file with the expected size still needs to match the published digest.</summary>
    [Fact]
    public void RejectWrongContentForKnownExportSize()
    {
        using InferenceEngine engine = new("cpu");
        StemSeparatorInfo model = ModelCatalog.StemSeparators.Single(item => item.Id == "deformer_s");
        string path = Path.GetTempFileName();
        try
        {
            using (FileStream stream = File.OpenWrite(path))
            {
                stream.SetLength(184081160);
            }
            InvalidDataException error = Assert.Throws<InvalidDataException>(() => engine.Fx.SeparateLocal(model, path, [0], [0]));
            Assert.Contains("SHA-256", error.Message);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void RefuseTruncatedWeightsBeforeReadingTensors()
    {
        using InferenceEngine engine = new("cpu");
        StemSeparatorInfo model = ModelCatalog.StemSeparators.Single(item => item.Id == "deformer_s");
        string path = Path.GetTempFileName();
        try
        {
            Assert.Throws<InvalidDataException>(() => engine.Fx.SeparateLocal(model, path, [0], [0]));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
