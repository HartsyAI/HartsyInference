using HartsyInference.Audio.Models.Demucs;
using HartsyInference.Audio.Pipelines;
using HartsyInference.Core.Backends;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests;

public sealed class StemSeparatorTests
{
    [Theory]
    [InlineData("htdemucs", "drums,bass,other,vocals")]
    [InlineData("htdemucs_6s", "drums,bass,other,vocals,guitar,piano")]
    public void DiscoveryUsesTheDecoderOrderWithoutWeights(string id, string names)
    {
        StemSeparatorInfo model = Assert.Single(ModelCatalog.StemSeparators, item => item.Id == id);
        Assert.Equal("demucs", model.Family);
        Assert.Equal(44100, model.SampleRate);
        Assert.Equal(names.Split(','), model.Sources);
        Assert.Equal(new[] { id + ".th", id + ".safetensors" }, model.CheckpointFiles);
        Assert.DoesNotContain(ModelCatalog.StemSeparators, item => item.Id == "htdemucs_ft");
    }

    [Theory]
    [InlineData(0)]
    [InlineData(2)]
    public void CancellationReachesThePipelineBeforeTheFirstInference(int shifts)
    {
        using IBackend backend = BackendFactory.Create("cpu");
        using DemucsPipeline pipeline = new(HtDemucsConfig.Htdemucs);
        CancellationToken cancelled = new(true);
        OperationCanceledException error = Assert.Throws<OperationCanceledException>(() =>
            pipeline.Separate(backend, [0], [0], shifts, null, null, 0, cancelled));
        Assert.Equal(cancelled, error.CancellationToken);
    }

    [Fact]
    public void MissingLocalFileNeverFallsBackToAnOfficialDownload()
    {
        using InferenceEngine engine = new("cpu");
        StemSeparatorInfo model = ModelCatalog.StemSeparators.First(item => item.Id == "htdemucs");
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"), model.CheckpointFiles[0]);
        FileNotFoundException error = Assert.Throws<FileNotFoundException>(() => engine.Fx.SeparateLocal(model, missing, [0], [0]));
        Assert.Equal(missing, error.FileName);
        Assert.Throws<ArgumentException>(() => engine.Fx.SeparateLocal(model, missing, [0], [0, 0]));
        Assert.Throws<ArgumentException>(() => engine.Fx.SeparateLocal(model, missing, [], []));
        Assert.Throws<OperationCanceledException>(() => engine.Fx.SeparateLocal(model, missing, [0], [0], new CancellationToken(true)));
    }
}
