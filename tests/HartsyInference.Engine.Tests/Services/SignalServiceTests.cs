using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests.Shared;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Universal Brain through <c>SignalService</c> on a tiny random checkpoint written to disk, and the catalog row and modality wiring around it.</summary>
[Trait("Category", "Unit")]
public sealed class SignalServiceTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-signal-").FullName;

    public SignalServiceTests() => TinyUniversalBrainCheckpoint.Write(_folder);

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private ModelSpec Spec(string? path = null) => new()
    {
        Requested = "universal-brain-base", Modality = Modality.Signal, Catalog = ModelCatalog.Find("universal-brain-base"), LocalPath = path ?? _folder,
    };

    private static SignalEmbedRequest Recording(int channels = 2, int samples = 800, string device = "eeg", bool positions = false) => new()
    {
        Device = device,
        SampleRateHz = 200,
        Preprocess = false,
        WindowSeconds = 2,
        Channels = [.. Enumerable.Range(0, channels).Select(c => Enumerable.Range(0, samples).Select(s => Math.Sin(s * 0.03 * (c + 1))).ToArray())],
        Positions = positions ? [.. Enumerable.Range(0, channels).Select(c => new[] { 0.01f * (c + 1), 0.02f, -0.01f })] : null,
    };

    [Fact]
    public async Task Embed_GivesTokensPerWindowChannelAndPatch_AndTheSameAnswerTwice()
    {
        using InferenceEngine engine = new("cpu");
        SignalEmbedResult first = await engine.Signals.EmbedAsync(Spec(), Recording(positions: true));
        SignalEmbedResult second = await engine.Signals.EmbedAsync(Spec(), Recording(positions: true));

        Assert.Equal(2, first.Windows);
        Assert.Equal(2, first.Channels);
        Assert.Equal(4, first.Patches);
        Assert.Equal(12, first.Width);
        Assert.Equal(2, first.Registers);
        Assert.Equal(2 * 2 * 4 * 12, first.Tokens.Length);
        Assert.Equal(2 * 2 * 12, first.RegisterTokens.Length);
        Assert.Equal([0.0, 2.0], first.WindowStartSeconds);
        Assert.Equal(first.Tokens, second.Tokens);
        Assert.Contains(first.Tokens, v => v != 0f);
        Assert.Contains("not a medical device", SignalEmbedResult.Notice);
    }

    [Fact]
    public async Task Embed_TakesTheCheckpointFileAsWellAsItsFolder()
    {
        using InferenceEngine engine = new("cpu");
        SignalEmbedResult viaFolder = await engine.Signals.EmbedAsync(Spec(), Recording());
        SignalEmbedResult viaFile = await engine.Signals.EmbedAsync(Spec(Path.Combine(_folder, "model.safetensors")), Recording());

        Assert.Equal(viaFolder.Tokens, viaFile.Tokens);
    }

    [Theory]
    [InlineData("meg")]
    [InlineData("ieeg")]
    [InlineData("fmri")]
    [InlineData("fnirs")]
    public async Task Embed_RefusesOtherDevicesByName_BeforeAnyLoad(string device)
    {
        using InferenceEngine engine = new("cpu");
        NotSupportedException ex = await Assert.ThrowsAsync<NotSupportedException>(() => engine.Signals.EmbedAsync(Spec(Path.Combine(_folder, "absent")), Recording(device: device)));
        Assert.Contains(device, ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task Embed_NamesWhatIsWrongWithTheInput()
    {
        using InferenceEngine engine = new("cpu");
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Signals.EmbedAsync(Spec(), Recording() with { Channels = [] }));
        ArgumentException positions = await Assert.ThrowsAsync<ArgumentException>(() => engine.Signals.EmbedAsync(Spec(), Recording() with { Positions = [[0f, 0f, 0f]] }));
        Assert.Contains("one [x, y, z] per channel", positions.Message);
        await Assert.ThrowsAsync<Core.Exceptions.HartsyInferenceException>(() => engine.Signals.EmbedAsync(Spec(Path.Combine(_folder, "absent")), Recording()));
    }

    [Fact]
    public void TheCatalogRow_IsPinned_AndSaysItIsNonCommercialResearch()
    {
        CatalogEntry row = ModelCatalog.Find("universal-brain-base")!;

        Assert.Equal(Modality.Signal, row.Modality);
        Assert.True(row.CliDrivable);
        Assert.Contains("CC-BY-NC-4.0", row.DisplayName);
        Assert.Contains("not a medical device", row.DisplayName);
        Assert.All(row.Assets, a =>
        {
            Assert.Equal("dacd78fe5461a94a094c3fbba84858eff74de3a7", a.Revision);
            Assert.Equal(64, a.Sha256!.Length);
            Assert.Equal("Signal/universal-brain-base", a.TargetSubdir);
        });
        Assert.Equal(["config.json", "model.safetensors"], row.Assets.Select(a => a.RepoPath).Order());
    }

    [Fact]
    public void TheSignalModality_HasACliNameAndAModelsFolder()
    {
        Assert.Equal("signal", Modalities.ToCliName(Modality.Signal));
        Assert.True(Modalities.TryParse("signal", out Modality parsed));
        Assert.Equal(Modality.Signal, parsed);
        Assert.True(Modalities.TryParse("eeg", out parsed));
        Assert.Equal(Modality.Signal, parsed);
        Assert.Contains(Modality.Signal, Modalities.All);
    }
}
