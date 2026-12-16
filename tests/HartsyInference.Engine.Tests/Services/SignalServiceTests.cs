using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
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
        Assert.Contains("not a medical device", first.Notice);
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
    public async Task Embed_ReportsEveryWindow_AndStopsWhenCancelled()
    {
        using InferenceEngine engine = new("cpu");
        List<(int Step, int Total)> ticks = [];
        await engine.Signals.EmbedAsync(Spec(), Recording(), new Progress(p => ticks.Add((p.Step, p.TotalSteps))));
        Assert.Equal([(1, 2), (2, 2)], ticks);

        using CancellationTokenSource cancel = new();
        cancel.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => engine.Signals.EmbedAsync(Spec(), Recording(), null, cancel.Token));
        // Cancelled between windows: the first window finishes, the token is seen before the second.
        using CancellationTokenSource between = new();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            engine.Signals.EmbedAsync(Spec(), Recording(), new Progress(_ => between.Cancel()), between.Token));
    }

    [Fact]
    public async Task Embed_RefusesAHopThatIsNotPositive_AndAResultTooBigToBuild()
    {
        using InferenceEngine engine = new("cpu");
        foreach (double hop in new[] { 0.0, -1.0, double.NaN, double.PositiveInfinity })
        {
            await Assert.ThrowsAsync<ArgumentException>(() => engine.Signals.EmbedAsync(Spec(), Recording() with { HopSeconds = hop }));
        }
        await Assert.ThrowsAsync<ArgumentException>(() => engine.Signals.EmbedAsync(Spec(), Recording() with { WindowSeconds = double.NaN }));
        // A hop of 5 ms (one sample) over 120,000 samples is some 120,000 windows of 64 channels; even at this checkpoint's small width that is
        // more than the output limit, so it is refused before anything is allocated.
        SignalEmbedRequest huge = Recording(channels: 64, samples: 120_000) with { HopSeconds = 0.005 };
        ArgumentException tooBig = await Assert.ThrowsAsync<ArgumentException>(() => engine.Signals.EmbedAsync(Spec(), huge));
        Assert.Contains("limit", tooBig.Message);

        // a caller that can carry less (the HTTP route) sets its own limit, and it is checked before the run
        ArgumentException callerLimit = await Assert.ThrowsAsync<ArgumentException>(
            () => engine.Signals.EmbedAsync(Spec(), Recording(channels: 2, samples: 800) with { MaxOutputValues = 100 }));
        Assert.Contains("limit of 100", callerLimit.Message.Replace("the limit is ", "limit of "));
        // a rate no recorder has is refused by arithmetic, not after designing a kernel of tens of millions of taps
        ArgumentException fast = await Assert.ThrowsAsync<ArgumentException>(
            () => engine.Signals.EmbedAsync(Spec(), Recording() with { SampleRateHz = 1e7, Preprocess = true }));
        Assert.Contains("at most", fast.Message);
    }

    [Fact]
    public async Task Embed_RetriesALoadThatFailedBefore_AndNamesAConfigOfAnotherModel()
    {
        using InferenceEngine engine = new("cpu");
        string good = Path.Combine(_folder, "model.safetensors");
        byte[] bytes = File.ReadAllBytes(good);
        File.WriteAllBytes(good, bytes[..100]);   // a file still being copied
        await Assert.ThrowsAnyAsync<Exception>(() => engine.Signals.EmbedAsync(Spec(), Recording()));
        File.WriteAllBytes(good, bytes);
        SignalEmbedResult result = await engine.Signals.EmbedAsync(Spec(), Recording());
        Assert.Equal(2, result.Windows);

        string other = Directory.CreateTempSubdirectory("hartsy-signal-other-").FullName;
        try
        {
            File.Copy(good, Path.Combine(other, "model.safetensors"));
            File.WriteAllText(Path.Combine(other, "config.json"), "{\"architectures\": [\"SomethingElse\"]}");
            InvalidDataException wrong = await Assert.ThrowsAsync<InvalidDataException>(() => engine.Signals.EmbedAsync(Spec(other), Recording()));
            Assert.Contains("config.json", wrong.Message);
        }
        finally
        {
            Directory.Delete(other, recursive: true);
        }
    }

    [Fact]
    public async Task Embed_RefusesANonFiniteSampleWithItsChannelAndIndex()
    {
        using InferenceEngine engine = new("cpu");
        SignalEmbedRequest request = Recording(positions: true) with { Preprocess = true, SampleRateHz = 256 };
        request.Channels[1][700] = double.NaN;
        ArgumentException ex = await Assert.ThrowsAsync<ArgumentException>(() => engine.Signals.EmbedAsync(Spec(), request));
        Assert.Contains("Channel 1", ex.Message);
        Assert.Contains("700", ex.Message);
    }

    private sealed class Progress(Action<StepPreview> onReport) : IProgress<StepPreview>
    {
        public void Report(StepPreview value) => onReport(value);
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
