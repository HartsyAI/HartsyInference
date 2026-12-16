using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Core.Numerics;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Registry;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary><c>hartsy signal</c> through the CLI dispatch on a tiny random checkpoint: a <c>.npy</c> recording in, token and register <c>.npy</c> files out.</summary>
[Trait("Category", "Unit")]
public sealed class SignalCliTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-signal-cli-").FullName;

    public SignalCliTests() => TinyUniversalBrainCheckpoint.Write(Path.Combine(_folder, "model"));

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private string Npy(string name, float[] values, params int[] shape)
    {
        string path = Path.Combine(_folder, name);
        File.WriteAllBytes(path, NpyFile.Float32(values, shape));
        return path;
    }

    private static float[] Sine(int channels, int samples) =>
        [.. Enumerable.Range(0, channels * samples).Select(i => (float)Math.Sin((i % samples) * 0.03 * ((i / samples) + 1)))];

    private async Task<GeneratedArtifact> RunAsync(string recording, Action<ParamState>? configure = null, string device = "eeg")
    {
        using InferenceEngine engine = new("cpu");
        ParamState parameters = new(Modality.Signal);
        parameters.Put("sample-rate", "200");
        parameters.Put("device", device);
        parameters.Put("preprocess", "false");
        parameters.Put("window", "2");
        configure?.Invoke(parameters);
        ModelSpec spec = new() { Requested = "universal-brain-base", Modality = Modality.Signal, Catalog = ModelCatalog.Find("universal-brain-base"), LocalPath = Path.Combine(_folder, "model") };
        return await GenerationDispatch.RunAsync(engine, spec, recording, parameters, _folder, quiet: true, CancellationToken.None);
    }

    [Fact]
    public async Task ARecording_GivesATokensNpyAndARegistersNpyBeside()
    {
        string positions = Npy("positions.npy", [0.01f, 0.02f, -0.01f, -0.02f, 0.03f, 0.0f], 2, 3);
        GeneratedArtifact artifact = await RunAsync(Npy("eeg.npy", Sine(2, 800), 2, 800), p => p.Put("positions", positions));

        Assert.Equal("npy", artifact.Extension);
        double[] tokens = NpyFile.ReadFloat64(artifact.FileBytes!, out int[] shape);
        Assert.Equal([2, 2, 4, 12], shape);
        Assert.Equal(2 * 2 * 4 * 12, tokens.Length);
        (string suffix, byte[] bytes) = Assert.Single(artifact.Companions);
        Assert.Equal("registers.npy", suffix);
        NpyFile.ReadFloat64(bytes, out int[] registerShape);
        Assert.Equal([2, 2, 12], registerShape);
        Assert.Contains("not a medical device", artifact.Text);

        string written = ArtifactWriter.Write(artifact, _folder, "eeg", force: false)!;
        Assert.True(File.Exists(written));
        Assert.True(File.Exists(Path.ChangeExtension(written, null) + ".registers.npy"));
    }

    [Fact]
    public async Task WhatCannotBeEncoded_IsRefusedWithAReason()
    {
        string recording = Npy("eeg.npy", Sine(2, 800), 2, 800);
        await Assert.ThrowsAsync<NotSupportedException>(() => RunAsync(recording, device: "meg"));
        await Assert.ThrowsAsync<FileNotFoundException>(() => RunAsync(Path.Combine(_folder, "missing.npy")));
        ArgumentException flat = await Assert.ThrowsAsync<ArgumentException>(() => RunAsync(Npy("flat.npy", Sine(1, 800), 800)));
        Assert.Contains("channels x samples", flat.Message);
        ArgumentException positions = await Assert.ThrowsAsync<ArgumentException>(() =>
            RunAsync(recording, p => p.Put("positions", Npy("short.npy", [0f, 0f, 0f], 1, 3))));
        Assert.Contains("2 x 3", positions.Message);
    }
}
