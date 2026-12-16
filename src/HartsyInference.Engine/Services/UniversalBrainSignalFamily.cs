using HartsyInference.Audio.Models.UniversalBrain;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

/// <summary>Universal Brain on <see cref="SignalService"/>: the checkpoint is <c>model.safetensors</c> of <c>facebook/universal-brain-base</c>, with <c>config.json</c> beside it when present.</summary>
internal sealed class UniversalBrainSignalFamily : ISignalModelFamily
{
    /// <summary>What every result of this family carries: a research encoder, and non-commercial weights.</summary>
    internal const string Notice = "Research encoder, not a medical device and not for diagnosis. The weights are CC-BY-NC-4.0 (non-commercial).";

    /// <inheritdoc/>
    public void RequireDevice(string device) => UniversalBrainDevices.RequireEeg(device);

    /// <inheritdoc/>
    public string ResolveCheckpoint(ModelSpec spec)
    {
        string? path = spec.LocalPath;
        if (string.IsNullOrEmpty(path))
        {
            throw new HartsyInferenceException($"No checkpoint found for model '{spec.Requested}'. Pass model.safetensors of facebook/universal-brain-base, or its folder.");
        }
        string file = Directory.Exists(path) ? Path.Combine(path, "model.safetensors") : path;
        return File.Exists(file) ? file : throw new HartsyInferenceException($"'{file}' does not exist.");
    }

    /// <inheritdoc/>
    public ISignalModel Load(string checkpointFile, IBackend backend)
    {
        string configFile = Path.Combine(Path.GetDirectoryName(checkpointFile)!, "config.json");
        UniversalBrainConfig config = File.Exists(configFile) ? UniversalBrainConfig.FromJson(File.ReadAllText(configFile)) : UniversalBrainConfig.Base;
        CheckpointSource source = CheckpointSource.Open(checkpointFile, new CheckpointOpenOptions());
        UniversalBrainEncoder? encoder = null;
        try
        {
            encoder = new UniversalBrainEncoder(config, source.Weights);
            backend.PreloadWeights(encoder.EnumerateWeights());
            return new Loaded(source, encoder, new UniversalBrainPipeline(encoder, config));
        }
        catch
        {
            encoder?.Dispose();
            source.Dispose();
            throw;
        }
    }

    private sealed class Loaded(CheckpointSource source, UniversalBrainEncoder encoder, UniversalBrainPipeline pipeline) : ISignalModel
    {
        public SignalEmbedResult Embed(IBackend backend, SignalEmbedRequest request, Action<int, int>? progress, CancellationToken cancel)
        {
            float[]? positions = Flatten(request.Positions, request.Channels.Count);
            UniversalBrainOptions defaults = new();
            UniversalBrainOptions options = defaults with
            {
                WindowSeconds = request.WindowSeconds ?? defaults.WindowSeconds,
                HopSeconds = request.HopSeconds,
                Preprocess = request.Preprocess,
                MaxOutputValues = request.MaxOutputValues ?? defaults.MaxOutputValues,
            };
            UniversalBrainEmbedding embedding = pipeline.Embed(backend, [.. request.Channels], request.SampleRateHz, positions, options, progress, cancel);
            return new SignalEmbedResult
            {
                Device = UniversalBrainDevices.Eeg,
                Notice = Notice,
                Windows = embedding.Windows,
                Channels = embedding.Channels,
                Patches = embedding.Patches,
                Width = embedding.Width,
                Registers = embedding.Registers,
                SampleRateHz = embedding.SampleRateHz,
                Tokens = embedding.Tokens,
                RegisterTokens = embedding.RegisterTokens,
                WindowStartSeconds = embedding.WindowStartSeconds,
            };
        }

        public void Dispose()
        {
            encoder.Dispose();
            source.Dispose();
        }

        private static float[]? Flatten(IReadOnlyList<float[]>? positions, int channels)
        {
            if (positions is null)
            {
                return null;
            }
            if (positions.Count != channels || positions.Any(p => p is null || p.Length != 3))
            {
                throw new ArgumentException($"Positions need one [x, y, z] per channel: {channels} channels, got {positions.Count} positions.", nameof(positions));
            }
            return [.. positions.SelectMany(p => p)];
        }
    }
}
