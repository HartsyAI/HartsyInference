using System.Collections.Concurrent;
using HartsyInference.Audio.Models.UniversalBrain;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Services;

/// <summary>Universal Brain EEG encoding. One encoder is cached per checkpoint file; the checkpoint is
/// <c>model.safetensors</c> of <c>facebook/universal-brain-base</c>, with <c>config.json</c> beside it when present.</summary>
public sealed class SignalService : ISignalService, IDisposable
{
    private readonly InferenceEngine _engine;
    private readonly ConcurrentDictionary<string, Lazy<Loaded>> _models = new(StringComparer.OrdinalIgnoreCase);

    internal SignalService(InferenceEngine engine) => _engine = engine;

    /// <inheritdoc/>
    public Task<SignalEmbedResult> EmbedAsync(ModelSpec spec, SignalEmbedRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        UniversalBrainDevices.RequireEeg(request.Device);
        if (request.Channels.Count == 0)
        {
            throw new ArgumentException("The recording has no channels.", nameof(request));
        }
        float[]? positions = Flatten(request.Positions, request.Channels.Count);
        string file = CheckpointFile(spec);
        Loaded model = _models.GetOrAdd(file, f => new Lazy<Loaded>(() => Load(f))).Value;
        cancel.ThrowIfCancellationRequested();
        UniversalBrainOptions defaults = new();
        UniversalBrainOptions options = defaults with
        {
            WindowSeconds = request.WindowSeconds ?? defaults.WindowSeconds,
            HopSeconds = request.HopSeconds,
            Preprocess = request.Preprocess,
        };
        UniversalBrainEmbedding embedding = model.Pipeline.Embed(_engine.Backend, [.. request.Channels], request.SampleRateHz, positions, options);
        return Task.FromResult(new SignalEmbedResult
        {
            Device = UniversalBrainDevices.Eeg,
            Notice = UniversalBrainPipeline.Notice,
            Windows = embedding.Windows,
            Channels = embedding.Channels,
            Patches = embedding.Patches,
            Width = embedding.Width,
            Registers = embedding.Registers,
            SampleRateHz = embedding.SampleRateHz,
            Tokens = embedding.Tokens,
            RegisterTokens = embedding.RegisterTokens,
            WindowStartSeconds = embedding.WindowStartSeconds,
        });
    }

    /// <summary>Releases every cached encoder and the checkpoint behind it.</summary>
    public void Dispose()
    {
        foreach (Lazy<Loaded> model in _models.Values)
        {
            if (model.IsValueCreated)
            {
                model.Value.Dispose();
            }
        }
        _models.Clear();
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

    private static string CheckpointFile(ModelSpec spec)
    {
        string? path = spec.LocalPath;
        if (string.IsNullOrEmpty(path))
        {
            throw new HartsyInferenceException($"No checkpoint found for model '{spec.Requested}'. Pass model.safetensors of facebook/universal-brain-base, or its folder.");
        }
        string file = Directory.Exists(path) ? Path.Combine(path, "model.safetensors") : path;
        return File.Exists(file) ? file : throw new HartsyInferenceException($"'{file}' does not exist.");
    }

    private Loaded Load(string file)
    {
        string configFile = Path.Combine(Path.GetDirectoryName(file)!, "config.json");
        UniversalBrainConfig config = File.Exists(configFile) ? UniversalBrainConfig.FromJson(File.ReadAllText(configFile)) : UniversalBrainConfig.Base;
        CheckpointSource source = CheckpointSource.Open(file, new CheckpointOpenOptions());
        try
        {
            UniversalBrainEncoder encoder = new(config, source.Weights);
            return new Loaded(source, encoder, new UniversalBrainPipeline(encoder, config));
        }
        catch
        {
            source.Dispose();
            throw;
        }
    }

    private sealed class Loaded(CheckpointSource source, UniversalBrainEncoder encoder, UniversalBrainPipeline pipeline) : IDisposable
    {
        public UniversalBrainPipeline Pipeline { get; } = pipeline;

        public void Dispose()
        {
            encoder.Dispose();
            source.Dispose();
        }
    }
}
