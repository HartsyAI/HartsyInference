using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Models.MagentaRt;
using HartsyInference.Audio.Models.MusicCoca;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary>A loaded Magenta RT 3: the depthformer and the SpectroStream decoder on the stream's backend, and MusicCoCa's text path on the
/// CPU, loaded at the first text style. Text becomes style tokens as upstream's <c>embed_style(text)</c> does it: through the mapper with
/// seed 0, then quantized.</summary>
/// <remarks>MusicCoCa stays on the CPU: it runs once per style change, not per frame, and its 0.6 GB would not fit beside the F32 model
/// on a 12 GB card.</remarks>
internal sealed class MagentaRtLiveMusicRunner : ILiveMusicRunner
{
    /// <summary>Upstream's default mapper seed.</summary>
    private const int MapperSeed = 0;

    private readonly MagentaDepthformer _model;
    private readonly SpectroStreamDecoder _decoder;
    private readonly string? _musicCocaDirectory;
    private readonly MagentaRtSessionOptions? _baseline;
    private readonly object _styleLock = new();
    private CpuBackend? _textBackend;
    private MusicCocaTextModel? _text;
    private IBackend? _backend;
    private Tensor[]? _weights;
    private bool _disposed;

    /// <summary>Takes ownership of <paramref name="model"/> and <paramref name="decoder"/>. Without <paramref name="musicCocaDirectory"/>
    /// text styles are refused and only style tokens are taken. <paramref name="baseline"/> holds what a request does not set (upstream's
    /// defaults when null); the style levels kept are capped at the model's.</summary>
    internal MagentaRtLiveMusicRunner(MagentaDepthformer model, SpectroStreamDecoder decoder, string? musicCocaDirectory,
        MagentaRtSessionOptions? baseline = null)
    {
        _model = model;
        _decoder = decoder;
        _musicCocaDirectory = musicCocaDirectory;
        _baseline = baseline;
    }

    /// <summary>A backend can retain a prefix even when the upload fails. Register the full set
    /// before the first upload so rollback also works beside another pinned audio runner.</summary>
    internal void Preload(IBackend backend, LiveMusicDeviceWindow? device)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_backend is not null) throw new InvalidOperationException("Magenta weights have already been preloaded.");
        _weights = [.. _model.EnumerateWeights(), .. _decoder.EnumerateWeights()];
        _backend = backend;
        backend.PreloadWeights(device?.Preload(_weights) ?? _weights);
    }

    /// <inheritdoc/>
    public ILiveMusicSession Open(IBackend backend, LiveMusicRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        IReadOnlyList<int>? style = request.StyleTokens
            ?? (string.IsNullOrWhiteSpace(request.Prompt) ? null : StyleTokens(request.Prompt));
        MagentaRtSessionOptions options = Options(_model.Config, _baseline, request, style);
        lock (_styleLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return new MagentaRtLiveMusicSession(this, new MagentaRtSession(backend, _model, _decoder, options));
        }
    }

    internal static MagentaRtSessionOptions Options(MagentaDepthformerConfig config, MagentaRtSessionOptions? defaults,
        LiveMusicRequest request, IReadOnlyList<int>? style)
    {
        defaults ??= new MagentaRtSessionOptions();
        return defaults with
        {
            Seed = request.Seed,
            Temperature = request.Temperature ?? defaults.Temperature,
            TopK = request.TopK ?? defaults.TopK,
            Style = style,
            StyleLevels = Math.Min(defaults.StyleLevels, config.StyleLevels),
            Guidance = request.StyleGuidance is float g ? defaults.Guidance with { Style = g } : defaults.Guidance,
        };
    }

    /// <summary>The style tokens of <paramref name="prompt"/>.</summary>
    internal int[] StyleTokens(string prompt)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(prompt);
        lock (_styleLock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_musicCocaDirectory is null)
            {
                throw new NotSupportedException("This model has no MusicCoCa files, so it takes style tokens, not text.");
            }
            _textBackend ??= new CpuBackend();
            _text ??= new MusicCocaTextModel(_musicCocaDirectory);
            float[] embedding = _text.Embed(_textBackend, prompt, MapperSeed);
            return _text.Tokenize(_textBackend, embedding);
        }
    }

    /// <summary>Frees the model, the decoder and MusicCoCa; waits for a style in progress.</summary>
    public void Dispose()
    {
        lock (_styleLock)
        {
            if (_disposed)
            {
                return;
            }
            _disposed = true;
            if (_backend is not null && _weights is not null)
            {
                try { _backend.FreeWeights(_weights); }
                catch (Exception error) { Logs.Warning($"[LiveMusic] Weight cleanup failed ({error.GetType().Name})."); }
                _backend = null;
                _weights = null;
            }
            _text?.Dispose();
            _textBackend?.Dispose();
            _decoder.Dispose();
            _model.Dispose();
        }
    }
}
