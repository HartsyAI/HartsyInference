using HartsyInference.Audio.Models.Codecs.SpectroStream;
using HartsyInference.Audio.Sampling;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.MagentaRt;

/// <summary>A Magenta RT 3 text-to-music stream (upstream <c>MagentaRTSystemA2AMlxfn.generate</c> with the input audio masked):
/// each 40 ms frame reads one conditioning snapshot, runs the depthformer with the sampler and the forced codes, and decodes
/// the frame's codes with the SpectroStream decoder into interleaved stereo at 48 kHz.</summary>
/// <remarks>
/// <list type="bullet">
/// <item>Style, role, guidance and sampling may change from any thread at any time. A frame reads them once, when it starts,
/// so a change made while frame k runs takes effect from frame k + 1.</item>
/// <item><see cref="Generate"/> and <see cref="Prefill"/> run on one thread at a time.</item>
/// <item>The session borrows the model and the decoder, which must outlive it; it owns its windows and decode state.</item>
/// <item>The decoder withholds one frame for its lookahead, so the first frame's audio is silent and each frame's audio is the
/// previous frame's codes, as upstream's graph streams it.</item>
/// </list></remarks>
public sealed class MagentaRtSession : IDisposable
{
    private readonly IBackend _backend;
    private readonly MagentaDepthformer _model;
    private readonly SpectroStreamDecoder _decoder;
    private readonly MagentaDepthformerSession _state;
    private readonly SpectroStreamDecoderStream _stream;
    private readonly List<Tensor>? _pins;
    private readonly CodebookSampler _sampler;
    private readonly Func<int, Tensor, int> _pick;
    private readonly int[] _silence;
    private readonly int[] _codes;
    private readonly int[] _forcedCodes;
    private readonly float[] _discard;
    private readonly int _forcedSilenceFrames;
    private readonly object _streamLock = new();
    private readonly object _controlLock = new();
    private Control _control;
    private Control? _frameControl;
    private bool _forcing;
    private bool _faulted;
    private int _disposed;

    /// <summary>Starts a stream on <paramref name="backend"/> with <paramref name="model"/> and <paramref name="decoder"/>, which
    /// must read at least the model's codebooks and codes.</summary>
    public MagentaRtSession(IBackend backend, MagentaDepthformer model, SpectroStreamDecoder decoder,
        MagentaRtSessionOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(decoder);
        options ??= new MagentaRtSessionOptions();
        MagentaDepthformerConfig config = model.Config;
        MagentaRtConditioning.Validate(config);
        if (decoder.Config.CodebookSize < config.CodebookSize || decoder.Config.RvqTruncation < config.Codebooks)
            throw new ArgumentException($"The model writes {config.Codebooks} codebooks of {config.CodebookSize}; the decoder reads "
                + $"{decoder.Config.RvqTruncation} of {decoder.Config.CodebookSize}.", nameof(decoder));
        ArgumentOutOfRangeException.ThrowIfNegative(options.ForcedSilenceFrames, nameof(options));
        IReadOnlyList<int> silence = options.SilentCodes ?? MagentaDepthformerConfig.SilentCodes;
        if (silence.Count < config.Codebooks || silence.Take(config.Codebooks).Any(c => (uint)c >= (uint)config.CodebookSize))
            throw new ArgumentException($"The silent codes need {config.Codebooks} codes in [0, {config.CodebookSize}).",
                nameof(options));
        _backend = backend;
        _model = model;
        _decoder = decoder;
        _silence = silence.Take(config.Codebooks).ToArray();
        _codes = new int[config.Codebooks];
        _forcedCodes = new int[config.Codebooks];
        _discard = new float[FrameSamples * Channels];
        _forcedSilenceFrames = options.ForcedSilenceFrames;
        _sampler = new CodebookSampler(options.Seed);
        _pick = PickCode;
        _control = Control.Create(config, options.Style, options.StyleLevels, options.Role, options.Guidance, options.Temperature,
            options.TopK);
        _state = model.CreateSession();
        try
        {
            _stream = decoder.CreateStream(backend);
            if (backend.Device.IsGpu)
            {
                _pins = [];
                PinWindows(_pins);
            }
        }
        catch
        {
            ReleaseState();
            throw;
        }
    }

    /// <summary>Sample rate of the output, in Hz.</summary>
    public int SampleRate => _decoder.Config.SampleRate;

    /// <summary>Audio channels of the output, interleaved.</summary>
    public int Channels => _decoder.Config.AudioChannels;

    /// <summary>Samples per channel in one frame.</summary>
    public int FrameSamples => _decoder.Config.SamplesPerFrame;

    /// <summary>Codebooks per frame.</summary>
    public int Codebooks => _model.Config.Codebooks;

    /// <summary>Frames generated so far; prefill frames are not counted.</summary>
    public long FramesGenerated { get; private set; }

    /// <summary>Called with a frame's index and input ids once it has read its conditioning, before it runs; the ids must not be
    /// changed. A test hook.</summary>
    internal Action<long, int[]>? FrameStarted { get; set; }

    /// <summary>The depthformer stream, for tests.</summary>
    internal MagentaDepthformerSession State => _state;

    /// <summary>The input ids the next frame reads, as a copy.</summary>
    public int[] NextInputIds() => (int[])Volatile.Read(ref _control).InputIds.Clone();

    /// <summary>Sets the style tokens (MusicCoCa, one per level; null masks the style) and, when given, the leading levels kept.</summary>
    public void SetStyle(IReadOnlyList<int>? tokens, int? keptLevels = null)
    {
        int[]? copy = tokens?.ToArray();
        Update(c => Control.Create(_model.Config, copy, keptLevels ?? c.StyleLevels, c.Role, c.Guidance, c.Temperature, c.TopK));
    }

    /// <summary>Sets the role id (see <see cref="MagentaRtConditioning.RoleNames"/>), or null to mask it.</summary>
    public void SetRole(int? role) =>
        Update(c => Control.Create(_model.Config, c.Style, c.StyleLevels, role, c.Guidance, c.Temperature, c.TopK));

    /// <summary>Sets the guidance scales.</summary>
    public void SetGuidance(MagentaRtGuidance guidance) =>
        Update(c => Control.Create(_model.Config, c.Style, c.StyleLevels, c.Role, guidance, c.Temperature, c.TopK));

    /// <summary>Sets the sampling temperature (zero is greedy) and the codes kept before each draw.</summary>
    public void SetSampling(float temperature, int topK) =>
        Update(c => Control.Create(_model.Config, c.Style, c.StyleLevels, c.Role, c.Guidance, temperature, topK));

    /// <summary>Generates <paramref name="frames"/> frames into <paramref name="audio"/>, <c>frames · FrameSamples · Channels</c>
    /// interleaved samples, and their codes (codebook-relative, frame-major) into <paramref name="codes"/> when it is not empty.</summary>
    public void Generate(int frames, Span<float> audio, Span<int> codes = default)
    {
        lock (_streamLock) GenerateFrames(frames, audio, codes);
    }

    private void GenerateFrames(int frames, Span<float> audio, Span<int> codes)
    {
        CheckStream();
        ArgumentOutOfRangeException.ThrowIfNegative(frames);
        int perFrame = FrameSamples * Channels;
        if (audio.Length < (long)frames * perFrame)
            throw new ArgumentException($"{frames} frames need {(long)frames * perFrame} samples; the span holds {audio.Length}.",
                nameof(audio));
        if (!codes.IsEmpty && codes.Length < (long)frames * Codebooks)
            throw new ArgumentException($"{frames} frames have {(long)frames * Codebooks} codes; the span holds {codes.Length}.",
                nameof(codes));
        try
        {
            for (int f = 0; f < frames; f++)
            {
                Control control = Volatile.Read(ref _control);
                if (FrameStarted is { } started)
                {
                    started(FramesGenerated, control.InputIds);
                    ThrowIfDisposed();
                }
                _forcing = FramesGenerated < _forcedSilenceFrames;
                if (_forcing) _silence.CopyTo(_forcedCodes, 0);
                Step(control, control.InputIds, audio.Slice(f * perFrame, perFrame));
                if (!codes.IsEmpty) _codes.CopyTo(codes.Slice(f * Codebooks, Codebooks));
                FramesGenerated++;
            }
            if (frames > 0) RefreshPins();
        }
        catch
        {
            _faulted = true;
            throw;
        }
    }

    /// <summary>Seeds the stream with known frames before generation (upstream's <c>prefill_state_from_tokens</c>):
    /// <paramref name="codes"/> (codebook-relative, frame-major) are teacher-forced through the model and the decoder with the
    /// style masked, all but the last, which becomes the next frame's previous frame. Their audio is dropped.</summary>
    public void Prefill(ReadOnlySpan<int> codes)
    {
        lock (_streamLock) PrefillFrames(codes);
    }

    private void PrefillFrames(ReadOnlySpan<int> codes)
    {
        CheckStream();
        if (FramesGenerated != 0)
            throw new InvalidOperationException("Prefill comes before the first generated frame.");
        int codebooks = Codebooks;
        if (codes.IsEmpty || codes.Length % codebooks != 0)
            throw new ArgumentException($"Prefill takes whole frames of {codebooks} codes; got {codes.Length}.", nameof(codes));
        int size = _model.Config.CodebookSize;
        foreach (int code in codes)
        {
            if ((uint)code >= (uint)size)
                throw new ArgumentOutOfRangeException(nameof(codes), code, $"A codebook has {size} codes.");
        }
        Control control = Volatile.Read(ref _control);
        int[] masked = new int[_model.Config.InputChannels];
        MagentaRtConditioning.Build(_model.Config, null, 0, control.Role, control.Guidance, masked);
        int frames = codes.Length / codebooks;
        try
        {
            _forcing = true;
            for (int s = 0; s < frames - 1; s++)
            {
                ReadOnlySpan<int> frame = codes.Slice(s * codebooks, codebooks);
                _state.PreviousFrame = Absolute(frame);
                frame.CopyTo(_forcedCodes);
                Step(control, masked, _discard);
            }
            _state.PreviousFrame = Absolute(codes.Slice((frames - 1) * codebooks, codebooks));
            if (frames > 1) RefreshPins();
        }
        catch
        {
            _faulted = true;
            throw;
        }
    }

    /// <summary>Prefills <paramref name="frames"/> frames of the silent codes (upstream's <c>prefill_silence</c>, 550 frames by
    /// default there).</summary>
    public void PrefillSilence(int frames)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(frames, 1);
        int[] codes = new int[frames * Codebooks];
        for (int f = 0; f < frames; f++) _silence.CopyTo(codes, f * Codebooks);
        Prefill(codes);
    }

    /// <summary>Frees the session's windows and decode state; the model and the decoder stay.</summary>
    public void Dispose()
    {
        lock (_streamLock)
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
            ReleaseState();
        }
    }

    // A different request can free unpinned activations between calls on this stream.
    private void PinWindows(List<Tensor> pins)
    {
        PinRing(_state.Encoder);
        PinRing(_state.Temporal);
        PinRing(_state.Cross);
        PinRing(_state.Depth);
        foreach (Tensor? history in _stream.Histories)
            if (history is not null) Pin(history);
        foreach (Tensor? tail in _stream.Tails)
            if (tail is not null) Pin(tail);

        void PinRing(RingKvCache cache)
        {
            for (int layer = 0; layer < cache.Layers; layer++)
            {
                Pin(cache.KeyBuffer(layer));
                Pin(cache.ValueBuffer(layer));
            }
        }

        void Pin(Tensor tensor)
        {
            pins.Add(tensor);
            _backend.PinActivation(tensor);
        }
    }

    // Paging to host clears a pin. Protect the next device writes before yielding the gate.
    private void RefreshPins()
    {
        if (_pins is null) return;
        foreach (Tensor tensor in _pins) _backend.PinActivation(tensor);
    }

    private void ReleaseState()
    {
        if (_pins is not null)
        {
            Exception? failure = null;
            foreach (Tensor tensor in _pins)
            {
                try { _backend.UnpinActivation(tensor); }
                catch (Exception error) { failure ??= error; }
            }
            if (failure is not null)
                Logs.Warning($"[LiveMusic] Session pin cleanup failed ({failure.GetType().Name}).");
        }
        try { _stream?.Dispose(); }
        finally { _state.Dispose(); }
    }

    private void Step(Control control, int[] inputIds, Span<float> audio)
    {
        _frameControl = control;
        int[] frame = _model.Step(_backend, _state, inputIds, _pick);
        MagentaDepthformerConfig config = _model.Config;
        for (int q = 0; q < frame.Length; q++) _codes[q] = frame[q] - config.CodebookStart(q);
        _decoder.Decode(_backend, _stream, _codes, _codes.Length, audio);
    }

    private int PickCode(int codebook, Tensor logits)
    {
        Control control = _frameControl!;
        return _sampler.Pick(logits.AsReadOnlySpan<float>(), control.Temperature, control.TopK,
            _forcing ? _forcedCodes[codebook] : CodebookSampler.UseSample);
    }

    private int[] Absolute(ReadOnlySpan<int> codes)
    {
        int[] ids = new int[codes.Length];
        for (int q = 0; q < ids.Length; q++) ids[q] = _model.Config.CodebookStart(q) + codes[q];
        return ids;
    }

    private void Update(Func<Control, Control> change)
    {
        ThrowIfDisposed();
        lock (_controlLock)
        {
            Volatile.Write(ref _control, change(_control));
        }
    }

    // A failed step can leave different windows at different positions. Only a new stream can resume safely.
    private void CheckStream()
    {
        ThrowIfDisposed();
        if (_faulted)
            throw new InvalidOperationException("A frame failed during live music generation. Dispose this session and open a new one.");
    }

    private void ThrowIfDisposed() => ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

    /// <summary>Check the same conditioning and sampling controls before a service acquires weights.</summary>
    internal static void ValidateControls(MagentaDepthformerConfig config, MagentaRtSessionOptions options) =>
        _ = Control.Create(config, options.Style, options.StyleLevels, options.Role, options.Guidance, options.Temperature, options.TopK);

    /// <summary>One immutable conditioning and sampling snapshot; a frame reads exactly one.</summary>
    private sealed record Control(int[] InputIds, IReadOnlyList<int>? Style, int StyleLevels, int? Role,
        MagentaRtGuidance Guidance, float Temperature, int TopK)
    {
        public static Control Create(MagentaDepthformerConfig config, IReadOnlyList<int>? style, int styleLevels, int? role,
            MagentaRtGuidance guidance, float temperature, int topK)
        {
            if (!(temperature >= 0f) || float.IsInfinity(temperature))
                throw new ArgumentOutOfRangeException(nameof(temperature), temperature, "The temperature is finite and not negative.");
            ArgumentOutOfRangeException.ThrowIfLessThan(topK, 1);
            int[] ids = new int[config.InputChannels];
            MagentaRtConditioning.Build(config, style, styleLevels, role, guidance, ids);
            return new Control(ids, style is null ? null : style.ToArray(), styleLevels, role, guidance, temperature, topK);
        }
    }
}
