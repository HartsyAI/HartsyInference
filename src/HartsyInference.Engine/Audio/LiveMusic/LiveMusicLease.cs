using HartsyInference.Core.Backends;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Audio.LiveMusic;

/// <summary><see cref="ILiveMusicSession"/> over a pinned runner: frames run under the lease's call lock and the device gate, so an
/// engine release waits for the call in flight and other services run between calls. Style and sampling changes do not take the call
/// lock, so they land while a long call runs; they only need the lease open.</summary>
internal sealed class LiveMusicLease : AudioRunnerLease, ILiveMusicSession
{
    private readonly ILiveMusicSession _inner;
    // Never stale: a backend change revokes the lease before the engine drops this backend.
    private readonly IBackend _backend;
    private readonly Func<HostMemoryReading> _probe;
    private LiveMusicFrameWindow _firstFrame;

    internal LiveMusicLease(AudioRuntime runtime, string key, ILiveMusicSession inner, IBackend backend,
        LiveMusicFrameWindow firstFrame = default)
        : base(runtime, runtime.LiveMusic, key)
    {
        _inner = inner;
        _backend = backend;
        _probe = runtime.AdmissionProbe ?? HostMemoryReading.Read;
        _firstFrame = firstFrame;
    }

    /// <inheritdoc/>
    public int SampleRate => _inner.SampleRate;

    /// <inheritdoc/>
    public int Channels => _inner.Channels;

    /// <inheritdoc/>
    public int FrameSamples => _inner.FrameSamples;

    /// <inheritdoc/>
    public long FramesGenerated => _inner.FramesGenerated;

    /// <inheritdoc/>
    public IReadOnlyList<int> SetStyle(string prompt)
    {
        ThrowIfClosed();
        return _inner.SetStyle(prompt);
    }

    /// <inheritdoc/>
    public void SetStyleTokens(IReadOnlyList<int>? tokens)
    {
        ThrowIfClosed();
        _inner.SetStyleTokens(tokens);
    }

    /// <inheritdoc/>
    public void SetSampling(float temperature, int topK)
    {
        ThrowIfClosed();
        _inner.SetSampling(temperature, topK);
    }

    /// <inheritdoc/>
    public void Generate(int frames, Span<float> audio)
    {
        ThrowIfClosed();
        using (BeginCall())
        {
            ThrowIfClosed();
            using IDisposable gate = DeviceGate.Acquire(_backend, Closing);
            if (_firstFrame == default || frames <= 0 || (long)FrameSamples * Channels > audio.Length / frames)
            {
                // Preserve validation and zero-frame behavior without allocating a window.
                _inner.Generate(frames, audio);
                return;
            }

            int samples = FrameSamples * Channels;
            using (_firstFrame.Reserve(_probe, _backend.DeviceKey, () => LiveMusicDeviceWindow.Free(_backend), Closing))
            {
                // Once execution starts the rings are materialized or the stream is faulted. Never replay a partial step.
                _firstFrame = default;
                _inner.Generate(1, audio[..samples]);
            }
            if (frames > 1)
            {
                ThrowIfClosed();
                _inner.Generate(frames - 1, audio[samples..]);
            }
        }
    }

    /// <summary>Closes the stream before the pin is released; runs on Dispose and on revocation.</summary>
    protected override void OnClosed() => _inner.Dispose();
}
