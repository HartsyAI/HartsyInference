using HartsyInference.Core.Logging;

namespace HartsyInference.Voice.Audio;

/// <summary>One pending classification per call. Only the audio thread submits and consumes decisions.</summary>
internal sealed class VoiceInterruptionWorker : IDisposable
{
    internal const int WindowSamples = 16 * VoiceAudioFrontend.FrameSamples;
    private const int Idle = 0;
    private const int Running = 1;
    private const int Complete = 2;

    private readonly Guid _sessionId = Guid.NewGuid();
    private readonly IVoiceInterruptionPolicy _policy;
    private readonly ManualResetEventSlim _audioReady;
    private readonly ManualResetEventSlim _request = new(false);
    private readonly CancellationTokenSource _ending = new();
    private readonly Thread _thread;
    private readonly int _lookahead;
    private readonly bool _fallbackOnTimeout;
    private float[] _capture;
    private float[] _pending;
    private long _boundarySpeechStart;
    private VoiceInterruptionWindow _window;
    private long _offset;
    private long _invalidBefore;
    private long _speechStart;
    private int _turn;
    private int _fill;
    private int _state;
    private bool _reset = true;
    private bool _interrupt;
    private bool _failed;
    private int _disposed;

    /// <summary>The session borrows the classifier until shutdown.</summary>
    public VoiceInterruptionWorker(IVoiceInterruptionPolicy policy, ManualResetEventSlim audioReady)
    {
        _policy = policy;
        _lookahead = policy.LookaheadSamples;
        _fallbackOnTimeout = policy.FallbackOnTimeout;
        if (_lookahead is < 0 or > VoiceAudioFrontend.FrameSamples)
        {
            throw new ArgumentOutOfRangeException(nameof(policy), "Lookahead must fit in one 20 ms microphone frame.");
        }
        int size = WindowSamples + (_lookahead == 0 ? 0 : VoiceAudioFrontend.FrameSamples);
        _capture = new float[size];
        _pending = new float[size];
        _audioReady = audioReady;
        _thread = new Thread(Run) { Name = "voice-interruption", IsBackground = true };
    }

    /// <summary>A failed classifier leaves the session on its ordinary speech detector.</summary>
    public bool Failed => Volatile.Read(ref _failed);

    /// <summary>Audio-thread state. Keep the detector active across skipped windows until inference catches up.</summary>
    internal bool UseSpeechDetector { get; private set; }

    /// <summary>Start the classifier outside the real-time loop.</summary>
    public void Start() => _thread.Start();

    /// <summary>Invalidate pending results and discard the incomplete window on a gap.</summary>
    public void Reset(long skipped)
    {
        _offset += skipped;
        _invalidBefore = _offset;
        _fill = 0;
        _reset = true;
    }

    /// <summary>Collect a raw frame and its corresponding VAD segment, without waiting for inference.</summary>
    public void Push(ReadOnlySpan<float> frame, int turn, long speechStart)
    {
        if (_turn != turn)
        {
            Reset(0);
            _turn = turn;
        }
        frame.CopyTo(_capture.AsSpan(_fill));
        _fill += frame.Length;
        _offset += frame.Length;
        // Input is delivered in whole 20 ms frames. Bind the VAD segment at the end of the
        // actual window, before the optional lookahead can introduce a different utterance.
        if (_fill == WindowSamples) _boundarySpeechStart = speechStart;
        if (_fill < WindowSamples + _lookahead)
        {
            return;
        }
        long first = _offset - _fill;
        _fill -= WindowSamples;
        if (Volatile.Read(ref _state) != Idle)
        {
            _capture.AsSpan(WindowSamples, _fill).CopyTo(_capture);
            _reset = true;
            return;
        }
        (_capture, _pending) = (_pending, _capture);
        _pending.AsSpan(WindowSamples, _fill).CopyTo(_capture);
        _window = new VoiceInterruptionWindow(_sessionId, first, turn, _reset, _pending.AsMemory(0, WindowSamples))
        {
            Lookahead = _pending.AsMemory(WindowSamples, _lookahead)
        };
        _speechStart = _boundarySpeechStart;
        _reset = false;
        Volatile.Write(ref _state, Running);
        _request.Set();
    }

    /// <summary>Consume once. A decision expires when the next full window has elapsed.</summary>
    public bool TryTake(int turn, long speechStart)
    {
        int state = Volatile.Read(ref _state);
        if (state == Idle) return false;
        bool expired = _offset - _window.FirstSample >= 2 * WindowSamples;
        if (expired && _fallbackOnTimeout) UseSpeechDetector = true;
        if (state != Complete) return false;

        bool current = !expired && turn == _window.SpeakingTurn && _window.FirstSample >= _invalidBefore;
        if (current) UseSpeechDetector = false;
        bool accepted = current && _interrupt && turn != 0 && _speechStart >= 0 && speechStart == _speechStart;
        Volatile.Write(ref _state, Idle);
        return accepted;
    }

    private void Run()
    {
        CancellationToken token = _ending.Token;
        try
        {
            while (true)
            {
                _request.Wait(token);
                _request.Reset();
                token.ThrowIfCancellationRequested();
                if (Volatile.Read(ref _state) == Running)
                {
                    _interrupt = _policy.ShouldInterrupt(_window, token);
                    Volatile.Write(ref _state, Complete);
                    _audioReady.Set();
                }
            }
        }
        catch (OperationCanceledException) when (token.IsCancellationRequested)
        {
            return;
        }
        catch (Exception error)
        {
            Logs.Error("[Voice] Interruption policy failed. Resuming the speech detector.", error);
            Volatile.Write(ref _failed, true);
            _audioReady.Set();
        }
    }

    /// <summary>Cancel the current classification before releasing its buffers.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        try
        {
            _ending.Cancel();
        }
        catch (AggregateException error)
        {
            Logs.Error("[Voice] A classifier cancellation callback failed.", error);
        }
        if (_thread.IsAlive)
        {
            _thread.Join();
        }
        _request.Dispose();
        _ending.Dispose();
    }
}
