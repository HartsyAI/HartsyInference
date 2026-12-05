using HartsyInference.Audio.Models.Wake;
using HartsyInference.Engine.Services;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>Where a live Duo conversation's spoken turns begin and end.</summary>
public enum DuoLiveTurnMode
{
    /// <summary>The server finds them: <see cref="SileroVadStream"/>'s endpointing (hysteresis, minimum speech, minimum silence, padding) over an
    /// <see cref="EnergyVadModel"/> loudness score. A turn ends after the configured silence.</summary>
    Vad,

    /// <summary>The client marks them: every sample since the previous mark is one turn, ended by <see cref="DuoLiveTurnSegmenter.EndTurn"/>.</summary>
    Client,
}

/// <summary>One spoken turn cut from the microphone stream: its first sample on the stream and its 16 kHz mono audio.</summary>
public sealed record DuoLiveSpeech(long StartSample, float[] Pcm);

/// <summary>Cuts a live 16 kHz mono microphone stream into spoken turns (<see cref="DuoLiveTurnMode"/>). It keeps only the audio a turn can still
/// claim: an open turn, and outside speech a few windows for the onset padding. A turn is cut so that, padding included, it is never longer than
/// <see cref="DuoUserTurn.MaxSeconds"/> (the longest turn a conversation takes); speech that goes on opens the next turn. Not thread-safe: one
/// thread pushes.</summary>
public sealed class DuoLiveTurnSegmenter
{
    private const int Rate = IDuoUserSpeechTranscriber.SampleRate;
    private const int SpeechPadMs = 100;
    private static readonly long MaxTurnSamples = (long)(DuoUserTurn.MaxSeconds * Rate);

    private readonly DuoLiveTurnMode _mode;
    private readonly SileroVadStream? _vad;
    private readonly float[] _window;
    private int _windowFill;
    private readonly List<float> _audio = [];

    /// <summary>The stream sample <c>_audio[0]</c> is.</summary>
    private long _audioStart;

    /// <param name="mode">Who ends a turn.</param>
    /// <param name="silenceMs">In <see cref="DuoLiveTurnMode.Vad"/>, the silence that ends a turn.</param>
    public DuoLiveTurnSegmenter(DuoLiveTurnMode mode, int silenceMs = 600)
    {
        _mode = mode;
        EnergyVadModel model = new();
        _window = new float[model.WindowSamples];
        if (mode == DuoLiveTurnMode.Vad)
        {
            _vad = new SileroVadStream(model, minSpeechMs: 250, minSilenceMs: silenceMs, speechPadMs: SpeechPadMs);
        }
    }

    /// <summary>Samples pushed so far.</summary>
    public long ReceivedSamples { get; private set; }

    /// <summary>True while a turn is open: the VAD hears speech, or (client mode) audio arrived since the last mark.</summary>
    public bool InTurn => _mode == DuoLiveTurnMode.Client ? _audio.Count > 0 : _vad!.InSpeech;

    /// <summary>Adds microphone audio; returns the turns it closed (in VAD mode, or a turn cut at the length limit).</summary>
    public IReadOnlyList<DuoLiveSpeech> Push(ReadOnlySpan<float> pcm)
    {
        List<DuoLiveSpeech> closed = [];
        if (_mode == DuoLiveTurnMode.Client)
        {
            foreach (float v in pcm)
            {
                _audio.Add(v);
                ReceivedSamples++;
                if (_audio.Count >= MaxTurnSamples)
                {
                    closed.Add(Take(_audioStart, _audioStart + _audio.Count));
                }
            }
            return closed;
        }
        while (!pcm.IsEmpty)
        {
            int take = Math.Min(pcm.Length, _window.Length - _windowFill);
            pcm[..take].CopyTo(_window.AsSpan(_windowFill));
            foreach (float v in pcm[..take])
            {
                _audio.Add(v);
            }
            ReceivedSamples += take;
            _windowFill += take;
            pcm = pcm[take..];
            if (_windowFill < _window.Length)
            {
                break;
            }
            _windowFill = 0;
            // The energy model ignores the backend.
            if (_vad!.Push(null!, _window, out SileroVadSegment segment))
            {
                closed.Add(Take(segment.StartSample, segment.EndSample));
            }
            else if (_vad.InSpeech && _vad.ConsumedSamples - _vad.SpeechStartSample > MaxTurnSamples - _window.Length
                && _vad.Flush(out SileroVadSegment cut))
            {
                // Cut before the next window could take the turn past the limit: the padded start sits inside an earlier window, so the
                // turn so far is measured from it, not from a window edge.
                closed.Add(Take(cut.StartSample, cut.EndSample));
            }
            if (!_vad.InSpeech)
            {
                // Outside speech only the onset padding can still be claimed by the next turn.
                Trim(ReceivedSamples - (_window.Length * 2) - (SpeechPadMs * Rate / 1000));
            }
        }
        return closed;
    }

    /// <summary>Ends the open turn now (the client's mark, or the end of the stream in VAD mode); null when no turn is open.</summary>
    public DuoLiveSpeech? EndTurn()
    {
        if (_mode == DuoLiveTurnMode.Client)
        {
            return _audio.Count == 0 ? null : Take(_audioStart, _audioStart + _audio.Count);
        }
        return _vad!.Flush(out SileroVadSegment segment) ? Take(segment.StartSample, segment.EndSample) : null;
    }

    /// <summary>The kept audio from stream sample <paramref name="start"/> to <paramref name="end"/>, clamped to what is kept; drops everything
    /// before <paramref name="end"/>.</summary>
    private DuoLiveSpeech Take(long start, long end)
    {
        long from = Math.Max(start, _audioStart), to = Math.Min(Math.Min(end, _audioStart + _audio.Count), from + MaxTurnSamples);
        float[] pcm = to > from ? _audio.GetRange((int)(from - _audioStart), (int)(to - from)).ToArray() : [];
        Trim(Math.Max(to, _audioStart));
        return new DuoLiveSpeech(from, pcm);
    }

    /// <summary>Drops the kept audio before stream sample <paramref name="sample"/>.</summary>
    private void Trim(long sample)
    {
        int drop = (int)Math.Clamp(sample - _audioStart, 0, _audio.Count);
        if (drop > 0)
        {
            _audio.RemoveRange(0, drop);
            _audioStart += drop;
        }
    }
}
