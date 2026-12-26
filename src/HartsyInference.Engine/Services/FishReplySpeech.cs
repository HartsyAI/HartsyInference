using HartsyInference.Audio.Frontends;
using HartsyInference.Audio.Streaming;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Speaks complete answer sentences on the turn's device thread, with no pending playback queue.</summary>
internal sealed class FishReplySpeech(ISynthesizerLease synthesizer, SpeechRequest request, Action<AudioChunk> onAudio,
    CancellationToken cancellationToken)
{
    private readonly StreamingSentenceSplitter _splitter = new();
    private long _offset;

    public void Push(string delta)
    {
        cancellationToken.ThrowIfCancellationRequested();
        foreach (string sentence in _splitter.Push(delta)) Speak(sentence);
    }

    public void Finish(FishThinkerReply reply)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!reply.Malformed && !reply.TruncatedCall && !reply.ReachedTokenLimit && _splitter.Flush() is string sentence)
        {
            Speak(sentence);
        }
    }

    private void Speak(string sentence)
    {
        cancellationToken.ThrowIfCancellationRequested();
        string text = SpokenTextNormalizer.ToSpeakable(sentence);
        if (!text.Any(char.IsLetterOrDigit)) return;
        float[] samples = synthesizer.Synthesize(text, request, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        if (samples.Length == 0) return;
        onAudio(new AudioChunk(samples, synthesizer.SampleRate, 1, _offset));
        cancellationToken.ThrowIfCancellationRequested();
        _offset += samples.Length;
    }
}
