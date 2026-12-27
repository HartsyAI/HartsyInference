using System.Buffers;
using HartsyInference.Audio.Models.FishThinker;
using HartsyInference.Audio.Streaming;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

/// <summary>Runs one spoken user turn at a time on a caller-owned Thinker session.</summary>
/// <remarks>Keep the session exclusive to this service. Each turn starts with text history and ends with a reset.
/// Use the Thinker tokenizer with the default byte-level BPE control handling and its own chat template.</remarks>
public sealed partial class FishThinkerReplyService : IDisposable
{
    private const string Placeholder = "FISH_AUDIO_INPUT";
    private readonly FishThinkerSession _session;
    private readonly ILlmTokenizer _tokenizer;
    private readonly JinjaChatTemplate _template;
    private int _active;

    public FishThinkerReplyService(FishThinkerSession session, ILlmTokenizer tokenizer, string chatTemplate)
    {
        ArgumentNullException.ThrowIfNull(session);
        ArgumentNullException.ThrowIfNull(tokenizer);
        ArgumentException.ThrowIfNullOrWhiteSpace(chatTemplate);
        if (tokenizer.SpecialId("<|audio_start|>") != FishThinkerSession.AudioStart
            || tokenizer.SpecialId("<|audio_end|>") != FishThinkerSession.AudioEnd
            || tokenizer.SpecialId("<|audio_pad|>") != FishThinkerSession.AudioPad)
        {
            throw new InvalidDataException("The tokenizer does not match the Thinker audio markers.");
        }
        _session = session;
        _tokenizer = tokenizer;
        _template = new JinjaChatTemplate(chatTemplate, hfWhitespace: true);
    }

    /// <summary>Consume consecutive non-overlapping 16 kHz mono blocks. End the sequence to start decoding.
    /// The synchronous callback receives only assistant text. The host owns tool permissions and execution.</summary>
    public FishThinkerReply Generate(IEnumerable<ReadOnlyMemory<float>> pcm, FishThinkerReplyOptions options,
        Action<string>? onText = null, CancellationToken cancellationToken = default)
        => Run(pcm, options, onText, null, cancellationToken);

    /// <summary>Speak answer sentences through a selected synthesizer, in order, on the calling thread.</summary>
    /// <remarks>Open the lease before taking the device gates. As for direct synthesis, the caller owns the lease
    /// and serializes device use. The host must discard audio already queued for playback on interruption.
    /// The last pending sentence is delivered only after a clean stop.</remarks>
    public FishThinkerReply GenerateSpoken(IEnumerable<ReadOnlyMemory<float>> pcm, FishThinkerReplyOptions options,
        ISynthesizerLease synthesizer, SpeechRequest speech, Action<AudioChunk> onAudio, Action<string>? onText = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(synthesizer);
        ArgumentNullException.ThrowIfNull(speech);
        ArgumentNullException.ThrowIfNull(onAudio);
        FishReplySpeech output = new(synthesizer, speech, onAudio, cancellationToken);
        return Run(pcm, options, Stream, output, cancellationToken);

        void Stream(string text)
        {
            onText?.Invoke(text);
            output.Push(text);
        }
    }

    private FishThinkerReply Run(IEnumerable<ReadOnlyMemory<float>> pcm, FishThinkerReplyOptions options,
        Action<string>? onText, FishReplySpeech? output, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(pcm);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(options.Sampling);
        ArgumentNullException.ThrowIfNull(options.Tools);
        ArgumentNullException.ThrowIfNull(options.History);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(options.MaxTokens);
        if (options.Sampling.HasJsonConstraint)
        {
            throw new ArgumentException("A spoken reply cannot use a JSON grammar.", nameof(options));
        }
        cancellationToken.ThrowIfCancellationRequested();
        int previous = Interlocked.CompareExchange(ref _active, 1, 0);
        ObjectDisposedException.ThrowIf(previous == Closed, this);
        if (previous != 0) throw new InvalidOperationException("A Thinker turn is already active.");
        try
        {
            if (_session.Position != 0) throw new InvalidOperationException("A spoken turn requires an empty Thinker session.");
            FishReplyDecoder decoder = new(_tokenizer, options.EnableThinking, options.Tools, onText);
            SamplerChain sampler = SamplerChain.FromOptions(options.Sampling);
            (int[] prefix, int[] suffix) = Prompt(options);
            try
            {
                _session.PrefillText(prefix, cancellationToken);
                AppendAudio(pcm, cancellationToken);
                FishThinkerReply reply = Decode(suffix, options.MaxTokens, sampler, decoder, cancellationToken);
                output?.Finish(reply);
                return reply;
            }
            finally
            {
                _session.Reset();
            }
        }
        finally
        {
            Volatile.Write(ref _active, 0);
        }
    }

    private (int[], int[]) Prompt(FishThinkerReplyOptions options)
    {
        ChatMessage[] messages = [.. options.History, new ChatMessage("user", Placeholder)];
        int[] ids = _template.Encode(_tokenizer, messages, true, options.EnableThinking, options.Tools);
        string tail = _template.TurnTailAfterUser(_tokenizer, options.EnableThinking);
        int[] suffix = _tokenizer.Encode(tail, addSpecial: true);
        int[] marker = _tokenizer.EncodeOrdinary(Placeholder);
        int prefix = ids.Length - suffix.Length - marker.Length;
        if (prefix <= 0 || marker.Length == 0 || suffix.Length == 0
            || !ids.AsSpan(prefix, marker.Length).SequenceEqual(marker) || !ids.AsSpan().EndsWith(suffix)
            || _template.ResolveParserState(_tokenizer, messages, options.EnableThinking, options.Tools).ReasoningOpen
                != options.EnableThinking)
        {
            throw new InvalidDataException("The Thinker template did not render the expected audio slot and assistant prompt.");
        }
        if (options.ToolExchange.Count == 0) return (ids[..prefix], suffix);

        // Locate the audio slot from the original user turn. Tool output may itself contain the placeholder.
        ChatMessage[] continued = [.. messages, .. options.ToolExchange];
        int[] rendered = _template.Encode(_tokenizer, continued, true, options.EnableThinking, options.Tools);
        int end = prefix + marker.Length;
        if (rendered.Length <= ids.Length || !rendered.AsSpan().StartsWith(ids.AsSpan(0, end))
            || !rendered.AsSpan().EndsWith(suffix)
            || _template.ResolveParserState(_tokenizer, continued, options.EnableThinking, options.Tools).ReasoningOpen
                != options.EnableThinking)
        {
            throw new InvalidDataException("The Thinker template did not preserve the audio slot and tool follow-up.");
        }
        return (ids[..prefix], rendered[end..]);
    }

    private void AppendAudio(IEnumerable<ReadOnlyMemory<float>> pcm, CancellationToken cancellationToken)
    {
        const int step = FishThinkerAudioEncoder.StepSamples;
        const int lookahead = FishThinkerAudioEncoder.Lookahead;
        const int window = step + lookahead;
        float[] buffer = ArrayPool<float>.Shared.Rent(window);
        try
        {
            int filled = 0;
            foreach (ReadOnlyMemory<float> chunk in pcm)
            {
                cancellationToken.ThrowIfCancellationRequested();
                ReadOnlySpan<float> remaining = chunk.Span;
                while (!remaining.IsEmpty)
                {
                    // The final block has different padding, even when it fills the whole window.
                    if (filled == window)
                    {
                        _session.AppendPcm(buffer.AsSpan(0, window), false, cancellationToken);
                        buffer.AsSpan(step, lookahead).CopyTo(buffer);
                        filled = lookahead;
                    }
                    int take = Math.Min(window - filled, remaining.Length);
                    foreach (float sample in remaining[..take])
                    {
                        if (!float.IsFinite(sample)) throw new ArgumentException("Non-finite microphone sample.", nameof(pcm));
                    }
                    remaining[..take].CopyTo(buffer.AsSpan(filled));
                    filled += take;
                    remaining = remaining[take..];
                }
            }
            cancellationToken.ThrowIfCancellationRequested();
            if (filled == 0) throw new ArgumentException("The microphone turn was empty.", nameof(pcm));
            _session.AppendPcm(buffer.AsSpan(0, filled), true, cancellationToken);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(buffer, clearArray: true);
        }
    }

    private FishThinkerReply Decode(int[] suffix, int limit, SamplerChain sampler, FishReplyDecoder decoder,
        CancellationToken cancellationToken)
    {
        List<int> generated = [];
        float[] logits = _session.ForwardText(suffix, cancellationToken);
        Span<int> next = stackalloc int[1];
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int token = sampler.Next(logits, generated);
            generated.Add(token);
            bool done = decoder.Push(token);
            cancellationToken.ThrowIfCancellationRequested();
            if (done || generated.Count == limit || _session.RemainingTokens == 0) break;
            next[0] = token;
            logits = _session.ForwardText(next, cancellationToken);
        }
        FishThinkerReply reply = decoder.Finish();
        cancellationToken.ThrowIfCancellationRequested();
        return reply;
    }
}
