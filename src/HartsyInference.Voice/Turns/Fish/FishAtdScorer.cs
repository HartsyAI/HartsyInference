using System.Text.Json;
using HartsyInference.Audio.Models.FishAtd;
using HartsyInference.Audio.Models.QwenOmni;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;

namespace HartsyInference.Voice.Turns.Fish;

/// <summary>One Realtime1-Mini ATD stream. Owns the encoder and recurrent language state for one voice session.</summary>
public sealed class FishAtdScorer : IVoiceInterruptionPolicy, IDisposable
{
    private const int Slots = 8;
    private const int Preroll = 4;
    private const int AudioPad = 248076;
    private const int TurnSlot = 252237;
    private const int Playing = 252235;
    private const int Idle = 252236;
    private const int Step = FishAtdMelStream.StepSamples;
    private const int Overlap = FishAtdMelStream.Lookahead;
    private static readonly int[] TurnIds = [252230, 252221, 252231, 252232, 252227, 252233, 252234, 252229];

    private readonly IBackend _backend;
    private readonly FishAtdAudioEncoder _audio;
    private readonly Qwen35Model _language;
    private readonly FishAtdMelStream _mel = new();
    private readonly FishInterruptionPolicy _policy;
    private readonly Tensor _head;
    private readonly float[] _pcm = new float[Step + Overlap];
    private readonly int[] _ids = [TurnSlot, 248070, AudioPad, AudioPad, AudioPad, AudioPad, 248071, Idle];
    private readonly float[]?[] _silence = new float[Preroll - 1][];
    private bool _started;
    private int _disposed;

    /// <summary>Take ownership of the two towers. ATD ties its output head to the input embedding table.</summary>
    internal FishAtdScorer(IBackend backend, FishAtdAudioEncoder audio, Qwen35Model language)
    {
        _backend = backend;
        _audio = audio;
        _language = language;
        _policy = new FishInterruptionPolicy(Score);
        _head = new Tensor(new TensorShape(TurnIds.Length, language.DModel), DType.F32);
        try
        {
            language.EmbedLookup(_head, TurnIds);
        }
        catch
        {
            _head.Dispose();
            throw;
        }
    }

    /// <summary>Build the scorer from the released Realtime1-Mini ATD configuration and tensor dictionary.</summary>
    /// <remarks>Reserve a backend for this classifier. The backend and borrowed checkpoint tensors must outlive it.
    /// Pass the scorer to one voice session and dispose it after the session ends.</remarks>
    public static FishAtdScorer FromHuggingFace(IBackend backend, string configJson, IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(weights);
        using JsonDocument config = JsonDocument.Parse(configJson);
        JsonElement root = config.RootElement;
        if (!root.TryGetProperty("model_type", out JsonElement family) || family.GetString() != "fish_atd")
        {
            throw new InvalidDataException("Expected the Realtime1-Mini ATD configuration.");
        }
        Qwen35HfConfig text = Qwen35HfConfig.FromTextConfig(root.GetProperty("text_config"));
        JsonElement turn = root.GetProperty("turn_detection");
        JsonElement state = turn.GetProperty("state_token_ids");
        if (text.HiddenSize != 2560 || text.NumLayers != 32 || !text.TieWordEmbeddings || text.VocabSize != 252288
            || !turn.GetProperty("turn_token_ids").EnumerateArray().Select(id => id.GetInt32()).SequenceEqual(TurnIds)
            || turn.GetProperty("audio_pad_token_id").GetInt32() != AudioPad
            || turn.GetProperty("audio_start_token_id").GetInt32() != 248070
            || turn.GetProperty("audio_end_token_id").GetInt32() != 248071
            || turn.GetProperty("turn_slot_token_id").GetInt32() != TurnSlot
            || state.GetProperty("playing").GetInt32() != Playing || state.GetProperty("idle").GetInt32() != Idle)
        {
            throw new InvalidDataException("Unsupported ATD language dimensions or turn token layout.");
        }

        FishAtdAudioEncoder audio = new();
        Qwen35Model? language = null;
        try
        {
            audio.LoadWeights(weights, DType.BF16);
            // Start with ten seconds of rows. The Qwen trunk grows the cache on demand up to
            // decoder rollover instead of committing a full ten-minute conversation at startup.
            language = Qwen35Model.FromHuggingFace(weights, text, maxSequenceLength: 32 * Slots);
            return new FishAtdScorer(backend, audio, language);
        }
        catch
        {
            language?.Dispose();
            audio.Dispose();
            throw;
        }
    }

    /// <inheritdoc/>
    public int LookaheadSamples => Overlap;

    /// <inheritdoc/>
    public bool FallbackOnTimeout => true;

    /// <inheritdoc/>
    public bool ShouldInterrupt(VoiceInterruptionWindow window, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!_started && !window.Reset) window = window with { Reset = true };
        return _policy.ShouldInterrupt(window, cancellationToken);
    }

    /// <summary>Run both prefill and streaming kernels on silence before attaching this scorer to a call.</summary>
    /// <remarks>Optional. Use the same backend as the call. This operation cannot run concurrently with scoring.</remarks>
    public void WarmUp(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_started) throw new InvalidOperationException("Warm up the classifier before the first window.");
        float[] silence = new float[Step + Overlap];
        VoiceInterruptionWindow window = new(Guid.Empty, 0, 0, true, silence.AsMemory(0, Step))
        {
            Lookahead = silence.AsMemory(Step)
        };
        Span<float> logits = stackalloc float[TurnIds.Length];
        try
        {
            Score(window, null, logits, cancellationToken);
            Score(window with { Reset = false, FirstSample = Step }, null, logits, cancellationToken);
        }
        finally
        {
            // Even a cancelled warm-up must leave the first real window on a fresh stream.
            _started = false;
        }
    }

    /// <summary>Advance one 320 ms window. The previous step has already consumed its first 240 samples.</summary>
    internal void Score(VoiceInterruptionWindow window, FishTurnToken? resetPrefix, Span<float> logits, CancellationToken token)
    {
        if (window.Samples.Length != Step || window.Lookahead.Length != Overlap || logits.Length != TurnIds.Length)
        {
            throw new ArgumentException("ATD requires 5120 samples, 240 lookahead samples and eight logits.");
        }
        token.ThrowIfCancellationRequested();
        bool reset = window.Reset || !_started;
        int count = reset ? (Preroll + 1) * Slots : Slots;
        int width = _language.DModel;
        using Tensor rows = new(new TensorShape(1, count, width), DType.F32);
        if (reset)
        {
            _language.ResetState();
            _mel.Reset();
            Array.Clear(_pcm);
            for (int i = 0; i < Preroll; i++)
            {
                bool silent = i < Preroll - 1;
                // The last preroll FFT includes real audio. Only the first three
                // windows are independent of the caller. Advance the mel clock even on a hit.
                if (!silent) window.Samples.Span[..Overlap].CopyTo(_pcm.AsSpan(Step - Overlap));
                ReadOnlySpan<float> history = _mel.Append(_pcm.AsSpan(0, _mel.RequiredSamples));
                Span<float> group = rows.AsSpan<float>().Slice(i * Slots * width, Slots * width);
                if (silent && _silence[i] is { } cached)
                {
                    cached.CopyTo(group);
                }
                else
                {
                    Encode(group, history, i == 0 ? TurnIds[0] : TurnSlot, false, token);
                    if (silent) _silence[i] = group.ToArray();
                }
            }
            resetPrefix = null;
        }
        if (resetPrefix.HasValue) _language.ResetState();
        window.Samples.Span[Overlap..].CopyTo(_pcm);
        window.Lookahead.Span.CopyTo(_pcm.AsSpan(Step - Overlap));
        int prefix = resetPrefix is FishTurnToken background ? TurnIds[(int)background] : TurnSlot;
        Encode(rows.AsSpan<float>()[^(width * Slots)..], _mel.Append(_pcm.AsSpan(0, Step), resetPrefix.HasValue),
            prefix, window.SpeakingTurn != 0, token);

        // Causal attention lets the whole reset run through the language model in one prefill.
        using Tensor hidden = _language.ForwardEmbedsHidden(_backend, rows, count);
        using Tensor last = new(new TensorShape(1, 1, width), DType.F32);
        _backend.GatherRows(last, hidden, [count - 1]);
        using Tensor scores = new(new TensorShape(1, 1, TurnIds.Length), DType.F32);
        _backend.Linear(scores, last, _head, null);
        _backend.Sync();
        scores.AsReadOnlySpan<float>().CopyTo(logits);
        _started = true;
    }

    private void Encode(Span<float> group, ReadOnlySpan<float> history, int prefix, bool playing, CancellationToken token)
    {
        token.ThrowIfCancellationRequested();
        using Tensor encoded = _audio.Encode(_backend, history);
        _backend.Sync();
        token.ThrowIfCancellationRequested();
        _ids[0] = prefix;
        _ids[^1] = playing ? Playing : Idle;
        int width = _language.DModel;
        using Tensor rows = new(new TensorShape(1, Slots, width), DType.F32);
        _language.EmbedLookup(rows, _ids);
        rows.AsReadOnlySpan<float>().CopyTo(group);
        QwenOmniProcessor.SpliceAudioRows(_ids, AudioPad, group, encoded.AsReadOnlySpan<float>(), width);
    }

    /// <summary>Release both towers and the selected output rows.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _head.Dispose();
        _language.Dispose();
        _audio.Dispose();
    }
}
