using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>The Intent forward on a Qwen3-VL chat model: one <see cref="Qwen3VlDecodeSession"/> capturing hidden state
/// <paramref name="captureLayer"/> (Duo reads 50: the output of decoder layer 49, before the final norm, as upstream's forward hook on
/// <c>language_layers[49]</c> takes it) and the greedy token from the last position's logits over the model's (cut) vocabulary.</summary>
public sealed class Qwen3VlDuoIntentForward : IDuoIntentForward, IDisposable
{
    private readonly Qwen3VlDecodeSession _session;
    private int _disposed;

    /// <summary>A session on <paramref name="model"/> holding at most <paramref name="maxTokens"/> tokens; with <paramref name="reserveAll"/> its
    /// KV cache is allocated for all of them at once, so it never grows (a growth doubles by copy and holds both caches during the copy).</summary>
    public Qwen3VlDuoIntentForward(Qwen3VlChatModel model, int captureLayer = 50, int maxTokens = 262_144, bool reserveAll = false)
    {
        ArgumentNullException.ThrowIfNull(model);
        _session = model.OpenSession(Options(captureLayer, maxTokens) with { InitialCapacity = reserveAll ? maxTokens : Math.Min(4096, maxTokens) });
        HiddenSize = model.Decoder.Config.Text.HiddenSize;
    }

    /// <summary>A session on a bare text decoder (no vision tower: chunks carry already-encoded blocks).</summary>
    public Qwen3VlDuoIntentForward(Qwen3VlTextDecoder decoder, HartsyInference.Core.Backends.IBackend backend, int captureLayer = 50,
        int maxTokens = 262_144)
    {
        ArgumentNullException.ThrowIfNull(decoder);
        _session = new Qwen3VlDecodeSession(decoder, backend, Options(captureLayer, maxTokens));
        HiddenSize = decoder.Config.Text.HiddenSize;
    }

    private static Qwen3VlSessionOptions Options(int captureLayer, int maxTokens) =>
        new(InitialCapacity: Math.Min(4096, maxTokens), MaxTokens: maxTokens, CaptureHiddenState: captureLayer);

    /// <inheritdoc/>
    public int HiddenSize { get; }

    /// <summary>When set, sees the logits after each forward's last token (over the model's vocabulary) before the greedy pick: a diagnostic
    /// hook for reading how close a decision was (the <c>&lt;speak&gt;</c> against the <c>&lt;wait&gt;</c> logit). The array is borrowed.</summary>
    public Action<float[]>? LogitsObserver { get; set; }

    /// <inheritdoc/>
    public DuoIntentForwardResult Forward(int[] ids, IReadOnlyList<DuoIntentVisual> visuals, IReadOnlyList<int> selected)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        List<Qwen3VlVisualFeatures> blocks = [];
        foreach (DuoIntentVisual visual in visuals)
        {
            IReadOnlyList<Qwen3VlVisualFeatures> encoded = visual.Blocks
                ?? throw new ArgumentException("A real Intent forward needs each chunk's encoded vision blocks.", nameof(visuals));
            if (encoded.Count != visual.GridT)
                throw new ArgumentException($"A chunk's video holds {encoded.Count} blocks; its grid has {visual.GridT}.", nameof(visuals));
            blocks.AddRange(encoded);
        }
        int start = _session.Length;
        float[] logits = _session.ForwardLogits(ids, blocks);
        LogitsObserver?.Invoke(logits);
        float[] rows = new float[selected.Count * HiddenSize];
        for (int i = 0; i < selected.Count; i++)
        {
            _session.CapturedHiddenStates(start + selected[i], 1).CopyTo(rows, i * HiddenSize);
        }
        return new DuoIntentForwardResult(rows, ArgMax(logits));
    }

    /// <inheritdoc/>
    public Qwen3VlSessionMark Mark() => _session.Mark();

    /// <inheritdoc/>
    public void Rewind(Qwen3VlSessionMark mark) => _session.Rewind(mark);

    /// <inheritdoc/>
    public void Reset() => _session.Reset();

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _session.Dispose();
    }

    /// <summary>The first index of the largest logit (torch's <c>argmax</c> picks the first of equal maxima).</summary>
    internal static int ArgMax(ReadOnlySpan<float> logits)
    {
        int best = 0;
        for (int i = 1; i < logits.Length; i++)
        {
            if (logits[i] > logits[best]) best = i;
        }
        return best;
    }
}
