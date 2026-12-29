using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>A <c>qwen4exp</c> GGUF's Qwen4 trunk behind <see cref="ISsmModel"/>, so the shared SSM pipeline drives it like the other GGUF text models.</summary>
/// <remarks>Cached decode: the sequence's per-layer state is carried between calls, so <see cref="ForwardLastLogits"/> runs only the new
/// ids. <see cref="ResetState"/> clears the state. The trunk runs on the CPU and CUDA backends; any other backend is refused before the weights are read.</remarks>
public sealed class Qwen4SsmModel : ISsmModel, ISsmPrefixReuse
{
    private readonly Qwen4Model _model;
    private Qwen4DecodeState _state;
    private bool _disposed;

    private Qwen4SsmModel(Qwen4Model model, GgufMetadata metadata)
    {
        _model = model;
        _state = model.NewState();
        _stateContext = model.ReservedContextTokens;
        Metadata = metadata;
    }

    /// <inheritdoc />
    public int VocabSize => _model.Config.VocabSize;

    /// <inheritdoc/>
    public int ContextWindow => _model.MaxSequenceTokens;

    /// <inheritdoc/>
    public int DeclaredContext => _model.ContextLimit;

    /// <inheritdoc />
    public GgufMetadata Metadata { get; }

    /// <summary>The trunk, for the engine's expert-offload attach (<see cref="Qwen4Model.AttachExpertOffload"/>).</summary>
    public Qwen4Model Trunk => _model;

    /// <summary>Loads the trunk from the <c>qwen4exp</c> GGUF at <paramref name="path"/> onto <paramref name="backend"/>. The config comes from the file's metadata;
    /// <paramref name="vocabSize"/> defaults to the embedded tokenizer's token count.</summary>
    /// <exception cref="InvalidDataException">The file has no embedded tokenizer and no <paramref name="vocabSize"/> is given, or a key the reader needs is missing.</exception>
    /// <exception cref="NotSupportedException">The backend has no Qwen4 path (CPU and CUDA have one), or a packed matrix reaches the CPU backend.</exception>
    internal static Qwen4SsmModel Load(string path, IBackend backend, int? vocabSize = null) => Load(path, backend, new Qwen4LoadOptions(), vocabSize);

    /// <summary>As <see cref="Load(string, IBackend, int?)"/> with <paramref name="options"/>: a single stage whose weights can stay resident
    /// (and preloaded, with routed experts grouped per projection) on <paramref name="backend"/>, refused before any upload when they do not fit.</summary>
    /// <exception cref="NotSupportedException">The stage's weights exceed its device budget (see <see cref="Qwen4LoadOptions.ResidentWeights"/>).</exception>
    internal static Qwen4SsmModel Load(string path, IBackend backend, Qwen4LoadOptions options, int? vocabSize = null)
    {
        ArgumentNullException.ThrowIfNull(backend);
        return Open(path, layers => LlmPlacement.Single(backend, layers), options, vocabSize);
    }

    /// <summary>Loads the GGUF across the stages of <paramref name="placement"/>: each stage's layers run on its backend, and the last stage runs
    /// lm_head. A split needs <see cref="Qwen4LoadOptions.ResidentWeights"/>; a stage flagged in
    /// <see cref="Qwen4LoadOptions.OffloadedStages"/> keeps only its non-expert weights resident.</summary>
    internal static Qwen4SsmModel Load(string path, LlmPlacement placement, Qwen4LoadOptions options, int? vocabSize = null)
    {
        ArgumentNullException.ThrowIfNull(placement);
        return Open(path, _ => placement, options, vocabSize);
    }

    /// <summary>Reads the config from the GGUF header and refuses an unrunnable placement before the weights are read.</summary>
    private static Qwen4SsmModel Open(string path, Func<int, LlmPlacement> placementFor, Qwen4LoadOptions options, int? vocabSize)
    {
        Qwen4Model model = Qwen4GgufTrunk.Load(path, placementFor, options, vocabSize, out GgufMetadata metadata);
        try
        {
            return new Qwen4SsmModel(model, metadata);
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Test hook: a model over a trunk built in memory (no GGUF), so a test can drive <see cref="ReusePrefix"/> on a trunk whose
    /// decode steps capture graphs. The model owns <paramref name="trunk"/>.</summary>
    internal static Qwen4SsmModel ForTrunkForTest(Qwen4Model trunk) => new(trunk, new GgufMetadata());

    /// <inheritdoc />
    public void ResetState()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ReplaceState(_model.NewState());
        ForgetConversation();
        _stateContext = _model.ReservedContextTokens;
    }

    /// <summary>Drop a conversation that grew beyond the load's reserve before switching to a request with
    /// a hard memory budget. A failed in-place growth can leave only some layers enlarged.</summary>
    public void ReleaseExpandedContext()
    {
        if (ExpandedContext) ResetState();
    }

    private bool ExpandedContext => _stateContext > _model.ReservedContextTokens
        || _state.Layers.Any(static layer => layer.Attention?.ExpandedBeyondReserve == true);

    /// <summary>The device reserve for the loaded context on layers [<paramref name="startLayer"/>, <paramref name="endLayer"/>)
    /// and its already allocated, reusable part. Call under the sequence lock for a prompt and reply admitted within the reserve.
    /// A fresh sequence, a prefix miss or a state that <see cref="ReleaseExpandedContext"/> would drop gets no credit.
    /// This reads no tensor contents and leaves the conversation unchanged.</summary>
    public (long RequiredBytes, long AllocatedBytes) ContextStorageBytes(int startLayer, int endLayer, IReadOnlyList<int>? promptIds,
        string? reuseKey) => ContextStorageBytes(startLayer, endLayer, promptIds, reuseKey, static tensor => !tensor.HostBytesCurrent);

    /// <summary>Device activation bindings are observable without a download. The CPU fixtures can substitute a residency probe.</summary>
    internal (long RequiredBytes, long AllocatedBytes) ContextStorageBytes(int startLayer, int endLayer, IReadOnlyList<int>? promptIds,
        string? reuseKey, Func<Tensor, bool> resident)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentOutOfRangeException.ThrowIfNegative(startLayer);
        ArgumentOutOfRangeException.ThrowIfLessThan(endLayer, startLayer);
        ArgumentOutOfRangeException.ThrowIfGreaterThan(endLayer, _state.Layers.Length);
        long required = checked(_model.AttentionReserveBytes(startLayer, endLayer) + _model.RecurrentReserveBytes(startLayer, endLayer));
        if (promptIds is null || reuseKey is null || !CanReuseState(reuseKey) || ExpandedContext) return (required, 0);
        int kept = ReusablePrefixLength(promptIds);
        if (kept == 0) return (required, 0);

        return (required, AllocatedContextBytes(startLayer, endLayer, kept, resident));
    }

    /// <summary>On a prefix miss the pipeline resets the whole conversation before prefill. Forecast only
    /// its device buffers, never the logical reserve or a prefix that the next request can still use.</summary>
    internal long DiscardableContextBytes(IReadOnlyList<int> promptIds, string? reuseKey, Func<Tensor, bool>? resident = null)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (!ExpandedContext && reuseKey is not null && CanReuseState(reuseKey) && ReusablePrefixLength(promptIds) > 0)
            return 0;
        return AllocatedContextBytes(0, _state.Layers.Length, int.MaxValue, resident ?? (static tensor => !tensor.HostBytesCurrent));
    }

    private long AllocatedContextBytes(int startLayer, int endLayer, int kept, Func<Tensor, bool> resident)
    {
        long Held(Tensor? t) => t is not null && resident(t) ? Tensor.ComputeByteSize(t.Shape, t.DType) : 0;
        long allocated = 0;
        for (int i = startLayer; i < endLayer; i++)
        {
            Qwen4LayerState layer = _state.Layers[i];
            if (layer.Attention is { } attention)
            {
                allocated += attention.AllocatedBytesWhere(resident);
                continue;
            }
            allocated += Held(layer.ConvHistory) + Held(layer.Recurrent);
            foreach (Qwen4Model.StateMark mark in _marks)
                if (mark.Length <= kept) allocated += Held(mark.Conv[i]) + Held(mark.Recurrent[i]);
        }
        return allocated;
    }

    /// <summary>Makes <paramref name="next"/> the carried state and disposes the one it replaces, releasing first the step graphs captured
    /// against that one (<see cref="Qwen4Model.ReleaseStepGraphs(Qwen4DecodeState)"/>): their graph-owned buffers would otherwise hold device
    /// memory until the next step, while the next state is sized against what is free (<see cref="Qwen4Model.PlanSequenceContext"/>).</summary>
    private void ReplaceState(Qwen4DecodeState next)
    {
        Qwen4DecodeState old = _state;
        _state = next;
        try
        {
            _model.ReleaseStepGraphs(old);
        }
        finally
        {
            old.Dispose();
        }
    }

    /// <summary>Most state marks a conversation keeps: the ends of its latest prompts, so a follow-up that diverges inside the last reply (a
    /// template that re-renders it, a tool result in its place, a regenerated reply) or inside one of the few turns before goes back there.</summary>
    public const int MaxMarks = Qwen4Model.MarksKept;

    /// <summary>Tokens before a prompt's end at which its mark is taken: the template's generation prompt (the assistant header, an opened
    /// reasoning block) is rendered differently once the reply is in the history, so a follow-up diverges a few tokens before the end of the
    /// prompt it extends; a regenerated reply (the same prompt) needs a token to feed too. A follow-up re-prefills at most these.</summary>
    public const int MarkLead = 16;

    /// <summary>The state <see cref="MarkLead"/> tokens before the end of each recent prompt, oldest first (<see cref="Qwen4Model.Mark"/>).</summary>
    private readonly List<Qwen4Model.StateMark> _marks = [];

    /// <summary>The length at which <see cref="ForwardLastLogits"/> takes the next mark; -1 for none.</summary>
    private int _markAt = -1;

    /// <summary>The state began with an image prompt; its rows are not text ids, so it is not reused. A second guard: the image prompt resets
    /// the state, which clears <see cref="_stateKey"/>, so the key check already refuses it.</summary>
    private bool _imageState;

    /// <summary>The context the state's attention caches were sized for (0: they grow).</summary>
    private int _stateContext;

    /// <summary>The prefix-cache scope the state was built under (<see cref="ReusePrefix"/>); null when it may not be reused.</summary>
    private string? _stateKey;

    /// <summary>The marks the state holds now.</summary>
    internal int MarkCount => _marks.Count;

    /// <summary>The lengths of the marks the state holds, oldest first; tests read them.</summary>
    internal int[] MarkLengths => [.. _marks.Select(m => m.Length)];

    /// <summary>Marks dropped because taking them failed (<see cref="TakeMark"/>); tests read it.</summary>
    internal int DroppedMarks { get; private set; }

    /// <summary>Test hook: the next mark fails as a device allocation would.</summary>
    internal bool FailNextMarkForTest { get; set; }

    private void ForgetConversation()
    {
        foreach (Qwen4Model.StateMark mark in _marks) mark.Dispose();
        _marks.Clear();
        _markAt = -1;
        _imageState = false;
        _stateKey = null;
    }

    /// <summary>Keeps the last conversation's state for a prompt under the same <paramref name="key"/> that starts with what it holds: every
    /// id of the state (the last prompt and the reply as generated), or else the longest mark (<see cref="MarkLead"/> tokens before the end of
    /// a recent prompt) the prompt starts with, the state going back to it. The prompt must be longer than what is kept and fit the
    /// context the caches were
    /// sized for; otherwise the state starts over, sized by <see cref="ReserveContext"/>. Prefilling only the new tokens equals a fresh state
    /// run in the same passes to the bit; against one pass over the whole prompt it is the same on the CPU (Qwen4PassSizeTests) unless a
    /// pass has one row (a CPU stage runs that row's n-gram layer on the host), and on CUDA passes of other rows can change rounding and,
    /// through it, a discrete choice (a top-k selection, an argmax).
    /// <c>vram.textPrefixReuse=false</c> (pinned by the old-routes profile) turns it off.</summary>
    public int ReusePrefix(IReadOnlyList<int> promptIds, int replyTokens, string key)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(promptIds);
        ArgumentNullException.ThrowIfNull(key);
        int kept = 0;
        bool whole = false;
        int need = _model.ContextFor(promptIds.Count, replyTokens);
        bool held = _state.Length > 0;
        bool scoped = CanReuseState(key);
        string? dropped = !held || scoped ? null
            : key != _stateKey ? "the request is in another conversation scope (tenant, model or prefix key)"
            : _imageState ? "the held conversation began with an image"
            : "the held conversation's last forward failed";
        string? grew = null;
        if (scoped && need > _stateContext && _stateContext > 0)
        {
            // The conversation outgrew the context its caches were sized for: grow them in place, with the same headroom a new long
            // conversation gets, so the reused rows stay and the following turns fit too; without the room, the exact need; else drop it.
            if (ReusablePrefixLength(promptIds) == 0)
            {
                dropped = NoPrefix;
            }
            else
            {
                int from = _stateContext;
                int roomy = _model.ContextFor(promptIds.Count, (int)Math.Min(int.MaxValue,
                    (long)Math.Max(replyTokens, Qwen4Model.ReplyAllowance) + GrowthHeadroom(promptIds.Count)));
                // Every captured step segment over an attention layer holds the old buffers' pointers and recaptures after the growth
                // anyway: release them first, so their graph-owned memory is free for the check and the copies, as ReplaceState does.
                _model.ReleaseStepGraphs(_state);
                string? refusal = _model.TryGrowState(_state, roomy, out long extra);
                int to = roomy;
                if (refusal is not null && need < roomy)
                {
                    // The exact need; the check counts any cache the first attempt already grew as grown, and its reason replaces the first's.
                    refusal = _model.TryGrowState(_state, need, out extra);
                    to = need;
                }
                if (refusal is null)
                {
                    _stateContext = to;
                    grew = $"grew the attention caches {from:N0} -> {to:N0} tokens (+{extra >> 20:N0} MB)";
                }
                else
                {
                    dropped = refusal;
                }
            }
        }
        if (scoped && (need == 0 ? _stateContext == 0 : need <= _stateContext))
        {
            int length = _state.Length;
            if (length < promptIds.Count && StartsWith(promptIds, _state.Ids, length))
            {
                kept = length;
                whole = true;
            }
            else
            {
                for (int i = _marks.Count - 1; i >= 0 && kept == 0; i--)
                {
                    Qwen4Model.StateMark mark = _marks[i];
                    // mark.Length <= length holds once the pruning below has run; it stays as a guard.
                    if (mark.Length < promptIds.Count && mark.Length <= length && StartsWith(promptIds, _state.Ids,
                        mark.Length) && _model.TryRollBack(_state, mark))
                        kept = mark.Length;
                }
                // Marks past the point the state went back to describe rows it no longer holds.
                for (int i = _marks.Count - 1; i >= 0; i--)
                {
                    if (_marks[i].Length <= kept) continue;
                    _marks[i].Dispose();
                    _marks.RemoveAt(i);
                }
                if (kept == 0) dropped ??= length >= promptIds.Count && Enumerable.Range(0, promptIds.Count).All(i => promptIds[i] == _state.Ids[i])
                    ? "the prompt adds nothing to the held conversation and no mark before its end could be gone back to" : NoPrefix;
            }
        }
        // A growth followed by a rollback the state refused keeps nothing: that is a drop, and the note says what happened before it.
        if (kept == 0 && grew is not null) dropped = $"{dropped ?? "no mark could be gone back to"} (after it {grew})";
        LastReuseNote = kept > 0 && grew is not null ? $"{grew}, kept {kept:N0} cached tokens"
            : dropped is null ? null : $"dropped the held conversation: {dropped}";
        if (LastReuseNote is not null)
        {
            // A new chat (a prompt that does not start with the held one) is the common case: it goes to the debug log.
            string line = $"[Qwen4] Conversation reuse: {LastReuseNote}.";
            if (grew is null && dropped == NoPrefix) Logs.Debug(line);
            else Logs.Info(line);
        }
        if (kept == 0)
        {
            // TODO(host-memory): call HostMemory.TrimAndLog when a held conversation is replaced, so glibc's per-thread arenas shrink without MALLOC_ARENA_MAX.
            ResetState();
            SizeForConversation(promptIds.Count, replyTokens);
        }
        _stateKey = key;
        // MarkLead tokens before the end; when a follow-up adds fewer than that to the state it kept whole (a short tool result), its first
        // new token, so regenerating its reply comes back to this turn. A mark must leave a token to feed, and one at or before the point
        // kept (a mark already holds it, or it is the start) saves nothing.
        int markAt = promptIds.Count - MarkLead;
        if (whole && markAt <= kept) markAt = kept + 1;
        _markAt = markAt > kept && markAt < promptIds.Count ? markAt : -1;
        return kept;
    }

    /// <summary>Tokens a conversation's caches are sized for beyond its prompt and reply once it is past the load's reserve, so the next
    /// turns (a reply and a new message each) still fit them and keep reusing the state: 4,096, or a quarter of the prompt when longer.</summary>
    internal static int GrowthHeadroom(int promptTokens) => Math.Max(4096, promptTokens / 4);

    /// <summary>Sizes a new conversation's state: the load's reserve when the prompt and reply fit it; past it, the prompt and reply with
    /// <see cref="GrowthHeadroom"/> on top when every stage has the room, else without it.</summary>
    private void SizeForConversation(int promptTokens, int replyTokens)
    {
        if (_model.ContextFor(promptTokens, replyTokens) <= _model.ReservedContextTokens)
        {
            SizeState(promptTokens, replyTokens);
            return;
        }
        int reply = Math.Max(replyTokens, Qwen4Model.ReplyAllowance);
        try
        {
            SizeState(promptTokens, (int)Math.Min(int.MaxValue, (long)reply + GrowthHeadroom(promptTokens)));
        }
        catch (HartsyInferenceException)
        {
            SizeState(promptTokens, replyTokens);
        }
    }

    /// <summary>The drop reason of a prompt that is not a continuation of the held conversation (a new chat).</summary>
    private const string NoPrefix = "the prompt does not start with the held conversation or one of its marks";

    /// <summary>The note of the last <see cref="ReusePrefix"/>: the caches it grew, or why it dropped the held conversation; null when it
    /// kept the state as it was or held none.</summary>
    public string? LastReuseNote { get; private set; }

    private bool CanReuseState(string key) => _state.Length > 0 && key == _stateKey && !_imageState && !_state.Faulted;

    /// <summary>Longest prefix <see cref="ReusePrefix"/> would keep without growing the state, checked without going back.</summary>
    private int ReusablePrefixLength(IReadOnlyList<int> promptIds)
    {
        int length = _state.Length;
        if (length < promptIds.Count && StartsWith(promptIds, _state.Ids, length)) return length;
        for (int i = _marks.Count - 1; i >= 0; i--)
        {
            Qwen4Model.StateMark mark = _marks[i];
            if (mark.Length < promptIds.Count && mark.Length <= length && StartsWith(promptIds, _state.Ids, mark.Length)
                && _model.CanRollBack(_state, mark))
                return mark.Length;
        }
        return 0;
    }

    private static bool StartsWith(IReadOnlyList<int> ids, List<int> prefix, int length)
    {
        for (int i = 0; i < length; i++)
            if (ids[i] != prefix[i]) return false;
        return true;
    }

    /// <summary>Sizes the new sequence's attention caches for the prompt and the reply (<see cref="Qwen4Model.PlanSequenceContext"/>): a
    /// context past the load's reserve is allocated once at its own size, or refused by name when a device cannot hold it.</summary>
    /// <exception cref="HartsyInferenceException">A device stage cannot hold the attention caches of the context.</exception>
    public void ReserveContext(int promptTokens, int replyTokens, IBackend backend) => SizeState(promptTokens, replyTokens);

    /// <summary><see cref="ReserveContext"/>: the trunk sizes each stage's caches on that stage's own backend.</summary>
    private void SizeState(int promptTokens, int replyTokens)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_state.Length != 0) throw new InvalidOperationException("The context is reserved on an empty state: call ResetState first.");
        int tokens = _model.PlanSequenceContext(promptTokens, replyTokens);
        if (tokens == _model.ReservedContextTokens) return;
        ReplaceState(_model.NewState(tokens));
        _stateContext = tokens;
    }

    /// <summary>Appends <paramref name="ids"/> (the new tokens) to the sequence, runs the trunk over those rows only, and returns the
    /// next-token logits.
    /// A call refused before it runs (a token outside the vocabulary, a sequence past the context) leaves the conversation as it was; one that
    /// fails partway faults the state, which is then replaced, so the next turn prefills from the start. A failure that does not fault it (a
    /// mark between the passes, or the projection after the trunk ran) keeps a state whose ids match its rows, so the next turn reuses or rolls
    /// back as usual; after a sticky device error that next turn fails again rather than starting over.</summary>
    public float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids) => ForwardLastLogits(backend, ids, CancellationToken.None);

    /// <summary><see cref="ForwardLastLogits(IBackend, IReadOnlyList{int})"/>, checking <paramref name="cancel"/> before the call and between the
    /// passes of a long prompt. A cancel after a pass ran faults the state, which is replaced, so the next request prefills from the start.</summary>
    public float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids, CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Count == 0) throw new ArgumentException("At least one token is needed to produce logits.", nameof(ids));
        int[] all = ids.ToArray();
        // Checked here as well as by the trunk: a prompt split at the mark would otherwise run its first pass before the second is refused.
        foreach (int id in all)
        {
            if ((uint)id >= (uint)VocabSize) throw new ArgumentOutOfRangeException(nameof(ids), $"token {id} is outside the vocabulary.");
        }
        float[] logits;
        try
        {
            int split = _markAt - _state.Length;
            // A sequence past the context takes the one-pass call, which the trunk refuses before it runs.
            if (split > 0 && split < all.Length && (long)_state.Length + all.Length <= _model.MaxSequenceTokens)
            {
                // The prompt runs in two passes around the mark.
                _model.Advance(_state, all[..split], null, cancel: cancel);
                TakeMark();
                logits = _model.AdvanceLastLogits(_state, all[split..], cancel);
            }
            else
            {
                logits = _model.AdvanceLastLogits(_state, all, cancel);
                if (_markAt == _state.Length) TakeMark();
            }
        }
        catch when (_state.Faulted)
        {
            // A faulted state is half-advanced; the next call starts clean instead of failing on the fault. Any other failure (a refused
            // argument, an allocation or a mark before a pass) left the state whole and consistent, so the conversation is kept.
            ReplaceState(_model.NewState());
            ForgetConversation();
            _stateContext = _model.ReservedContextTokens;
            throw;
        }
        return logits;
    }

    /// <summary>Takes a mark of the state at its length now, dropping the oldest past <see cref="MaxMarks"/>. A mark only saves a later turn's
    /// prefill, so one whose copies cannot be allocated (the device or the host is out of memory) is dropped, with a debug line, and the
    /// request goes on: taking it reads the state and changes nothing the next pass depends on. Any other failure (a disposed state, a
    /// device error, a stalled stage) propagates.</summary>
    private void TakeMark()
    {
        _markAt = -1;
        Qwen4Model.StateMark mark;
        try
        {
            if (FailNextMarkForTest)
            {
                FailNextMarkForTest = false;
                throw new OutOfVramException("A mark failed for the test.");
            }
            mark = _model.Mark(_state);
        }
        catch (Exception e) when (e is OutOfVramException or OutOfHostMemoryException or OutOfMemoryException)
        {
            DroppedMarks++;
            Logs.Debug($"Qwen4: no mark at {_state.Length} tokens ({e.Message}); a later turn that goes back here prefills from an older mark.");
            return;
        }
        if (_marks.Count == MaxMarks)
        {
            _marks[0].Dispose();
            _marks.RemoveAt(0);
        }
        _marks.Add(mark);
    }

    /// <summary>Starts a new sequence with an image prompt and returns the next-token logits. The placeholder rows take
    /// <paramref name="imageRows"/> and the prompt rotates by <paramref name="positions"/>; later <see cref="ForwardLastLogits"/> calls
    /// continue at the text position the image run left.</summary>
    /// <param name="ids">The prompt ids, one <paramref name="imageTokenId"/> per image row.</param>
    /// <param name="imageTokenId">The placeholder id.</param>
    /// <param name="imageRows">The feature rows, <c>[placeholders, hidden]</c> host F32.</param>
    /// <param name="positions">Axis-major M-RoPE positions, <c>[3 · ids.Count]</c>.</param>
    /// <param name="replyTokens">The reply limit the attention caches are sized for beside the prompt (<see cref="ReserveContext"/>).</param>
    public float[] PrefillWithImages(IReadOnlyList<int> ids, int imageTokenId, float[] imageRows, int[] positions, int replyTokens = 0) =>
        PrefillWithImages(ids, imageTokenId, imageRows, positions, replyTokens, CancellationToken.None);

    /// <summary><see cref="PrefillWithImages(IReadOnlyList{int}, int, float[], int[], int)"/>, checking <paramref name="cancel"/> before the
    /// prefill and between its passes; a cancelled prefill drops the state.</summary>
    public float[] PrefillWithImages(IReadOnlyList<int> ids, int imageTokenId, float[] imageRows, int[] positions, int replyTokens,
        CancellationToken cancel)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(ids);
        if (ids.Count == 0) throw new ArgumentException("At least one token is needed to produce logits.", nameof(ids));
        ResetState();
        SizeState(ids.Count, replyTokens);
        _imageState = true;
        float[] hidden;
        try
        {
            hidden = _model.AdvanceWithImages(_state, ids.ToArray(), imageTokenId, imageRows, positions, cancel);
        }
        catch
        {
            ResetState();
            throw;
        }
        int d = _model.Config.HiddenSize;
        return _model.Project(hidden.AsSpan((ids.Count - 1) * d, d).ToArray(), 1);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        ForgetConversation();
        _state.Dispose();
        _model.Dispose();
    }
}
