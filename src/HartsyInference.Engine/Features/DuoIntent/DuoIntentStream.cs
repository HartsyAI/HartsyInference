using HartsyInference.LLM.Models.Qwen3Vl;

namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>Duo's Intent protocol over one resident model: the shared rows from the system prefix, then per 0.708 s chunk the user turn, the
/// <c>&lt;speak&gt;</c>/<c>&lt;wait&gt;</c> decision and the Intent rows of the committed tokens, for the Realization.</summary>
/// <remarks>
/// <para>A transcription of inclusionAI/Duo <c>duo/models/intent/streaming.py::StreamingIntent</c> at 068e357 (strategy
/// <c>ntp_forward_layer50_v1</c>), the path the released demo runs. Each chunk re-renders the whole conversation and forwards only what the cache
/// lacks; when the rendering no longer starts with the cached ids (a decoded reply that tokenizes differently) the cache is rebuilt from
/// scratch with every chunk's video. Greedy decoding stops at <c>&lt;|im_end|&gt;</c> (never forwarded) or after the token limit; every
/// generated token is forwarded on its own and its row captured. A reply that does not start with <c>&lt;speak&gt;</c> is committed as a single
/// <c>&lt;wait&gt;</c>: kept and the rest rewound when it starts with the wait, else rewound to the prompt and the wait forwarded. Until the
/// user's first utterance is complete the chunk takes a forced wait. After the input, four unforced waits end the reply.</para>
/// <para>Not here, by upstream's own defaults: the original-prompt shared variant (adapters disabled), wait-row reuse and the wait KV window
/// (all off in <c>duo/serving/state.py</c>), the wait-silence prompt. The serving branches' extras (vLLM-Omni's H50 connector ledger, trailing
/// period strip and pending tail token, forbidden-token and bigram logit masks) are not part of the offline reference and are not ported.</para>
/// </remarks>
public sealed class DuoIntentStream
{
    private readonly IDuoIntentForward _model;
    private readonly DuoIntentTokens _tokens;
    private readonly DuoIntentStreamOptions _options;
    private readonly int _wait, _speak, _eos;
    private readonly List<int> _cached = [];
    private readonly List<DuoIntentSegment> _history = [];
    private readonly Dictionary<int, DuoIntentVisual> _visuals = [];
    private readonly Dictionary<int, (int Tokens, int Segments, Qwen3VlSessionMark Mark)> _boundaries = [];
    private List<DuoIntentMessage> _messages = [];
    private int? _nextToken;
    private DuoIntentPrefix _prefix = null!;
    private DuoIntentRequest? _request;
    private DuoReplyBoundary _reply = new(0);
    private DuoSpeechGate _gate = new(null, null, null, null, null);
    private int _startGlobal, _nextLocal, _lastSpeaking;

    /// <summary>A stream over <paramref name="model"/> with <paramref name="tokens"/>, configured for <paramref name="description"/>: the prefix
    /// forward runs here and its rows become <see cref="SharedRows"/>.</summary>
    public DuoIntentStream(IDuoIntentForward model, DuoIntentTokens tokens, string chunkToken, string description,
        DuoIntentStreamOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(tokens);
        _model = model;
        _tokens = tokens;
        _options = options ?? new DuoIntentStreamOptions();
        ChunkToken = chunkToken;
        _wait = tokens.Id(DuoIntentText.Wait);
        _speak = tokens.Id(DuoIntentText.Speak);
        _eos = tokens.Id(DuoIntentText.ImEnd);
        ConfigureCase(description);
    }

    /// <summary>The chunk token the system prompt names.</summary>
    public string ChunkToken { get; }

    /// <summary>The system prefix and its selected rows.</summary>
    public DuoIntentPrefix Prefix => _prefix;

    /// <summary>The shared rows (description, then cue), <c>[SharedRowCount, hidden]</c> row-major.</summary>
    public float[] SharedRows { get; private set; } = [];

    /// <summary>Rows in <see cref="SharedRows"/>.</summary>
    public int SharedRowCount { get; private set; }

    /// <summary>Every forward so far, in order (a rebuild does not clear it, as upstream's history is not cleared).</summary>
    public IReadOnlyList<DuoIntentSegment> History => _history;

    /// <summary>The tokens the cache holds.</summary>
    public IReadOnlyList<int> CachedIds => _cached;

    /// <summary>The global index the next chunk takes.</summary>
    public int NextGlobal { get; private set; }

    /// <summary>The current request's gate.</summary>
    public DuoSpeechGate Gate => _gate;

    /// <summary>Starts over for <paramref name="description"/>: clears the conversation and forwards the new prefix.</summary>
    public void ConfigureCase(string description)
    {
        _prefix = DuoIntentPrefix.Build(_tokens, ChunkToken, description);
        ResetConversation();
        int[] selected = _prefix.SelectedRows;
        SharedRows = Forward(_prefix.InputIds, null, selected, "system", reset: false);
        SharedRowCount = selected.Length;
        _boundaries[0] = Checkpoint();
    }

    /// <summary>Starts a request: the user's chunks from global chunk <paramref name="startGlobal"/>, which must be
    /// <see cref="NextGlobal"/>.</summary>
    /// <exception cref="InvalidOperationException">A request is open, or the start is not where the stream stands.</exception>
    /// <exception cref="ArgumentException">The request holds no speech, or its video and text chunk counts differ.</exception>
    public void Begin(DuoIntentRequest request, int startGlobal)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (_request is not null || startGlobal != NextGlobal)
            throw new InvalidOperationException("Intent request boundary differs from the DiT stream.");
        int count = request.BodyIds.Count;
        int[] speaking = [.. Enumerable.Range(0, count).Where(k => request.BodyIds[k].Length > 0)];
        if (speaking.Length == 0) throw new ArgumentException("The user video contains no usable speech tokens.", nameof(request));
        if (request.Visuals.Count != count || request.BodyTexts.Count != count)
            throw new ArgumentException("User video patches and ASR chunks differ.", nameof(request));
        _request = request;
        _startGlobal = startGlobal;
        _nextLocal = 0;
        _reply = new DuoReplyBoundary(count);
        _gate = DuoUserSpeech.Gate(request.Tokens, count, startGlobal);
        _lastSpeaking = speaking[^1];
        for (int k = 0; k < count; k++) _visuals[startGlobal + k] = request.Visuals[k];
    }

    /// <summary>Runs the next chunk: its decision and Intent rows, or null when the reply is over, with the reason in
    /// <paramref name="doneReason"/> (<c>waiting_for_user</c> or <c>context_limit</c>).</summary>
    /// <exception cref="InvalidOperationException">No request is open.</exception>
    public DuoIntentChunk? Next(out string? doneReason)
    {
        DuoIntentRequest request = _request ?? throw new InvalidOperationException("No Intent request is open; call Begin first.");
        doneReason = null;
        if (_reply.Complete)
        {
            doneReason = "waiting_for_user";
            return null;
        }
        int local = _nextLocal, index = NextGlobal;
        int inputCount = request.BodyIds.Count;
        int source = _startGlobal + (local < inputCount ? local : _lastSpeaking);
        DuoIntentVisual visual = _visuals[index] = _visuals[source];
        string video = DuoIntentText.UserVideo(index, visual.GridT, visual.TokensPerPatch);
        string body = local < inputCount ? request.BodyTexts[local] : DuoIntentText.Blank;
        List<DuoIntentMessage> messages = [.. _messages];
        if (index == 0) messages.Add(new DuoIntentMessage("assistant", DuoIntentText.Wait));
        messages.Add(new DuoIntentMessage("user", video + body));
        int[] ids = _tokens.Encode(DuoIntentText.Render(messages, generationPrompt: true));
        if (ids.Length >= _options.MaxIntentTokens)
        {
            doneReason = "context_limit";
            return null;
        }
        bool rebuild = ids.Length < _cached.Count
            || !ids.AsSpan(0, _cached.Count).SequenceEqual(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_cached));
        int[] suffix = rebuild ? ids : ids[_cached.Count..];
        int[] visualIndices = rebuild ? [.. Enumerable.Range(0, index + 1)] : [index];
        Forward(suffix, visualIndices, [], "user_prompt", rebuild);
        _messages = messages;
        (int Tokens, int Segments, Qwen3VlSessionMark Mark) checkpoint = Checkpoint();

        bool gated = _gate.Applies(index);
        bool ended = false;
        List<int> raw = [];
        List<float[]> pieces = [];
        if (gated)
        {
            raw.Add(_wait);
            pieces.Add(Forward([_wait], null, [0], "no_barge_in_wait", reset: false));
        }
        else
        {
            int limit = Math.Min(_options.MaxNewTokens, _options.MaxIntentTokens - _cached.Count);
            for (int step = 0; step < limit; step++)
            {
                int token = _nextToken ?? throw new InvalidOperationException("The Intent has no logits to decode from.");
                if (token == _eos)
                {
                    ended = true;
                    break;
                }
                raw.Add(token);
                pieces.Add(Forward([token], null, [0], "assistant_ntp", reset: false));
            }
        }
        bool valid = raw.Count == 0 || raw[0] == _wait || raw[0] == _speak;
        int[] committed = raw.Count > 0 && raw[0] == _speak ? [.. raw] : [_wait];
        if (raw.Count >= committed.Length && raw.Take(committed.Length).SequenceEqual(committed))
        {
            pieces = [.. pieces.Take(committed.Length)];
            if (committed.Length < raw.Count)
            {
                DuoIntentSegment first = _history[checkpoint.Segments];
                Rewind(checkpoint.Tokens + 1, checkpoint.Segments + 1, first.After);
            }
        }
        else
        {
            Rewind(checkpoint.Tokens, checkpoint.Segments, checkpoint.Mark);
            pieces = [Forward(committed, null, [0], "assistant_wait_fallback", reset: false)];
        }
        float[] rows = [.. pieces.SelectMany(p => p)];
        string condition = _tokens.Decode(committed);
        _messages.Add(new DuoIntentMessage("assistant", condition));
        bool speak = committed[0] != _wait;
        bool replyComplete = _reply.Observe(local, speak ? "speak" : "wait", gated);
        DuoIntentChunk chunk = new()
        {
            GlobalIndex = index,
            Local = local,
            Text = condition,
            TokenIds = committed,
            RawTokenIds = [.. raw],
            Speak = speak,
            ActionValid = valid,
            GateApplied = gated,
            DecisionSource = gated ? "forced_wait_forward" : valid ? "intent_greedy" : "invalid_action_wait_forward",
            InputRows = [.. Enumerable.Range(checkpoint.Tokens, committed.Length)],
            IntentStateRows = (SharedRowCount, SharedRowCount + committed.Length),
            Ended = ended,
            // Upstream's rule: a stop at the context's room (fewer than MaxNewTokens) is neither ended nor truncated.
            Truncated = !ended && !gated && raw.Count == _options.MaxNewTokens,
            ReplyComplete = replyComplete,
            ReplyWaitChunks = _reply.Waiting,
            UserText = local < inputCount ? request.BodyTexts[local] : "",
            Rows = rows,
        };
        _nextLocal++;
        NextGlobal++;
        _boundaries[NextGlobal] = Checkpoint();
        return chunk;
    }

    /// <summary>Closes the request; the conversation and its cache stay for the next one.</summary>
    public void FinishRequest()
    {
        _request = null;
        _boundaries.Clear();
        _boundaries[NextGlobal] = Checkpoint();
    }

    /// <summary>Clears the conversation and forwards the prefix again; returns whether the shared rows came out bit-identical.</summary>
    public bool ResetAll()
    {
        FinishRequest();
        float[] before = SharedRows;
        ResetConversation();
        float[] again = Forward(_prefix.InputIds, null, _prefix.SelectedRows, "system", reset: false);
        _boundaries[0] = Checkpoint();
        return again.AsSpan().SequenceEqual(before);
    }

    private void ResetConversation()
    {
        _model.Reset();
        _nextToken = null;
        _cached.Clear();
        _history.Clear();
        _messages = [new DuoIntentMessage("system", _prefix.SystemContent)];
        _visuals.Clear();
        _boundaries.Clear();
        NextGlobal = 0;
        _request = null;
        _nextLocal = 0;
    }

    private float[] Forward(int[] ids, int[]? visualIndices, IReadOnlyList<int> selected, string role, bool reset)
    {
        if (reset)
        {
            _model.Reset();
            _nextToken = null;
            _cached.Clear();
        }
        if (ids.Length == 0 || _cached.Count + ids.Length > _options.MaxIntentTokens)
            throw new InvalidOperationException("The intent context is full. Reset the session to continue.");
        int start = _cached.Count;
        DuoIntentVisual[] visuals = visualIndices is null ? [] : [.. visualIndices.Select(i => _visuals[i])];
        DuoIntentForwardResult result = _model.Forward(ids, visuals, selected);
        if (result.Rows.Length != selected.Count * _model.HiddenSize || result.Rows.Any(v => !float.IsFinite(v)))
            throw new InvalidDataException("Invalid native NTP intent states.");
        _nextToken = result.NextToken;
        _cached.AddRange(ids);
        _history.Add(new DuoIntentSegment(role, ids, start, _cached.Count, [.. selected], visualIndices, _model.Mark()));
        return result.Rows;
    }

    private (int Tokens, int Segments, Qwen3VlSessionMark Mark) Checkpoint() => (_cached.Count, _history.Count, _model.Mark());

    private void Rewind(int tokens, int segments, Qwen3VlSessionMark mark)
    {
        _model.Rewind(mark with { Length = tokens });
        _cached.RemoveRange(tokens, _cached.Count - tokens);
        _history.RemoveRange(segments, _history.Count - segments);
        _nextToken = null;
    }
}
