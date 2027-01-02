using System.Diagnostics;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Backends;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Sampling;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Ssm;

/// <summary>End-to-end text generation for the recurrent (SSM) decoders, mirroring <see cref="TextGenerationPipeline"/>'s contract so <c>HartsyLocalLLMProvider</c> can drive either pipeline uniformly.</summary>
/// <remarks>No KV cache — instead the model itself carries a fixed-size recurrent state across calls (<see cref="ISsmModel.ResetState"/> at the start of a generation, then <see cref="ISsmModel.ForwardLastLogits"/> fed only the NEW tokens each call); true O(1)-per-decode-step, unlike a transformer's growing KV buffer.</remarks>
public sealed class SsmGenerationPipeline
{
    private readonly ISsmModel _model;
    private readonly ILlmTokenizer _tokenizer;
    private readonly IChatTemplate _template;
    private readonly IBackend _backend;
    private readonly HashSet<int> _stopIds;
    private readonly StepGraphFailureBudget _captureBudget = new();   // stops capture retries after repeated refusals; the step then runs eagerly
    private bool _graphTablesRefused;   // the device would not keep the graph-decode tables resident: this pipeline decodes eagerly

    public SsmGenerationPipeline(ISsmModel model, ILlmTokenizer tokenizer, IBackend backend, IChatTemplate? template = null)
        : this(model, tokenizer, backend, template, preload: true)
    {
    }

    /// <summary>Skips opportunistic preloading when the placement already owns device residency.</summary>
    public SsmGenerationPipeline(ISsmModel model, ILlmTokenizer tokenizer, IBackend backend, IChatTemplate? template, bool preload)
    {
        _model = model;
        _tokenizer = tokenizer;
        _backend = backend;
        _template = template ?? new ChatMlTemplate();
        _stopIds = [.. tokenizer.StopIds];
        if (!preload) return;
        // Headroom-guarded weight preload (same as TextGenerationPipeline): the SSM decode loop otherwise
        // re-uploads weights every step — 10.4 s of PCIe churn in a 32-token qwen3.5 run.
        try
        {
            long headroom = 2L << 30;
            if (backend.FreeMemoryBytes() is long free && free > headroom)
            {
                List<HartsyInference.Core.Tensors.Tensor> toPreload = [];
                long budget = free - headroom;
                foreach (HartsyInference.Core.Tensors.Tensor t in model.EnumerateWeights())
                {
                    long bytes = HartsyInference.Core.Tensors.Tensor.ComputeByteSize(t.Shape, t.DType);
                    if (budget - bytes < 0) continue;
                    budget -= bytes;
                    toPreload.Add(t);
                }
                backend.PreloadWeights(toPreload);
            }
        }
        catch (Exception ex) { HartsyInference.Core.Logging.Logs.Warning($"ssm weight preload failed (continuing lazy): {ex.Message}"); }
    }

    /// <summary>Prevent a later greedy request from uploading a table excluded at placement.</summary>
    internal bool EagerDecodeOnly { get; init; }

    /// <summary>Uploads the tables graph decode reads (the F32 embedding table, 3.9 GB for a 248 K-token vocabulary) and says whether the device kept them resident. On Windows the
    /// engine's preload guard leaves a table that would take the free memory below <c>vram.preloadHeadroomMb</c> on the host, and the captured gather then uploads it on every step:
    /// Qwen3.5-9B Q4_K_M measured 1.3 tok/s with graph decode against 41 eager on an RTX 3060. A backend that reports no device memory is not asked.</summary>
    private bool GraphTablesStayResident(ISsmGraphDecodable model, int capacity)
    {
        (_, _, HartsyInference.Core.Tensors.Tensor embed) = model.EnsureGraphDecodeResident(_backend, capacity);
        if (_backend.FreeMemoryBytes() <= 0 || _backend.IsWeightResident(embed)) return true;
        model.ReleaseGraphDecodeTables();   // a host copy that nothing will read (1.9 GB for a quantized Loop table) goes now
        HartsyInference.Core.Logging.Logs.Warning("[SsmGraph] The device did not keep the graph-decode embedding table resident (not enough free memory); decoding without graph capture, which is faster here than uploading it every step.");
        return false;
    }

    /// <summary>Whether graph decode may run a request of <paramref name="promptTokens"/> and <paramref name="maxTokens"/>: always for a model that does not size its cache, and for a Qwen3.5-family
    /// model only when prompt, reply limit and the 8-token margin fit the capacity it was built with (so the cache it runs on is the one it always had).</summary>
    internal static bool GraphDecodeFits(ISsmModel model, int promptTokens, int maxTokens) =>
        model is not Qwen35Model sized || (long)promptTokens + Math.Max(0, maxTokens) + 8 <= sized.BuiltContext;

    /// <summary><paramref name="ct"/> is checked once per generated token, mirroring <see cref="TextGenerationPipeline.Generate"/>.</summary>
    public GenerationResult Generate(GenerationRequest request, Action<int>? onToken = null, CancellationToken ct = default) =>
        Generate(request, reuseKey: null, onToken, ct);

    /// <summary>As <see cref="Generate(GenerationRequest, Action{int}?, CancellationToken)"/>; with a <paramref name="reuseKey"/> (the request's
    /// prefix-cache scope) a model that keeps its last conversation (<see cref="ISsmPrefixReuse"/>) prefills only what follows the prefix it
    /// holds under that key. Without one every model starts over.</summary>
    public GenerationResult Generate(GenerationRequest request, string? reuseKey, Action<int>? onToken = null, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        int[] promptIds = PromptBuilder.BuildPromptIds(request, _tokenizer, _template);
        if (promptIds.Length == 0) throw new ArgumentException("Prompt produced zero tokens.", nameof(request));
        // Every reservation below (the token list, the kept conversation's caches, the graph tables) is sized from what fits the window.
        int maxTokens = ReplyBudget.Fit(request.MaxTokens, promptIds.Length, _model.ContextWindow, _model.DeclaredContext);
        if (maxTokens < request.MaxTokens)
            Logs.Info($"[SSM] max_tokens {request.MaxTokens:N0} cut to {maxTokens:N0}: the {promptIds.Length:N0}-token prompt and the reply must fit "
                + $"{ReplyBudget.Describe(_model.ContextWindow, _model.DeclaredContext)}.");

        SamplerChain sampler = SamplerChain.FromOptions(request.Sampling, _tokenizer, _model.VocabSize);
        List<int> generated = new(Math.Min(maxTokens, 4096));
        HashSet<int> stops = _stopIds;
        if (request.StopTokenIds is not null) { stops = [.. _stopIds]; foreach (int s in request.StopTokenIds) stops.Add(s); }

        // Reset carried state, then prefill (whole prompt) and decode (exactly one new token per step) — the
        // model advances its own recurrent state, so each step after the prefill is O(1), not O(context length).
        // A model that keeps its last conversation (Qwen4) prefills only what follows the prefix it still holds under the key, its caches sized
        // for the prompt and max_tokens; without a key, or for every other model, the state starts over.
        ISsmPrefixReuse? reuse = reuseKey is null ? null : _model as ISsmPrefixReuse;
        int reused = reuse?.ReusePrefix(promptIds, maxTokens, reuseKey!) ?? 0;
        if (reuse is null) _model.ResetState();
        bool useGraph = !EagerDecodeOnly && request.Sampling.Greedy && !request.Sampling.HasJsonConstraint && !request.Sampling.HasHostPenalty
            && request.Sampling.RepetitionPenalty == 1.0f && _model is ISsmGraphDecodable { GraphDecodeReady: true }
            && _backend.GraphDecodeSupported && EngineKnobs.SsmGraph.Value
            && GraphDecodeFits(_model, promptIds.Length, maxTokens);
        int graphTokens = Math.Min(promptIds.Length + maxTokens + 8, _model is Qwen35Model built ? built.BuiltContext : 8192);
        if (useGraph && !_graphTablesRefused && !GraphTablesStayResident((ISsmGraphDecodable)_model, graphTokens))
        {
            _graphTablesRefused = true;
            useGraph = false;
        }
        useGraph &= !_graphTablesRefused;
        // The KV cache is sized by the prompt and the decode grows it as the reply needs. Graph decode captures fixed device buffers and cannot grow them (and its kernels skip a write past
        // the end without an error), so it runs only when the whole request fits the capacity the model was built with; anything longer decodes eagerly.
        // Only Qwen4 reserves the reply budget up front.
        if (reuse is null) _model.ReserveContext(promptIds.Length, _model is Qwen4.Qwen4SsmModel ? maxTokens : 0, _backend);
        // Prefill ends when the first token is sampled.
        Stopwatch clock = Stopwatch.StartNew();
        int next = sampler.Next(_model.ForwardLastLogits(_backend, reused == 0 ? promptIds : promptIds[reused..], ct), generated);
        double prefillMs = clock.Elapsed.TotalMilliseconds;
        bool stopped = false;

        // Graph decode (Qwen3.5 class): greedy-only, penalty-free, capture-once + replay-per-token —
        // the transformer pipeline's design. The pre-capture warmup step is a REAL eager device step
        // (capture only records; execution happens at LaunchGraph), so it both primes every buffer
        // into the device caches (no memcpy nodes) and produces the second token.
        if (useGraph && !stops.Contains(next) && maxTokens > 0)
        {
            ISsmGraphDecodable g = (ISsmGraphDecodable)_model;
            int maxSeq = Math.Min(promptIds.Length + maxTokens + 8, g is Qwen35Model sized ? sized.ContextCapacity : 8192);
            (HartsyInference.Core.Tensors.Tensor cos, HartsyInference.Core.Tensors.Tensor sin,
                HartsyInference.Core.Tensors.Tensor embed) = g.EnsureGraphDecodeResident(_backend, maxSeq);
            ulong devicePos = _backend.AllocDevicePos();
            ulong deviceTokenId = _backend.AllocDeviceTokenId();
            object? graph = null;
            int consumed = 0;
            try
            {
                int pos = g.CurrentPosition;
                _backend.WriteDeviceTokenId(deviceTokenId, next);
                _backend.WriteDevicePos(devicePos, pos + 1, pos);

                // Warmup = the first decode step, executed eagerly (also promotes states/caches).
                generated.Add(next); onToken?.Invoke(next);
                stopped = request.IsHalted;
                if (!stopped)
                {
                    consumed++;
                    g.ForwardGraphDecodeStep(_backend, embed, cos, sin, devicePos, deviceTokenId);
                    next = _backend.ReadDeviceTokenId(deviceTokenId);
                    pos++;
                    _backend.WriteDevicePos(devicePos, pos + 1, pos);

                    // A refused or invalidated capture leaves the step to run eagerly below; the budget stops the retries.
                    graph = StepGraphCapture.TryCapture(_backend, () =>
                        g.ForwardGraphDecodeStep(_backend, embed, cos, sin, devicePos, deviceTokenId), _captureBudget, "SsmGenerationPipeline");

                    for (int step = consumed; step < maxTokens; step++)
                    {
                        ct.ThrowIfCancellationRequested();
                        if (stops.Contains(next)) { stopped = true; break; }
                        generated.Add(next);
                        onToken?.Invoke(next);
                        if (request.IsHalted) { stopped = true; break; }
                        consumed++;
                        if (graph is not null) _backend.LaunchGraph(graph);
                        else g.ForwardGraphDecodeStep(_backend, embed, cos, sin, devicePos, deviceTokenId);
                        next = _backend.ReadDeviceTokenId(deviceTokenId);
                        pos++;
                        _backend.WriteDevicePos(devicePos, pos + 1, pos);
                    }
                    if (!stopped && stops.Contains(next)) stopped = true;
                }
            }
            finally
            {
                if (graph is not null) _backend.DisposeGraph(graph);
                _backend.FreeDevicePos(devicePos);
                _backend.FreeDeviceTokenId(deviceTokenId);
                g.AdvancePosition(consumed);
            }
        }
        else
        {
            for (int step = 0; step < maxTokens; step++)
            {
                ct.ThrowIfCancellationRequested();
                if (stops.Contains(next)) { stopped = true; break; }
                generated.Add(next);
                onToken?.Invoke(next);
                if (request.IsHalted) { stopped = true; break; }
                next = sampler.Next(_model.ForwardLastLogits(_backend, [next]), generated);
            }
        }

        // Read before detokenizing, so decode time is the token loop alone.
        double decodeMs = clock.Elapsed.TotalMilliseconds - prefillMs;
        return new GenerationResult
        {
            TokenIds = generated,
            Text = _tokenizer.Decode(generated),
            PromptTokens = promptIds.Length,
            ReusedPromptTokens = reused,
            PrefixReuseNote = reuse?.LastReuseNote,
            StoppedOnStopToken = stopped,
            PrefillMilliseconds = prefillMs,
            DecodeMilliseconds = decodeMs,
        };
    }
}
