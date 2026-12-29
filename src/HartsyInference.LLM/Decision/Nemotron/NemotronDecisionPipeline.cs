using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Decision.Clef;
using HartsyInference.LLM.Ssm;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.LLM.Decision.Nemotron;

/// <summary>NVIDIA Nemotron 3.5 Decision end to end: render each question with the shared state into the checkpoint's prompt, read the Ministral-3
/// trunk (every position sees every other) at the trained readout token, score the question's label tokens with the matching <c>lm_head</c> rows,
/// and answer in the Jev / SystemOne response shape. Prompting follows <c>decision_utils.prepare_decisions</c> of the BF16 release, the answers
/// <c>Question.answer</c> of <c>transformers.decision</c>; both are pinned in <c>tests/python-reference/nemotron_decision_reference.py</c>.</summary>
/// <remarks>Only the default layout, <c>state_sees_own_question</c>, is read: one sequence per question holding the state and that question.
/// The packed layouts (<c>state_sees_no_questions</c>, <c>state_sees_all_questions</c>) need block attention masks and per-block positions, and are refused by name.
/// A read longer than <c>original_max_position_embeddings</c> (16,384) tokens is refused as well (an <see cref="ArgumentException"/>, a 400: the input can never fit), because past that position Ministral 3 scales each query
/// (<c>llama_4_scaling_beta</c>), which the shared attention does not apply.</remarks>
public sealed unsafe class NemotronDecisionPipeline : IDecisionPipeline
{
    private readonly NemotronDecisionConfig _config;
    private readonly GenericTransformer _trunk;
    private readonly NemotronDecisionPrompt _prompt;
    private readonly Tensor _embedding;
    private readonly Tensor _outputHead;
    private readonly IDisposable? _owner;
    private readonly IReadOnlyDictionary<string, Tensor> _weights;
    private int _disposed;

    private NemotronDecisionPipeline(NemotronDecisionConfig config, GenericTransformer trunk, ILlmTokenizer tokenizer, Tensor embedding,
        Tensor outputHead, IDisposable? owner, IReadOnlyDictionary<string, Tensor> weights)
    {
        _weights = weights;
        _config = config;
        _trunk = trunk;
        _prompt = new NemotronDecisionPrompt(config, tokenizer);
        _embedding = embedding;
        _outputHead = outputHead;
        _owner = owner;
    }

    /// <summary>The weights the trunk was loaded from, by name (read by tests that check how a weight is marked).</summary>
    internal IReadOnlyDictionary<string, Tensor> LoadedWeights => _weights;

    /// <summary>Retires this trunk's explicit preload without disturbing other models on the same backend.</summary>
    internal void ReleasePreload(IBackend backend) => backend.FreeWeights(_trunk.EnumerateWeights());

    /// <summary>Opens a release directory (<c>model.safetensors</c>, <c>config.json</c>, <c>decision.json</c>, <c>tokenizer.json</c>). The mixed FP8 / NVFP4
    /// weights are folded by <see cref="CheckpointSource"/> as <paramref name="options"/> say; the default widens NVFP4 groups to F16.</summary>
    public static NemotronDecisionPipeline Open(string directory, CheckpointOpenOptions? options = null)
    {
        string weights = Path.Combine(directory, "model.safetensors");
        string configPath = Path.Combine(directory, "config.json");
        string decisionPath = Path.Combine(directory, "decision.json");
        string tokenizerPath = Path.Combine(directory, "tokenizer.json");
        foreach (string file in new[] { weights, configPath, decisionPath, tokenizerPath })
        {
            if (!File.Exists(file)) throw new FileNotFoundException($"'{directory}' is not a Nemotron Decision release: '{Path.GetFileName(file)}' is missing.", file);
        }
        NemotronDecisionConfig config = NemotronDecisionConfig.FromJson(File.ReadAllText(configPath), File.ReadAllText(decisionPath));
        using FileStream tokenizerStream = File.OpenRead(tokenizerPath);
        GgufTokenizer tokenizer = HfTokenizerJson.LoadByteLevelBpe(tokenizerStream);
        CheckpointSource source = CheckpointSource.Open(weights, options ?? new CheckpointOpenOptions());
        GenericTransformer? trunk = null;
        try
        {
            IReadOnlyDictionary<string, Tensor> w = source.Weights;
            foreach (string key in new[] { "model.embed_tokens.weight", "lm_head.weight", "model.norm.weight" })
            {
                if (!w.ContainsKey(key)) throw new InvalidDataException($"Nemotron Decision checkpoint '{weights}' has no '{key}'.");
            }
            // The 99 per-tensor FP8 projections stay off the native FP8 GEMM, which would round every activation to e4m3 (with the file's static input_scale): that path has not been measured
            // on a card that has it (SM 8.9 and newer), so every device takes the weight-widening route the CPU and the RTX 3060 runs were checked on.
            foreach (Tensor weight in w.Values)
            {
                if (weight.DType == DType.F8E4M3) weight.SkipNativeFp8Gemm = true;
            }
            trunk = GenericTransformer.LoadOwnedHeadless(config.Trunk, w, "model", includeEmbedding: false);
            return new NemotronDecisionPipeline(config, trunk, tokenizer, w["model.embed_tokens.weight"], w["lm_head.weight"], source, w);
        }
        catch
        {
            trunk?.Dispose();
            source.Dispose();
            throw;
        }
    }

    /// <summary>The decision contract the pipeline reads.</summary>
    public NemotronDecisionConfig Config => _config;

    /// <inheritdoc/>
    public string Decide(IBackend backend, string requestJson, CancellationToken cancel = default) => Decide(backend, requestJson, cancel, afterQuestion: null);

    /// <summary><see cref="Decide(IBackend, string, CancellationToken)"/> that reports each question's index once it is scored, so a test can act between two questions.</summary>
    internal string Decide(IBackend backend, string requestJson, CancellationToken cancel, Action<int>? afterQuestion)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        using JsonDocument doc = JsonDocument.Parse(requestJson);
        JsonElement request = doc.RootElement;
        SystemOneQuestion[] questions = SystemOneRequest.Parse(request, _config.SystemOneLimits, out JsonElement state);
        int[] stateIds = _prompt.StateIds(state, cancel);

        // Every question is rendered and measured before the first read, as upstream's prepare_decisions does, so a request that is too long fails at once and not after
        // the early questions have been scored. Ministral 3 scales each query by 1 + beta * ln(1 + floor(position / original_max_position_embeddings)); the shared
        // attention does not, so a read past that position (16,384) would be silently wrong.
        int limit = Math.Min(_config.MaxInputTokens, _config.UnscaledPositions);
        int[][] reads = new int[questions.Length][];
        for (int i = 0; i < questions.Length; i++)
        {
            SystemOneQuestion q = questions[i];
            int[] ids = [.. stateIds, .. _prompt.QuestionIds(q, cancel)];
            if (ids.Length > _config.MaxInputTokens)
                throw new ArgumentException($"{q.Name}: {ids.Length} tokens exceed max_input_tokens={_config.MaxInputTokens}; input is not truncated");
            if (ids.Length > limit)
                throw new ArgumentException($"{q.Name}: a read of {ids.Length} tokens is longer than {limit}, the most this model reads (past it Ministral 3 scales its queries, llama_4_scaling_beta, which this runtime does not apply); shorten the state or the question.");
            reads[i] = ids;
        }
        // A read is scored in one pass and keeps no K/V (NoKvCache). Say now, from the device's free memory, how long a read can be, and not after minutes of work.
        if (reads.Length > 0)
        {
            // A read that could never fit this card, even empty, is the request's fault: refuse it before anything is uploaded.
            int longest = reads.Max(static r => r.Length);
            PrefillMemory.RequireEverFits(backend, _config.Trunk, longest, retainsKv: false, "Nemotron Decision", _trunk.EnumerateWeights());
            // Upload the weights first (idempotent: what is on the device is skipped): the first forward would do it anyway, and the free memory read after it is the room the read really has.
            // A card too small for the weights refuses here, naming the allocation, instead of deep inside the read. Weights a backend still leaves off the device (a lazy preload)
            // come out of the room the read has.
            backend.PreloadWeights(_trunk.EnumerateWeights());
            long pending = PrefillMemory.NotResidentBytes(backend, _trunk.EnumerateWeights());
            if (pending > 0)
            {
                Logs.Info($"[Nemotron Decision] {pending >> 20} MiB of weights are not on the device yet ({backend.GetDeviceMemoryUsage().Describe()}); the first read uploads them.");
            }
            PrefillMemory.Require(backend, _config.Trunk, longest, retainsKv: false, "Nemotron Decision", pending);
        }
        string? model = request.TryGetProperty("model", out JsonElement m) && m.ValueKind == JsonValueKind.String ? m.GetString() : null;
        return DecisionResponse.Write(model, writer =>
        {
            long inputTokens = 0;
            for (int i = 0; i < questions.Length; i++)
            {
                cancel.ThrowIfCancellationRequested();
                SystemOneQuestion q = questions[i];
                float[] logits = Score(backend, reads[i], q, cancel);
                inputTokens += reads[i].Length;
                writer.WritePropertyName(q.Name);
                NemotronDecisionAnswers.Write(writer, q, DecisionMath.Softmax(logits, _config.Temperature[q.Type]));
                afterQuestion?.Invoke(i);
            }
            return inputTokens;
        });
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _trunk.Dispose();
        _owner?.Dispose();
    }

    /// <summary>Final hidden states of the last position of <paramref name="ids"/>, then the label rows of <c>lm_head</c> dotted with it.</summary>
    internal float[] Score(IBackend backend, int[] ids, SystemOneQuestion q, CancellationToken cancel = default)
    {
        int hidden = _config.Trunk.HiddenSize;
        using Tensor embeds = new(new TensorShape(1, ids.Length, hidden), DType.F32);
        for (int s = 0; s < ids.Length; s++)
        {
            if ((uint)ids[s] >= (uint)_config.Trunk.VocabSize) throw new ArgumentOutOfRangeException(nameof(ids), $"Token id {ids[s]} is outside the vocabulary.");
            Qwen35Model.CopyEmbeddingRow(_embedding, ids[s], hidden, (float*)embeds.DataPointer + (long)s * hidden);
        }
        // One read that is never continued: no K/V is kept per layer (4.5 GB at 16,384 tokens).
        using NoKvCache cache = new(_config.Trunk.NumLayers);
        using Tensor states = _trunk.ForwardEmbeds(backend, embeds, ids.Length, 0, cache, applyFinalNorm: true, cancel: cancel);
        ReadOnlySpan<float> last = states.AsReadOnlySpan<float>().Slice((ids.Length - 1) * hidden, hidden);
        int[] codes = _prompt.Labels(q.Type);
        float[] logits = new float[q.Options.Length];
        float[] row = new float[hidden];
        for (int i = 0; i < logits.Length; i++)
        {
            fixed (float* dst = row)
            {
                Qwen35Model.CopyEmbeddingRow(_outputHead, codes[i], hidden, dst);
            }
            double sum = 0;
            for (int j = 0; j < hidden; j++) sum += (double)row[j] * last[j];
            logits[i] = (float)sum;
        }
        return logits;
    }
}
