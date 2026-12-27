using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Embeddings;

namespace HartsyInference.Engine.Services;

/// <summary>Decoder-LLM-backed text embeddings (Qwen3-Embedding, gte-Qwen2, e5-mistral, LLM2Vec, …) — reuses the same GGUF-loading + tokenizer pipeline chat models use, via <see cref="DecoderEmbeddingModel"/>. BERT-family encoders (bge/gte/nomic) are NOT wired here: they need a WordPiece tokenizer this service doesn't have (<see cref="HartsyInference.LLM.Embeddings.BertEmbeddingModel"/> exists but isn't reachable from any service yet) — a separate, later scope.</summary>
public sealed class EmbeddingService : IEmbeddingService, IDisposable
{
    private readonly InferenceEngine _engine;
    private readonly Func<string, IDecoder> _load;
    private readonly Dictionary<string, IDecoder> _models = new(StringComparer.OrdinalIgnoreCase);
    // One primary backend per engine. Keep the model alive and the backend exclusive across the entire batch.
    private readonly SemaphoreSlim _execution = new(1, 1);

    /// <summary>Creates the service bound to its owning engine.</summary>
    internal EmbeddingService(InferenceEngine engine)
        : this(engine, static path => new Decoder(DecoderEmbeddingModel.Load(path)))
    {
    }

    internal EmbeddingService(InferenceEngine engine, Func<string, IDecoder> load)
    {
        _engine = engine;
        _load = load;
    }

    /// <inheritdoc/>
    public async Task<EmbeddingResult> GenerateAsync(ModelSpec spec, EmbeddingRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(request);
        if (request.Input.Count == 0)
            throw new ArgumentException("No input strings supplied to embed.", nameof(request));
        cancel.ThrowIfCancellationRequested();
        MemoryPolicy? memory = request.Memory?.Snapshot();
        await _execution.WaitAsync(cancel).ConfigureAwait(false);
        try
        {
            cancel.ThrowIfCancellationRequested();
            PrimaryModelAdmission.Validate(_engine, Modality.Embedding, memory);
            if (VisionService.DinoEmbedding(spec) is string dino)
                throw new ArgumentException($"{dino} embeds images only. Use hartsy vision with --mode embed or /v1/native/vision with mode Embed.");
            string? path = spec.LocalPath;
            if (string.IsNullOrEmpty(path))
            {
                throw new HartsyInferenceException(
                    $"No checkpoint found for model '{spec.Requested}'. Pass a .gguf file via the model spec " +
                    $"(looked under '{RepoPaths.ModelsRoot()}').");
            }

            IBackend backend = _engine.Backend;
            // The engine drains this service before taking its teardown gate. Acquire the device last, as in restore.
            using IDisposable device = await DeviceGate.AcquireAsync(backend, cancel).ConfigureAwait(false);
            cancel.ThrowIfCancellationRequested();
            IDecoder model = GetOrLoad(path, cancel);
            float[][] vectors = new float[request.Input.Count][];
            int totalTokens = 0;
            for (int i = 0; i < request.Input.Count; i++)
            {
                cancel.ThrowIfCancellationRequested();
                (float[] vector, int tokens) = model.Encode(backend, request.Input[i]);
                vectors[i] = vector;
                totalTokens += tokens;
            }
            cancel.ThrowIfCancellationRequested();
            return new EmbeddingResult { Vectors = vectors, Dimensions = model.Hidden, TotalTokens = totalTokens };
        }
        finally
        {
            _execution.Release();
        }
    }

    private IDecoder GetOrLoad(string path, CancellationToken cancel)
    {
        if (_models.TryGetValue(path, out IDecoder? cached)) return cached;
        IDecoder model = _load(path);
        try
        {
            cancel.ThrowIfCancellationRequested();
            _models.Add(path, model);
            return model;
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Free memory and backend switches release this cache, then reuse the same service and semaphore.</summary>
    public void Dispose()
    {
        _execution.Wait();
        try
        {
            List<Exception>? failures = null;
            foreach (IDecoder model in _models.Values)
            {
                try { model.Dispose(); }
                catch (Exception error) { (failures ??= []).Add(error); }
            }
            _models.Clear();
            if (failures is not null) throw new AggregateException("Failed to release one or more embedding models.", failures);
        }
        finally
        {
            _execution.Release();
        }
    }

    internal interface IDecoder : IDisposable
    {
        int Hidden { get; }
        (float[] Vector, int Tokens) Encode(IBackend backend, string input);
    }

    private sealed class Decoder(DecoderEmbeddingModel model) : IDecoder
    {
        public int Hidden => model.Hidden;

        public (float[] Vector, int Tokens) Encode(IBackend backend, string input)
        {
            int[] ids = model.Tokenizer.EncodeOrdinary(input);
            // The model pools whichever token is literally LAST in ids -- append EOS (when the tokenizer has
            // one) so that IS the pooled position, matching the reference convention (its tokenizer appends EOS
            // before pooling that same last position). Dropping this silently pools the last real content token
            // instead and diverges from the reference — see the embeddings correctness test for the real check.
            if (model.Tokenizer.EosId is { } eos)
            {
                int[] withEos = new int[ids.Length + 1];
                Array.Copy(ids, withEos, ids.Length);
                withEos[ids.Length] = eos;
                ids = withEos;
            }
            return (model.Encode(backend, ids), ids.Length);
        }

        public void Dispose() => model.Dispose();
    }
}
