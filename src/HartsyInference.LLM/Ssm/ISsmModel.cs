using HartsyInference.Core.Backends;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Ssm;

/// <summary>Optional capability: SSM models whose seq=1 decode step is fully device-side and graph-capturable (currently Qwen3.5); the pipeline runs greedy decode as capture + replay.</summary>
public interface ISsmGraphDecodable
{
    (HartsyInference.Core.Tensors.Tensor cos, HartsyInference.Core.Tensors.Tensor sin, HartsyInference.Core.Tensors.Tensor embed)
        EnsureGraphDecodeResident(HartsyInference.Core.Backends.IBackend backend, int minCapacity);
    void ForwardGraphDecodeStep(HartsyInference.Core.Backends.IBackend backend,
        HartsyInference.Core.Tensors.Tensor embedTable, HartsyInference.Core.Tensors.Tensor cosTable,
        HartsyInference.Core.Tensors.Tensor sinTable, ulong devicePos, ulong deviceTokenId);
    void AdvancePosition(int tokens);
    int CurrentPosition { get; }

    /// <summary>Whether the fully-device graph-capture decode path is currently usable; default true, but a model returns false when a configuration can't be captured (e.g. Qwen3.5-MoE's host-side top-k expert routing) so the pipeline falls back to eager decode.</summary>
    bool GraphDecodeReady => true;

    /// <summary>Drops what <see cref="EnsureGraphDecodeResident"/> built when the device would not keep it, so a pipeline that decodes eagerly instead holds no copy of it.</summary>
    void ReleaseGraphDecodeTables() { }
}

/// <summary>Common shape of the recurrent (non-transformer) decoder models — <see cref="MambaModel"/>, <see cref="Mamba2Model"/>, <see cref="RwkvModel"/>, <see cref="Rwkv7Model"/> — so <see cref="SsmLanguageModel"/> and <see cref="SsmGenerationPipeline"/> can drive any of them uniformly.</summary>
public interface ISsmModel : IDisposable
{
    int VocabSize { get; }

    /// <summary>The most tokens one sequence (prompt and reply) may hold; a model with no fixed window reports <see cref="int.MaxValue"/>.</summary>
    int ContextWindow => int.MaxValue;

    /// <summary>The context the checkpoint declares, for messages; at least <see cref="ContextWindow"/> unless the engine holds less.</summary>
    int DeclaredContext => ContextWindow;

    /// <summary>The GGUF metadata (for building the tokenizer + chat template the same way a transformer model does).</summary>
    GgufMetadata Metadata { get; }

    /// <summary>All weight tensors, for <see cref="HartsyInference.Core.Backends.IBackend.PreloadWeights"/> — without residency every SSM step re-uploads its weights over PCIe (measured: 10.4 s of H2D in a 32-token qwen3.5 run); default empty (models that haven't wired it keep lazy behavior).</summary>
    IEnumerable<HartsyInference.Core.Tensors.Tensor> EnumerateWeights() => [];

    /// <summary>Zeroes every layer's carried recurrent state; call before the first <see cref="ForwardLastLogits"/> of a new generation, since the model instance is reused across unrelated chat turns via the provider's device slot.</summary>
    void ResetState();

    /// <summary>Makes room for a generation from a prompt of <paramref name="promptTokens"/> tokens that may go on for <paramref name="replyTokens"/> more, on <paramref name="backend"/>; call after <see cref="ResetState"/>, before the prefill.
    /// Models whose carried state does not grow with the context (the default) ignore it.</summary>
    void ReserveContext(int promptTokens, int replyTokens, IBackend backend) { }

    /// <summary>Runs the stack over <paramref name="ids"/> — the NEW tokens since the last call — advancing each layer's carried recurrent state, and returns the next-token logits (last position); true O(1)-per-decode-step since the state itself is the fixed-size summary, unlike a transformer's growing KV cache.</summary>
    float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids);

    /// <summary><see cref="ForwardLastLogits(IBackend, IReadOnlyList{int})"/> that a model running a long prompt in passes may stop between them
    /// when <paramref name="cancel"/> is set (Qwen4); the default checks it once, before the call.</summary>
    float[] ForwardLastLogits(IBackend backend, IReadOnlyList<int> ids, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        return ForwardLastLogits(backend, ids);
    }
}
