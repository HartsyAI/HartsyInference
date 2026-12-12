using HartsyInference.Core.Backends;
using HartsyInference.LLM.Generation;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Adapts a loaded Qwen4 model to <see cref="IGenerationModel"/> for the shared pipeline.</summary>
/// <remarks>Cached decode: each sequence carries its per-layer state (keys and values, the indexer's keys, the Gated DeltaNet conv and recurrent
/// state, the PLE history), so an append costs its new rows only. A prefill takes token ids only: an embeddings override is refused by name,
/// since image rows need M-RoPE positions (see <see cref="GreedyWithImages"/>). Not thread-safe: run one sequence at a time.</remarks>
public sealed class Qwen4GenerationModel : HostReplayGenerationModel
{
    private readonly Qwen4Model _model;
    private readonly Qwen4Config _cfg;

    /// <param name="model">The loaded model; this adapter takes ownership.</param>
    /// <param name="outputBackend">Backend the model runs on. The hidden and logits tensors it returns are host tensors whatever the backend.</param>
    /// <param name="maxTokens">The longest sequence the model was loaded for.</param>
    public Qwen4GenerationModel(Qwen4Model model, IBackend outputBackend, int maxTokens)
        : base("Qwen4", Required(model).Config.VocabSize, model.Config.HiddenSize, model.Config.NumLayers, outputBackend, maxTokens, "Qwen4",
            "The Qwen4 host reference prefills token ids only: image rows need M-RoPE positions, which an embeddings override does not carry. "
            + "Image input runs through GreedyWithImages, or on the Text path through the qwen4exp GGUF with its mmproj sidecar.",
            batchDecode: false)
    {
        _model = model;
        _cfg = model.Config;
    }

    private static Qwen4Model Required(Qwen4Model model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return model;
    }

    /// <summary>The carried state of a sequence of <paramref name="contextTokens"/> tokens (see <see cref="Qwen4Model.EstimateStateBytes"/>).</summary>
    public override long EstimateSequenceBytes(int contextTokens) => _model.EstimateStateBytes(contextTokens);

    /// <inheritdoc />
    protected override HostReplaySequenceState CreateReplayState(int capacity)
    {
        Qwen4DecodeState state = _model.NewState();
        int width = _cfg.HiddenSize;
        return new HostReplaySequenceState(capacity, width,
            (tokens, hidden) => _model.Advance(state, tokens.ToArray(), null).AsSpan().CopyTo(hidden),
            () =>
            {
                // The step graphs captured against the old state are freed with it, not at the next step.
                _model.ReleaseStepGraphs(state);
                state.Dispose();
                state = _model.NewState();
            },
            () =>
            {
                _model.ReleaseStepGraphs(state);
                state.Dispose();
            });
    }

    /// <inheritdoc />
    protected override void ProjectRows(ReadOnlySpan<float> hidden, int rows, Span<float> logits) =>
        _model.Project(hidden.ToArray(), rows).AsSpan().CopyTo(logits);

    /// <summary>Greedy continuation of an image prompt: the placeholder rows take <paramref name="imageRows"/> and the M-RoPE positions of
    /// <paramref name="grids"/> (see <see cref="Qwen4VisionDecode"/>). The shared pipeline's prefill still refuses embeddings, so this is the image path's entry point.</summary>
    public int[] GreedyWithImages(int[] prompt, int imageTokenId, float[] imageRows, Core.Rope.MRopeImageGrid[] grids, int maxNewTokens) =>
        Qwen4VisionDecode.Greedy(_model, prompt, imageTokenId, imageRows, grids, maxNewTokens);

    /// <inheritdoc />
    protected override void DisposeModel() => _model.Dispose();
}
