using HartsyInference.Core.Backends;
using HartsyInference.LLM.Generation;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Adapts a loaded Qwen4 model to <see cref="IGenerationModel"/> for the shared pipeline.</summary>
/// <remarks>Full recompute: the trunk has no key/value cache here, so each append reruns it over the committed ids and keeps the new rows.
/// The replay state holds only the ids. Text only; image input is refused by name. Not thread-safe: run one sequence at a time.</remarks>
public sealed class Qwen4GenerationModel : HostReplayGenerationModel
{
    private readonly Qwen4Model _model;
    private readonly Qwen4Config _cfg;

    /// <param name="model">The loaded model; this adapter takes ownership.</param>
    /// <param name="outputBackend">Backend the model runs on. The hidden and logits tensors it returns are host tensors whatever the backend.</param>
    /// <param name="maxTokens">The longest sequence the model was loaded for.</param>
    public Qwen4GenerationModel(Qwen4Model model, IBackend outputBackend, int maxTokens)
        : base("Qwen4", Required(model).Config.VocabSize, model.Config.HiddenSize, model.Config.NumLayers, outputBackend, maxTokens, "Qwen4",
            "The Qwen4 text path takes text tokens only; image input is not built yet.", batchDecode: false)
    {
        _model = model;
        _cfg = model.Config;
    }

    private static Qwen4Model Required(Qwen4Model model)
    {
        ArgumentNullException.ThrowIfNull(model);
        return model;
    }

    /// <summary>The ids the sequence holds. Full recompute keeps no per-layer state, so the size is the id list.</summary>
    public override long EstimateSequenceBytes(int contextTokens) => (long)contextTokens * sizeof(int);

    /// <inheritdoc />
    protected override HostReplaySequenceState CreateReplayState(int capacity)
    {
        List<int> history = [];
        int width = _cfg.HiddenSize;
        return new HostReplaySequenceState(capacity, width,
            (tokens, hidden) =>
            {
                int start = history.Count;
                history.AddRange(tokens.ToArray());
                float[] rows = _model.Hidden(history.ToArray());
                rows.AsSpan(start * width, tokens.Length * width).CopyTo(hidden);
            },
            history.Clear);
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
