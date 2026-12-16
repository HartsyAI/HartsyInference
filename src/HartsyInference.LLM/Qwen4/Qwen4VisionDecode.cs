using HartsyInference.Core.Rope;
using HartsyInference.LLM.Sampling;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Greedy decoding of an image prompt on the Qwen4 trunk. The prompt and its image rows run once into a carried state; each new token
/// then runs alone, at the text position the image run left (<see cref="Qwen4DecodeState.PositionDelta"/>).</summary>
public static class Qwen4VisionDecode
{
    /// <summary>Returns the <paramref name="maxNewTokens"/> greedy continuation ids of an image prompt.</summary>
    /// <param name="model">The loaded Qwen4 model.</param>
    /// <param name="prompt">The prompt ids, with one <paramref name="imageTokenId"/> per image row.</param>
    /// <param name="imageTokenId">The placeholder id.</param>
    /// <param name="imageRows">The image feature rows, <c>[placeholders, hidden]</c> host F32, in placeholder order.</param>
    /// <param name="grids">The merged grid of each image, in order (see <see cref="MRopePositions.Build"/>).</param>
    /// <param name="maxNewTokens">How many tokens to decode.</param>
    public static int[] Greedy(Qwen4Model model, int[] prompt, int imageTokenId, float[] imageRows, MRopeImageGrid[] grids, int maxNewTokens)
    {
        ArgumentNullException.ThrowIfNull(model);
        ArgumentNullException.ThrowIfNull(prompt);
        ArgumentNullException.ThrowIfNull(grids);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxNewTokens);
        int hidden = model.Config.HiddenSize;
        int[] positions = MRopePositions.Build(prompt, imageTokenId, grids, out _);

        // The greedy preset of the shared sampler chain (the same chain the text path draws from), not a private argmax.
        SamplerChain sampler = SamplerChain.FromOptions(SamplingOptions.GreedyPreset, null, model.Config.VocabSize);
        List<int> ids = [.. prompt];
        int[] generated = new int[maxNewTokens];
        using Qwen4DecodeState state = model.NewState();
        try
        {
            float[] rows = model.AdvanceWithImages(state, prompt, imageTokenId, imageRows, positions);
            float[] last = rows.AsSpan((prompt.Length - 1) * hidden, hidden).ToArray();
            for (int step = 0; step < maxNewTokens; step++)
            {
                int next = sampler.Next(model.Project(last, 1), ids);
                generated[step] = next;
                ids.Add(next);
                if (step + 1 < maxNewTokens) last = model.Advance(state, [next], null);
            }
            return generated;
        }
        finally
        {
            // The decode steps may capture step graphs against this one-off state; they go with it rather than wait for the next step.
            model.ReleaseStepGraphs(state);
        }
    }
}
