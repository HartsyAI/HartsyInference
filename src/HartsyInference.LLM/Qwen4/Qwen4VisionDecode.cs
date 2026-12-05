using HartsyInference.Core.Rope;
using HartsyInference.LLM.Sampling;

namespace HartsyInference.LLM.Qwen4;

/// <summary>Greedy decoding of an image prompt on the Qwen4 trunk. Full recompute per token (the host trunk keeps no cache), so each step reruns the
/// prompt, its image rows and its M-RoPE positions, and appends the chosen token at the next text position on all three axes.</summary>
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

        int[] start = MRopePositions.Build(prompt, imageTokenId, grids, out int nextPosition);
        int n = prompt.Length;
        List<int> ids = [.. prompt];
        List<int>[] axes = [new List<int>(n + maxNewTokens), new List<int>(n + maxNewTokens), new List<int>(n + maxNewTokens)];
        for (int a = 0; a < 3; a++)
            for (int i = 0; i < n; i++) axes[a].Add(start[a * n + i]);

        // The greedy preset of the shared sampler chain (the same chain the text path draws from), not a private argmax.
        SamplerChain sampler = SamplerChain.FromOptions(SamplingOptions.GreedyPreset, null, model.Config.VocabSize);
        int[] generated = new int[maxNewTokens];
        for (int step = 0; step < maxNewTokens; step++)
        {
            int T = ids.Count;
            int[] positions = new int[3 * T];
            for (int a = 0; a < 3; a++) axes[a].CopyTo(positions, a * T);
            float[] rows = model.HiddenWithImages([.. ids], imageTokenId, imageRows, positions);
            float[] last = rows.AsSpan((T - 1) * hidden, hidden).ToArray();
            float[] logits = model.Project(last, 1);
            int next = sampler.Next(logits, ids);
            generated[step] = next;
            ids.Add(next);
            for (int a = 0; a < 3; a++) axes[a].Add(nextPosition);
            nextPosition++;
        }
        return generated;
    }
}
