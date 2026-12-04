namespace HartsyInference.LLM.Qwen4;

/// <summary>
/// The sparse indexer of the Qwen4 reference (prefill, at transformers c7dbc44): <c>Qwen4MoeTextQSAIndexer</c> and
/// <c>select_compression_indices</c> with <c>include_tail=True</c>. Each query keeps the top <c>indexer_budget / compress</c>
/// complete groups of <c>compress</c> tokens (scored by the summed ReLU of its indexer heads against the group's mean key),
/// plus the tail tokens of its own incomplete group.
/// </summary>
public sealed partial class Qwen4ReferenceModel
{
    /// <summary>Visibility of key <c>j</c> to query <c>t</c> on a full-attention layer (<c>[T, T]</c>; only <c>j &lt;= t</c> can be set).</summary>
    private bool[,] IndexerVisibility(float[] h, int T, int layer)
    {
        string ip = Prefix + $"layers.{layer}.self_attn.indexer.";
        int Hi = _cfg.IndexerHeads, Di = _cfg.IndexerHeadDim, R = _cfg.RotaryDim, G = _cfg.IndexerCompressRatio;
        float[] qkW = _w[ip + "index_qk_proj.weight"];   // [(Hi + 1) * Di, d]: Hi query heads, then one shared key head
        float[] qNorm = _w[ip + "q_layernorm.weight"], kNorm = _w[ip + "k_layernorm.weight"];
        int outDim = (Hi + 1) * Di;

        float[] q = new float[T * Hi * Di], k = new float[T * Di];
        float[] qk = new float[outDim];
        for (int t = 0; t < T; t++)
        {
            MatVecRows(qkW, outDim, _d, h.AsSpan(t * _d, _d), qk);
            Array.Copy(qk, 0, q, t * Hi * Di, Hi * Di);
            Array.Copy(qk, Hi * Di, k, t * Di, Di);
        }
        RmsNormHeads(q, T * Hi, Di, qNorm);

        // Partial rotary with the main model's frequencies (text positions 0..T-1), rotate-half on the first R dims.
        int half = R / 2;
        float[] invFreq = new float[half];
        for (int j = 0; j < half; j++) invFreq[j] = (float)(1.0 / Math.Pow(_cfg.RopeTheta, 2.0 * j / R));
        for (int t = 0; t < T; t++)
            for (int j = 0; j < half; j++)
            {
                float ang = t * invFreq[j];
                float cs = MathF.Cos(ang), sn = MathF.Sin(ang);
                for (int hh = 0; hh < Hi; hh++) RotatePair(q, (t * Hi + hh) * Di, j, half, cs, sn);
            }

        // Pooled keys: mean of the raw key over each complete group, k_layernorm, then rope at the group's first token.
        int groups = T / G;
        float[] keys = new float[groups * Di];
        for (int g = 0; g < groups; g++)
            for (int c = 0; c < Di; c++)
            {
                float s = 0;
                for (int o = 0; o < G; o++) s += k[(g * G + o) * Di + c];
                keys[g * Di + c] = s / G;
            }
        RmsNormHeads(keys, groups, Di, kNorm);
        for (int g = 0; g < groups; g++)
            for (int j = 0; j < half; j++)
            {
                float ang = g * G * invFreq[j];
                RotatePair(keys, g * Di, j, half, MathF.Cos(ang), MathF.Sin(ang));
            }

        // Selection per query: top budget/G complete groups by score, then the tail of the incomplete group.
        int budgetGroups = _cfg.IndexerBudget / G;
        float scale = 1f / MathF.Sqrt(Di);
        bool[,] visible = new bool[T, T];
        for (int t = 0; t < T; t++)
        {
            int complete = (t + 1) / G;   // complete groups whose tokens all lie at or before t
            float[] score = new float[complete];
            for (int g = 0; g < complete; g++)
            {
                float s = 0;
                for (int hh = 0; hh < Hi; hh++)
                {
                    float dot = 0;
                    for (int c = 0; c < Di; c++) dot += q[(t * Hi + hh) * Di + c] * keys[g * Di + c];
                    s += MathF.Max(dot, 0f);
                }
                score[g] = s * scale;
            }
            foreach (int g in Enumerable.Range(0, complete).OrderByDescending(g => score[g]).Take(budgetGroups))
                for (int o = 0; o < G; o++) visible[t, g * G + o] = true;
            for (int j = 0; j < G - 1; j++)
            {
                int tok = complete * G + j;
                if (tok <= t) visible[t, tok] = true;
            }
        }
        return visible;
    }
}
