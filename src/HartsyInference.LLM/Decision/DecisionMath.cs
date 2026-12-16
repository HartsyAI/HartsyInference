namespace HartsyInference.LLM.Decision;

/// <summary>The arithmetic every typed-decision model shares.</summary>
internal static class DecisionMath
{
    /// <summary>Softmax of <paramref name="logits"/> divided by <paramref name="temperature"/>, in double.</summary>
    internal static double[] Softmax(IReadOnlyList<float> logits, double temperature = 1.0)
    {
        double max = double.NegativeInfinity;
        foreach (float l in logits) max = Math.Max(max, l / temperature);
        double[] p = new double[logits.Count];
        double sum = 0;
        for (int i = 0; i < p.Length; i++)
        {
            p[i] = Math.Exp(logits[i] / temperature - max);
            sum += p[i];
        }
        for (int i = 0; i < p.Length; i++) p[i] /= sum;
        return p;
    }
}
