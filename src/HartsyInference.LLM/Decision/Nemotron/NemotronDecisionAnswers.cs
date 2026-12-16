using System.Text.Json;

namespace HartsyInference.LLM.Decision.Nemotron;

/// <summary>Option probabilities and the answer objects of <c>Question.answer</c> in <c>transformers.decision</c> (also what the checkpoint's
/// <c>decode_decision</c> returns).</summary>
internal static class NemotronDecisionAnswers
{
    /// <summary>Softmax of <paramref name="logits"/> divided by <paramref name="temperature"/>.</summary>
    internal static double[] Probabilities(float[] logits, double temperature)
    {
        double max = logits.Max() / temperature;
        double[] p = [.. logits.Select(l => Math.Exp(l / temperature - max))];
        double sum = p.Sum();
        return [.. p.Select(v => v / sum)];
    }

    /// <summary>Writes the answer object of <paramref name="q"/>: a boolean gives the probability of <c>true</c>; a choice its best option, a confidence rescaled so
    /// uniform is 0, and every probability; a score the expected level, the levels' descriptions, a confidence from the distance to the best level, and every probability.</summary>
    internal static void Write(Utf8JsonWriter w, NemotronDecisionQuestion q, double[] probabilities)
    {
        int n = probabilities.Length;
        int best = 0;
        for (int i = 1; i < n; i++)
        {
            if (probabilities[i] > probabilities[best]) best = i;
        }
        w.WriteStartObject();
        w.WriteString("type", q.Type);
        if (q.Type == "noul")
        {
            w.WriteNumber("noul", probabilities[1]);
        }
        else if (q.Type == "choice")
        {
            w.WriteString("choice", q.Options[best]);
            w.WriteNumber("confidence", n == 1 ? 1.0 : Math.Max(0.0, (probabilities[best] - 1.0 / n) / (1 - 1.0 / n)));
            WriteProbabilities(w, q, probabilities);
        }
        else
        {
            double distance = 0, uniform = 0, score = 0;
            for (int level = 0; level < n; level++)
            {
                distance += probabilities[level] * Math.Abs(level - best);
                uniform += Math.Abs(level - (n - 1) / 2.0);
                score += level * probabilities[level];
            }
            uniform /= n;
            w.WriteNumber("score", score);
            w.WritePropertyName("legend");
            w.WriteStartObject();
            for (int i = 0; i < n; i++)
            {
                w.WritePropertyName(q.Options[i]);
                q.Descriptions[i].WriteTo(w);
            }
            w.WriteEndObject();
            w.WriteNumber("confidence", n == 1 ? 1.0 : Math.Max(0.0, 1 - distance / uniform));
            WriteProbabilities(w, q, probabilities);
        }
        w.WriteEndObject();
    }

    private static void WriteProbabilities(Utf8JsonWriter w, NemotronDecisionQuestion q, double[] probabilities)
    {
        w.WritePropertyName("probabilities");
        w.WriteStartObject();
        for (int i = 0; i < probabilities.Length; i++)
        {
            w.WriteNumber(q.Options[i], probabilities[i]);
        }
        w.WriteEndObject();
    }
}
