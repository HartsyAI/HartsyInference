using System.Text.Json;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Models.Dexter1;

namespace HartsyInference.LLM.Tests.Dexter1;

/// <summary>Runs the heads of <c>Fixtures/Dexter1/dexter_reference.json</c> (upstream's <c>HeadsOnly</c> on random weights and hidden states, see
/// <c>tools/parity/dump_dexter_reference.py</c>) on a backend and reports the largest differences from upstream.</summary>
internal static class DexterHeadsReference
{
    /// <summary>Largest absolute differences from upstream: patch scores, status probabilities, gesture logits, pointer x and y.</summary>
    internal readonly record struct Differences(float Scores, float Status, float Gesture, float Pointer);

    /// <summary>The heads on <paramref name="backend"/>, with their weights preloaded through <see cref="DexterHeads.Weights"/>.</summary>
    internal static Differences Run(IBackend backend)
    {
        JsonElement reference = DexterUpstreamParityTests.Reference.RootElement.GetProperty("heads");
        int hidden = reference.GetProperty("hidden_size").GetInt32(), attn = reference.GetProperty("attention_size").GetInt32();
        List<Tensor> owned = [];
        try
        {
            Tensor Make(float[] values, params long[] shape)
            {
                Tensor tensor = new(new TensorShape(shape), DType.F32);
                values.CopyTo(tensor.AsSpan<float>());
                owned.Add(tensor);
                return tensor;
            }
            Dictionary<string, Tensor> weights = [];
            foreach (JsonProperty weight in reference.GetProperty("weights").EnumerateObject())
            {
                weights[$"model.{weight.Name}"] = Make(DexterUpstreamParityTests.Floats(weight.Value.GetProperty("values")),
                    weight.Value.GetProperty("shape").EnumerateArray().Select(e => e.GetInt64()).ToArray());
            }
            // The state projection is not part of upstream's HeadsOnly; it carries arbitrary weights here and is not read.
            weights["model.state_proj.weight"] = Make(new float[hidden * 5], hidden, 5);
            weights["model.state_proj.bias"] = Make(new float[hidden], hidden);
            DexterConfig config = DexterPrefixLayoutTests.Tiny with { PointerHiddenSize = attn };
            using DexterHeads heads = new(config, hidden, weights);
            (DexterPrefixLayout layout, _) = DexterUpstreamParityTests.Build(DexterUpstreamParityTests.Layout("tiny"));
            Tensor states = Make(DexterUpstreamParityTests.Floats(reference.GetProperty("hidden")), layout.Length, hidden);
            backend.PreloadWeights(heads.Weights);
            try
            {
                DexterHeadReadout read = heads.Read(backend, states, layout);
                DexterHeads.PatchScores scored = heads.Score(backend, states, layout, layout.Length - 2, 2);
                float[] pointer = DexterUpstreamParityTests.Floats(reference.GetProperty("pointer_xy"));
                return new Differences(
                    Worst(DexterUpstreamParityTests.Floats(reference.GetProperty("patch_scores")), scored.Scores),
                    Worst(DexterUpstreamParityTests.Floats(reference.GetProperty("status_probabilities")), read.StatusProbabilities),
                    Worst(DexterUpstreamParityTests.Floats(reference.GetProperty("gesture_logits")), read.GestureLogits),
                    Worst(pointer, [read.PointerX, read.PointerY]));
            }
            finally
            {
                backend.FreeWeights(heads.Weights);
            }
        }
        finally
        {
            foreach (Tensor tensor in owned)
            {
                tensor.Dispose();
            }
        }
    }

    private static float Worst(float[] expected, float[] actual)
    {
        if (expected.Length != actual.Length)
        {
            throw new InvalidOperationException($"Expected {expected.Length} values, got {actual.Length}.");
        }
        float worst = 0f;
        for (int i = 0; i < expected.Length; i++)
        {
            worst = MathF.Max(worst, MathF.Abs(expected[i] - actual[i]));
        }
        return worst;
    }
}
