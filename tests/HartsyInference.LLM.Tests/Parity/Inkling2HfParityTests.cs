using System.Runtime.InteropServices;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Checks the release's model.llm tensor layout against the F32 Transformers oracle in dump_inkling2_tiny.py.</summary>
public sealed class Inkling2HfParityTests
{
    [Fact]
    public void NativeCheckpointRemappingMatchesTransformersLogits()
    {
        string root = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Inkling2");
        int[] tokens = [1, 8, 15, 4, 12, 20, 8, 10, 6, 3, 4, 2];
        // Only the dimensions and loop schedule come from the GGUF fixture. All weights use native names and layouts.
        using GgufLoader header = new();
        header.Load(Path.Combine(root, "tiny.gguf"));
        Inkling2Config config = Inkling2Config.FromGguf(header.Metadata);
        using SafeTensorsLoader checkpoint = new();
        checkpoint.Load(Path.Combine(root, "tiny-hf.safetensors"));
        using CpuBackend backend = new();
        HashSet<Tensor> owned = new(ReferenceEqualityComparer.Instance);
        try
        {
            Dictionary<string, Tensor> weights = Inkling2HfWeights.Map(checkpoint.GetAllTensors(), owned, config);
            using Inkling2Transformer decoder = new(config, weights, backend);
            using ISequenceState state = decoder.CreateSequenceState(new SequenceStateOptions(tokens.Length));
            using Tensor hidden = decoder.Prefill(new PrefillChunk(tokens, 0), state);
            using Tensor logits = decoder.ProjectLogits(hidden, tokens.Length);
            Assert.Equal(new TensorShape(1, tokens.Length, 29), logits.Shape);
            ReadOnlySpan<float> actual = logits.AsReadOnlySpan<float>();
            ReadOnlySpan<float> expected = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(Path.Combine(root, "logits.f32")));
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++)
            {
                float error = MathF.Abs(expected[i] - actual[i]);
                Assert.True(error < 0.00005f, $"Logit error {error:G8} at token {i / 29}, column {i % 29}.");
            }
        }
        finally
        {
            foreach (Tensor tensor in owned) tensor.Dispose();
        }
    }
}
