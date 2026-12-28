using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Engine.Planning.Memory;

/// <summary>Checks the shapes consumed by the standalone DINOv2 encoder on the planner's lazy HF tensors.</summary>
internal static class Dinov2Inventory
{
    internal static Dinov2Preset Validate(IReadOnlyDictionary<string, Tensor> weights, out long maxMlpWidth)
    {
        ArgumentNullException.ThrowIfNull(weights);
        const string patch = "embeddings.patch_embeddings.projection";
        const string registers = "embeddings.register_tokens";
        // FromWeights indexes these markers to select the preset before the exact dimensions are known.
        CheckRank("embeddings.cls_token", 3);
        CheckRank(patch + ".weight", 4);
        CheckRank(registers, 3);
        Dinov2Preset preset = Dinov2Preset.FromWeights(weights);
        int h = preset.HiddenSize;
        Require(patch + ".weight", new(h, 3, preset.PatchSize, preset.PatchSize));
        Require(patch + ".bias", new(h));
        Require("embeddings.cls_token", new(1, 1, h));
        // The encoder adds positions before it inserts registers. The pretraining mask token is unused.
        Require("embeddings.position_embeddings", new(1, 1 + preset.NumPatches, h));
        if (weights.ContainsKey(registers))
            Require(registers, new(1, preset.NumRegisterTokens, h));
        Norm("layernorm");

        maxMlpWidth = 0;
        for (int i = 0; i < preset.NumLayers; i++)
        {
            string p = $"encoder.layer.{i}.";
            if (weights.ContainsKey(p + "attention.q_norm.weight"))
                throw new NotSupportedException($"DINOv2 layer {i} uses Q/K norms requiring RoPE tables unavailable in standalone embedding.");
            Norm(p + "norm1");
            Norm(p + "norm2");
            Linear(p + "attention.attention.query", h, h);
            Linear(p + "attention.attention.key", h, h);
            Linear(p + "attention.attention.value", h, h);
            Linear(p + "attention.output.dense", h, h);
            OptionalScale(p + "layer_scale1.lambda1");
            OptionalScale(p + "layer_scale2.lambda1");

            // Dinov2Layer.Mlp chooses SwiGLU per block and splits its actual input projection in half.
            long rows = preset.IntermediateSize;
            if (weights.TryGetValue(p + "mlp.weights_in.weight", out Tensor? gated))
            {
                if (gated.Shape.Rank != 2 || gated.Shape[0] is <= 0 or > int.MaxValue || gated.Shape[0] % 2 != 0)
                    throw new InvalidDataException($"DINOv2 tensor '{p}mlp.weights_in.weight' cannot split into two equal projections of supported size.");
                rows = gated.Shape[0];
                Linear(p + "mlp.weights_in", rows, h);
                Linear(p + "mlp.weights_out", h, rows / 2);
            }
            else
            {
                Linear(p + "mlp.fc1", rows, h);
                Linear(p + "mlp.fc2", h, rows);
            }
            maxMlpWidth = Math.Max(maxMlpWidth, rows);
        }
        return preset;

        void CheckRank(string key, int rank)
        {
            if (weights.TryGetValue(key, out Tensor? tensor) && tensor.Shape.Rank != rank)
                throw new InvalidDataException($"DINOv2 tensor '{key}' has shape {tensor.Shape}, expected rank {rank}.");
        }

        void Require(string key, TensorShape expected)
        {
            if (!weights.TryGetValue(key, out Tensor? tensor))
                throw new InvalidDataException($"DINOv2 tensor '{key}' is missing.");
            if (tensor.Shape != expected)
                throw new InvalidDataException($"DINOv2 tensor '{key}' has shape {tensor.Shape}, expected {expected}.");
        }

        void Norm(string key)
        {
            Require(key + ".weight", new(h));
            Require(key + ".bias", new(h));
        }

        void Linear(string key, long output, long input)
        {
            Require(key + ".weight", new(output, input));
            Require(key + ".bias", new(output));
        }

        void OptionalScale(string key)
        {
            if (weights.ContainsKey(key)) Require(key, new(h));
        }
    }
}
