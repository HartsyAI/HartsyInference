using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

/// <summary>Stream original Wan umT5 encoder weights one layer at a time and read only the requested embedding rows.</summary>
internal static class PixRendererText
{
    private const int Dim = 4096;
    private const int Vocabulary = 256384;

    /// <summary>Encode an unweighted text prompt into owned F32 rows. The renderer pads after the final norm.</summary>
    internal static Tensor Encode(IBackend backend, string path, string prompt, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        using T5Tokenizer tokenizer = T5Tokenizer.CreateUmt5(512, SentencePieceIdOptions.HuggingFaceFast);
        int[] tokens = tokenizer.Encode(PythonTextClean.PromptClean(prompt));
        int length = Array.IndexOf(tokens, 1) + 1;
        if (length == 0)
            throw new InvalidDataException("Missing end token in umT5 prompt.");
        using ShardedSafeTensorSet file = ShardedSafeTensorSet.OpenFiles([path]);
        if (file.Inventory.Count != 242)
            throw new InvalidDataException("Expected the original Wan umT5 encoder repacked as safetensors.");
        Require(file, "token_embedding.weight", new TensorShape(Vocabulary, Dim));
        using Tensor rows = new(new TensorShape(1, length, Dim), DType.BF16);
        Span<ushort> data = rows.AsSpan<ushort>();
        for (int i = 0; i < length; i++)
        {
            if ((uint)tokens[i] >= Vocabulary)
                throw new InvalidDataException("umT5 token outside the embedding table.");
            using Tensor row = file.ReadCopy("token_embedding.weight", (long)tokens[i] * Dim * 2, new TensorShape(Dim));
            row.AsReadOnlySpan<ushort>().CopyTo(data.Slice(i * Dim, Dim));
        }
        Tensor hidden = rows.CastTo(DType.F32);
        try
        {
            T5TextEncoderConfig config = T5TextEncoderConfig.Umt5Xxl;
            for (int i = 0; i < config.NumLayers; i++)
            {
                cancel.ThrowIfCancellationRequested();
                Tensor next = Forward(backend, file, config, i, hidden);
                hidden.Dispose();
                hidden = next;
            }
            using Tensor norm = Load(file, "norm.weight", new TensorShape(Dim));
            Tensor context = new(new TensorShape(length, Dim), DType.F32);
            try
            {
                backend.RmsNorm(context, hidden, norm, config.LayerNormEpsilon);
                return context;
            }
            catch
            {
                context.Dispose();
                throw;
            }
        }
        finally
        {
            hidden.Dispose();
        }
    }

    private static Tensor Forward(IBackend backend, ShardedSafeTensorSet file, T5TextEncoderConfig config, int layer, Tensor input)
    {
        Dictionary<string, Tensor> weights = new(StringComparer.Ordinal);
        string prefix = $"blocks.{layer}.";
        try
        {
            Add("norm1", "layer.0.layer_norm", new TensorShape(Dim));
            Add("norm2", "layer.1.layer_norm", new TensorShape(Dim));
            foreach (char projection in "qkvo")
                Add($"attn.{projection}", $"layer.0.SelfAttention.{projection}", new TensorShape(Dim, Dim));
            Add("ffn.gate.0", "layer.1.DenseReluDense.wi_0", new TensorShape(config.DFf, Dim));
            Add("ffn.fc1", "layer.1.DenseReluDense.wi_1", new TensorShape(config.DFf, Dim));
            Add("ffn.fc2", "layer.1.DenseReluDense.wo", new TensorShape(Dim, config.DFf));
            using Tensor table = Load(file, prefix + "pos_embedding.embedding.weight",
                new TensorShape(config.RelativeAttentionNumBuckets, config.NumHeads));
            T5RelativePositionBias positions = new(config.RelativeAttentionNumBuckets, config.RelativeAttentionMaxDistance, config.NumHeads);
            positions.LoadWeights(table);
            using Tensor bias = positions.ComputeBias((int)input.Shape[1]);
            T5Block block = new(Dim, config.NumHeads, config.DKv, config.LayerNormEpsilon,
                config.GatedFeedForward, config.UseReluActivation, config.AttentionScale);
            block.LoadWeights(weights, "encoder");
            return block.Forward(backend, input, bias, null);
        }
        finally
        {
            try
            {
                backend.FreeWeights(weights.Values);
            }
            finally
            {
                foreach (Tensor tensor in weights.Values)
                    tensor.Dispose();
            }
        }

        void Add(string name, string mapped, TensorShape shape)
        {
            Tensor value = Load(file, prefix + name + ".weight", shape);
            value.ForceF32Gemm = true;
            weights.Add("encoder." + mapped + ".weight", value);
        }
    }

    private static Tensor Load(ShardedSafeTensorSet file, string name, TensorShape shape)
    {
        Require(file, name, shape);
        using Tensor source = file.GetTensor(name);
        return source.CastTo(DType.F32);
    }

    private static void Require(ShardedSafeTensorSet file, string name, TensorShape shape)
    {
        if (!file.Inventory.TryGetValue(name, out TensorLocation? info) || info.DType != DType.BF16 || info.Shape != shape ||
            info.ByteLength != shape.ElementCount * 2)
            throw new InvalidDataException($"Expected BF16 {name} {shape} in the Wan umT5 text encoder.");
    }
}
