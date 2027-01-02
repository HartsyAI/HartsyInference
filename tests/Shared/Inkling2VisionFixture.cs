using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.Tests;

/// <summary>One synthetic block in the published Inkling 2 projector layout.</summary>
internal static class Inkling2VisionFixture
{
    internal static void Write(string path, string format, int projection = 4)
    {
        using GgufWriter writer = new(path);
        writer.SetMetadata("clip.vision.projector_type", "inkling2v");
        writer.SetMetadata("clip.vision.embedding_length", 8u);
        writer.SetMetadata("clip.vision.attention.head_count", 2u);
        writer.SetMetadata("clip.vision.feed_forward_length", 12u);
        writer.SetMetadata("clip.vision.block_count", 1u);
        writer.SetMetadata("clip.vision.patch_size", 2u);
        writer.SetMetadata("clip.vision.spatial_merge_size", 2u);
        writer.SetMetadata("clip.vision.projection_dim", (uint)projection);
        writer.SetMetadata("clip.vision.image_size", 4u);
        writer.SetMetadata("clip.vision.image_mean", new[] { 0.5f, 0.5f, 0.5f });
        writer.SetMetadata("clip.vision.image_std", new[] { 0.5f, 0.5f, 0.5f });
        writer.SetMetadata("clip.vision.attention.layer_norm_epsilon", 1e-5f);
        Add("v.patch_embd.weight", 1, new TensorShape(8, 3, 2, 2));
        Add("v.position_embd.weight", 2, new TensorShape(4, 8));
        Add("v.class_embd", 3, new TensorShape(8));
        Add("v.class_position_embd.weight", 4, new TensorShape(8));
        Norm("v.pre_ln", 5);
        Norm("v.blk.0.ln1", 7);
        Linear("attn_q", 9, 8, 8);
        Linear("attn_k", 11, 8, 8);
        Linear("attn_v", 13, 8, 8);
        Linear("attn_out", 15, 8, 8);
        Add("v.blk.0.ls1.weight", 17, new TensorShape(8));
        Norm("v.blk.0.ln2", 18);
        Linear("ffn_up", 20, 12, 8);
        Linear("ffn_down", 22, 8, 12);
        Add("v.blk.0.ls2.weight", 24, new TensorShape(8));
        Add("mm.1.weight", 25, new TensorShape(8, 32));
        Add("mm.2.weight", 26, new TensorShape(projection, 8));
        writer.Flush();

        void Norm(string name, int seed)
        {
            Add(name + ".weight", seed, new TensorShape(8), 1);
            Add(name + ".bias", seed + 1, new TensorShape(8));
        }

        void Linear(string name, int seed, int rows, int cols)
        {
            Add($"v.blk.0.{name}.weight", seed, new TensorShape(rows, cols));
            Add($"v.blk.0.{name}.bias", seed + 1, new TensorShape(rows));
        }

        void Add(string name, int seed, TensorShape shape, float offset = 0f)
        {
            DType dtype = format switch
            {
                "F16" => DType.F16,
                "BF16" => DType.BF16,
                "Q8_0" when shape.Rank == 2 && shape[1] % 32 == 0 => DType.Q8_0,
                _ => DType.F32,
            };
            writer.AddTensor(name, shape, dtype, () =>
            {
                using Tensor weight = new(shape, DType.F32);
                Span<float> values = weight.AsSpan<float>();
                for (int i = 0; i < values.Length; i++)
                    values[i] = offset + ((i * 19 + seed * 11 + i * i * 3 + seed * i * 2) % 37 - 18) / 64f;
                if (dtype == DType.F32) return weight.IntoShape(shape);
                return dtype.IsQuantized ? GgufQuantizer.Quantize(weight, dtype) : weight.CastTo(dtype);
            });
        }
    }
}
