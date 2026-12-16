using HartsyInference.Core.Tensors;

namespace HartsyInference.Tests.Shared;

/// <summary>Random weights of a Qwen3.5 trunk small enough for a unit test, under Hugging Face's tensor names. Every fourth layer is full
/// attention, the others are Gated DeltaNet, as in the released models.</summary>
internal static class TinyQwen35Weights
{
    // A quarter of a head is rotated, so eight is the least that gives one pair.
    private const int Heads = 2, HeadDim = 8;

    /// <summary>Adds the trunk's layers under <paramref name="layers"/> (<c>{layers}.0.…</c>) and its final norm under <paramref name="norm"/>.
    /// The caller owns the tensors.</summary>
    public static void AddTrunk(IDictionary<string, Tensor> weights, string layers, string norm, int width, int count, int seed)
    {
        Random random = new(seed);
        for (int i = 0; i < count; i++)
        {
            string layer = $"{layers}.{i}";
            Ones($"{layer}.input_layernorm.weight", width);
            Ones($"{layer}.post_attention_layernorm.weight", width);
            Noise($"{layer}.mlp.gate_proj.weight", 2 * width, width);
            Noise($"{layer}.mlp.up_proj.weight", 2 * width, width);
            Noise($"{layer}.mlp.down_proj.weight", width, 2 * width);
            if (i % 4 == 3)
            {
                Ones($"{layer}.self_attn.q_norm.weight", HeadDim);
                Ones($"{layer}.self_attn.k_norm.weight", HeadDim);
                // The query projection also makes the output gate.
                Noise($"{layer}.self_attn.q_proj.weight", 2 * Heads * HeadDim, width);
                Noise($"{layer}.self_attn.k_proj.weight", Heads * HeadDim, width);
                Noise($"{layer}.self_attn.v_proj.weight", Heads * HeadDim, width);
                Noise($"{layer}.self_attn.o_proj.weight", width, Heads * HeadDim);
                continue;
            }
            Noise($"{layer}.linear_attn.A_log", Heads);
            Noise($"{layer}.linear_attn.dt_bias", Heads);
            Noise($"{layer}.linear_attn.conv1d.weight", 3 * Heads * HeadDim, 1, 4);
            Noise($"{layer}.linear_attn.in_proj_a.weight", Heads, width);
            Noise($"{layer}.linear_attn.in_proj_b.weight", Heads, width);
            Noise($"{layer}.linear_attn.in_proj_qkv.weight", 3 * Heads * HeadDim, width);
            Noise($"{layer}.linear_attn.in_proj_z.weight", Heads * HeadDim, width);
            Ones($"{layer}.linear_attn.norm.weight", HeadDim);
            Noise($"{layer}.linear_attn.out_proj.weight", width, Heads * HeadDim);
        }
        Ones(norm, width);

        void Ones(string name, int length)
        {
            Tensor tensor = new(new TensorShape(length), DType.F32);
            tensor.AsSpan<float>().Fill(1);
            weights[name] = tensor;
        }

        void Noise(string name, params int[] shape) => weights[name] = Random(random, shape);
    }

    /// <summary>A tensor of small random values.</summary>
    public static Tensor Random(Random random, params int[] shape)
    {
        Tensor tensor = new(new TensorShape([.. shape.Select(side => (long)side)]), DType.F32);
        foreach (ref float value in tensor.AsSpan<float>()) value = (random.NextSingle() - 0.5f) * 0.4f;
        return tensor;
    }
}
