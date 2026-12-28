using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Hunyuan3D;

namespace HartsyInference.ThreeD.Tests.Models.Hunyuan3D;

/// <summary>The CPU DiT must keep F32 activations through a real block even when the GPU F16 path is enabled.</summary>
public sealed class Hunyuan3DCpuPrecisionTests
{
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void CpuDoubleAndSingleBlocksPreserveF32Velocity(bool ditF16)
    {
        using IDisposable knobs = KnobProfile.Create("hy3d-cpu").With(EngineKnobs.DitF16, ditF16).Push();
        using CpuBackend backend = new();
        Hunyuan3DConfig config = Hunyuan3DConfig.Hunyuan3D2 with
        {
            LatentTokens = 2, LatentChannels = 4, CondDim = 8, Width = 8, TimestepEmbedDim = 8,
            NumHeads = 2, MlpDim = 16, DepthDouble = 1, DepthSingle = 1,
        };
        Dictionary<string, Tensor> weights = [];
        void Linear(string name, int rows, int columns)
        {
            weights[name + ".weight"] = new Tensor(new TensorShape(rows, columns), DType.F32);
            weights[name + ".bias"] = new Tensor(new TensorShape(rows), DType.F32);
        }

        try
        {
            Linear("latent_in", 8, 4);
            Linear("cond_in", 8, 8);
            Linear("time_in.in_layer", 8, 8);
            Linear("time_in.out_layer", 8, 8);
            // Both streams project QKV before concatenation. Leave the residual gates closed.
            foreach (string stream in new[] { "double_blocks.0.img", "double_blocks.0.txt" })
            {
                Linear(stream + "_mod.lin", 48, 8);
                Linear(stream + "_attn.qkv", 24, 8);
                Linear(stream + "_attn.proj", 8, 8);
                Linear(stream + "_mlp.0", 16, 8);
                Linear(stream + "_mlp.2", 8, 16);
            }
            Linear("single_blocks.0.modulation.lin", 24, 8);
            Linear("single_blocks.0.linear1", 40, 8);
            Linear("single_blocks.0.linear2", 8, 24);
            Linear("final_layer.adaLN_modulation.1", 16, 8);
            Linear("final_layer.linear", 4, 8);
            foreach (string attention in new[] { "double_blocks.0.img_attn", "double_blocks.0.txt_attn", "single_blocks.0" })
            {
                foreach (string suffix in new[] { ".norm.query_norm.scale", ".norm.key_norm.scale" })
                {
                    Tensor scale = new(new TensorShape(4), DType.F32);
                    scale.AsSpan<float>().Fill(1f);
                    weights[attention + suffix] = scale;
                }
            }

            // Copy four channels into the eight-wide residual and read them back after the final layer norm.
            for (int i = 0; i < 4; i++)
            {
                weights["latent_in.weight"].AsSpan<float>()[i * 4 + i] = 1f;
                weights["final_layer.linear.weight"].AsSpan<float>()[i * 8 + i] = 1f;
            }
            weights["single_blocks.0.modulation.lin.bias"].AsSpan<float>()[16..].Fill(1f);
            Span<float> residual = weights["single_blocks.0.linear2.bias"].AsSpan<float>();
            residual[0] = 0.5f;
            residual[1] = -0.5f;

            Hunyuan3DDit dit = new(config);
            dit.LoadWeights(weights);
            using Tensor latent = new(new TensorShape(1, 2, 4), DType.F32);
            using Tensor cond = new(new TensorShape(1, 1, 8), DType.F32);
            ReadOnlySpan<float> values = [0.3f, -0.3f, 0.7f, -0.7f, 0.1f, -0.1f, 2f, -2f];
            values.CopyTo(latent.AsSpan<float>());
            using Tensor velocity = dit.Forward(backend, latent, cond, 0.5f);
            Assert.Equal(DType.F32, velocity.DType);
            Assert.Equal(latent.Shape, velocity.Shape);
            ReadOnlySpan<float> actual = velocity.AsReadOnlySpan<float>();
            for (int row = 0; row < 2; row++)
            {
                // The open gate adds the block bias. Each row is [a, -a, b, -b, 0, 0, 0, 0].
                float a = values[row * 4] + 0.5f;
                float b = values[row * 4 + 2];
                float scale = 1f / MathF.Sqrt((a * a + b * b) / 4f + 1e-6f);
                Assert.Equal(a * scale, actual[row * 4], 5);
                Assert.Equal(-a * scale, actual[row * 4 + 1], 5);
                Assert.Equal(b * scale, actual[row * 4 + 2], 5);
                Assert.Equal(-b * scale, actual[row * 4 + 3], 5);
            }
        }
        finally
        {
            foreach (Tensor tensor in weights.Values) tensor.Dispose();
        }
    }
}
