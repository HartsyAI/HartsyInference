using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

public sealed class QwenMaterialWindowsTests
{
    [Theory]
    [InlineData(1)]
    [InlineData(5)]
    [InlineData(16)]
    [InlineData(65)]
    public void EveryQueryHasOneCenteredKeyPeriod(int size)
    {
        for (int layer = 0; layer < 60; layer++)
        {
            int[] visits = new int[size];
            foreach (QwenMaterialWindows.Window window in QwenMaterialWindows.Partition(size, layer))
            {
                for (int i = window.Start; i < window.Start + window.Length; i++)
                    visits[i % size]++;
                int[] period = Enumerable.Range(0, size).Select(i => i + QwenMaterialWindows.Wrap(i, size, window.Shift)).ToArray();
                Assert.Equal(Enumerable.Range(window.Shift, size), period.Order());
            }
            Assert.All(visits, count => Assert.Equal(1, count));
        }
    }

    [Fact]
    public void RolledQueriesAndShiftedTextMatchDirectAttention()
    {
        using CpuBackend backend = new();
        using QwenImageRope rope = new();
        AttentionLayer layer = new(new AttentionLayerConfig { Heads = 1, KvHeads = 1, HeadDim = 128 });
        QwenMaterialWindows windows = new(rope, 4, 4, 1, 2, 1);
        using Tensor q = new(new TensorShape(1, 17, 128), DType.F32);
        using Tensor k = new(q.Shape, DType.F32);
        using Tensor v = new(q.Shape, DType.F32);
        q.AsSpan<float>().Clear();
        k.AsSpan<float>().Clear();
        v.AsSpan<float>().Clear();
        for (int i = 0; i < 17; i++)
        {
            // The first pair of the width axis has unit angular frequency.
            q.AsSpan<float>()[i * 128 + 72] = MathF.Sqrt(128);
            k.AsSpan<float>()[i * 128 + 72] = 1;
            v.AsSpan<float>()[i * 128] = i;
        }
        using Tensor output = windows.Attend(backend, layer, q, k, v);
        for (int row = 0; row < 17; row++)
        {
            int x = (row - 1) % 4;
            bool shifted = row != 0 && x is 0 or 3;
            int query = row == 0 || x == 0 ? 2 : x - 2;
            double sum = 0, weighted = 0;
            for (int key = 0; key < 17; key++)
            {
                int col = (key - 1) % 4;
                int position = key == 0 ? (shifted ? 4 : 2) : col - 2 + (shifted && col < 2 ? 4 : 0);
                double weight = Math.Exp(Math.Cos(query - position));
                sum += weight;
                weighted += weight * key;
            }
            Assert.InRange(Math.Abs(output.AsSpan<float>()[row * 128] - weighted / sum), 0, 0.0001);
        }
    }
}
