using HartsyInference.Audio.Models.MusicCoca;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Audio.Tests.MusicCoca;

/// <summary>The quantizer's level logic on hand-made codebooks, without the checkpoint. The score layer is built the
/// way the export folds it, <c>W = −2·C</c> and <c>b = ‖c‖²</c>, so <c>‖r‖² + W·r + b</c> is the squared distance; the
/// values are small integers, so every score and tie is exact.</summary>
public sealed class MusicCocaQuantizerTests
{
    private static readonly float[][][] Codebooks =
    [
        [[0, 0], [1, 0], [0, 1]],
        [[0, 1], [5, 5], [0, 0]],
        [[1, 1], [0, 0], [0, 0]],
    ];

    [Fact]
    public void Tokenize_TakesTheFirstMinimumAndSubtractsEachLevelsCodeBeforeTheNext()
    {
        using Weights weights = new(Codebooks);
        using MusicCocaQuantizer quantizer = new(weights.Scores, weights.Biases, weights.Codebooks[..^1]);

        // Level 0: (1, 1) is 1 from codes 1 and 2, so the first, 1, wins; residual (0, 1). Level 1: code 0 is exact;
        // residual (0, 0). Level 2: codes 1 and 2 tie at 0, so 1 wins.
        int[] tokens = quantizer.Tokenize(new CpuBackend(), [1f, 1f]);

        Assert.Equal([1, 0, 1], tokens);
    }

    [Fact]
    public void Tokenize_DependsOnLevelOrder()
    {
        float[][][] swapped = [Codebooks[1], Codebooks[0], Codebooks[2]];
        using Weights weights = new(swapped);
        using MusicCocaQuantizer quantizer = new(weights.Scores, weights.Biases, weights.Codebooks[..^1]);

        // Level 0 now uses the second book: (1, 1) is 1 from code 0 and 2 from code 2; residual (1, 0). Level 1 then
        // picks code 1 exactly; residual (0, 0); level 2 ties at codes 1 and 2.
        Assert.Equal([0, 1, 1], quantizer.Tokenize(new CpuBackend(), [1f, 1f]));
    }

    [Fact]
    public void Constructor_NeedsACodebookForEveryLevelButTheLast()
    {
        using Weights weights = new(Codebooks);

        Assert.Throws<ArgumentException>(() => new MusicCocaQuantizer(weights.Scores, weights.Biases,
            weights.Codebooks));
        Assert.Throws<ArgumentException>(() => new MusicCocaQuantizer(weights.Scores, weights.Biases,
            weights.Codebooks[..^2]));
        using MusicCocaQuantizer accepted = new(weights.Scores, weights.Biases, weights.Codebooks[..^1]);
        Assert.Equal(3, accepted.Tokenize(new CpuBackend(), [0f, 0f]).Length);
    }

    /// <summary>Score layers and codebooks for books of <c>codes × width</c>.</summary>
    private sealed class Weights : IDisposable
    {
        public Weights(float[][][] books)
        {
            int levels = books.Length, codes = books[0].Length, width = books[0][0].Length;
            Scores = new Tensor[levels];
            Biases = new Tensor[levels];
            Codebooks = new Tensor[levels];
            for (int l = 0; l < levels; l++)
            {
                Scores[l] = new Tensor(new TensorShape(codes, width), DType.F32);
                Biases[l] = new Tensor(new TensorShape(codes), DType.F32);
                Codebooks[l] = new Tensor(new TensorShape(codes, width), DType.F32);
                Span<float> w = Scores[l].AsSpan<float>(), b = Biases[l].AsSpan<float>();
                Span<float> c = Codebooks[l].AsSpan<float>();
                for (int k = 0; k < codes; k++)
                {
                    float norm = 0f;
                    for (int i = 0; i < width; i++)
                    {
                        float value = books[l][k][i];
                        w[(k * width) + i] = -2f * value;
                        c[(k * width) + i] = value;
                        norm += value * value;
                    }
                    b[k] = norm;
                }
            }
        }

        public Tensor[] Scores { get; }

        public Tensor[] Biases { get; }

        public Tensor[] Codebooks { get; }

        public void Dispose()
        {
            foreach (Tensor tensor in Scores.Concat(Biases).Concat(Codebooks))
            {
                tensor.Dispose();
            }
        }
    }
}
