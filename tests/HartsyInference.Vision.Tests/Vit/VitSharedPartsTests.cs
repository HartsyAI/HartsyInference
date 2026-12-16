using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.Vit;

namespace HartsyInference.Vision.Tests.Vit;

/// <summary>The shared ViT parts against the upstream DeepEncoder code (<c>tools/parity/dump_deepencoder_fixture.py</c>, baidu/Unlimited-SVG
/// @ cc45db73) on random weights at a tiny size: window attention with padding, decomposed relative positions with resampled tables, the
/// resampled position grid, the neck and strided convs, and a CLIP trunk fed external patch embeddings.</summary>
public sealed class VitSharedPartsTests
{
    private static SafeTensorsLoader Fixture()
    {
        SafeTensorsLoader loader = new();
        loader.Load(Path.Combine(AppContext.BaseDirectory, "Fixtures", "vit_deepencoder_tiny.safetensors"));
        return loader;
    }

    private static SamVitConfig TinySam { get; } = new(16, 32, 4, 2, 4, 3, [1, 3], 16, [24, 32]);

    private static Dictionary<string, Tensor> Group(SafeTensorsLoader f, string prefix) =>
        f.GetAllTensors().Where(kv => kv.Key.StartsWith(prefix, StringComparison.Ordinal)).ToDictionary(kv => kv.Key[prefix.Length..], kv => kv.Value);

    private static float MaxDiff(Tensor expected, Tensor actual)
    {
        Assert.Equal(expected.ElementCount, actual.ElementCount);
        ReadOnlySpan<float> e = expected.AsReadOnlySpan<float>(), a = actual.AsReadOnlySpan<float>();
        float max = 0;
        for (int i = 0; i < e.Length; i++)
        {
            Assert.True(float.IsFinite(a[i]), $"element {i} is not finite");
            max = MathF.Max(max, MathF.Abs(e[i] - a[i]));
        }

        return max;
    }

    [Fact]
    public void SamEncoder_MatchesUpstream()
    {
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test");

        using Tensor output = encoder.Encode(backend, f.GetTensor("sam_input"));

        Assert.Equal(f.GetTensor("sam_output").Shape, output.Shape);
        Assert.Equal(2, encoder.OutputGrid(128));
        Assert.True(MaxDiff(f.GetTensor("sam_output"), output) < 2e-4f);
    }

    [Fact]
    public void SamBlocks_MatchUpstreamAtEveryDepth()
    {
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        Dictionary<string, Tensor> weights = Group(f, "sam.");
        VitBlock[] blocks = new VitBlock[4];
        for (int i = 0; i < 4; i++)
        {
            bool global = i is 1 or 3;
            blocks[i] = new VitBlock(new VitBlockConfig(32, 2, 128, 1e-6f, VitActivation.GeluErf, global ? 0 : 3, global ? 4 : 3),
                weights, $"blocks.{i}.", VitBlockKeys.Sam, "test");
        }

        // Block 0 starts from our own embedding of the saved image; every later block starts from the upstream tensor of the one before it, so
        // an earlier block's rounding cannot hide inside a later comparison.
        using Tensor embedded = EmbedTokens(f, backend, weights);
        for (int i = 0; i < 4; i++)
        {
            Tensor input = i == 0 ? embedded : f.GetTensor($"sam_block{i - 1}");
            using Tensor next = blocks[i].Forward(backend, input.Reshape(new TensorShape(1, 64, 32)), 8, 8);
            float diff = MaxDiff(f.GetTensor($"sam_block{i}"), next);
            Assert.True(diff < 2e-4f, $"block {i} differs from upstream by {diff}");
        }

        foreach (VitBlock b in blocks) b.Dispose();
    }

    private static Tensor EmbedTokens(SafeTensorsLoader f, IBackend backend, Dictionary<string, Tensor> weights)
    {
        using Tensor patches = new(new TensorShape(1, 32, 8, 8), DType.F32);
        backend.Conv2D(patches, f.GetTensor("sam_input"), weights["patch_embed.proj.weight"], weights["patch_embed.proj.bias"], 16, 16, 0, 0);
        using Tensor tokens = new(new TensorShape(1, 64, 32), DType.F32);
        backend.Transpose2D(tokens, patches.Reshape(new TensorShape(1, 32, 64)), 32, 64);
        Tensor grid = weights["pos_embed"].Reshape(new TensorShape(16, 32));
        Tensor position = VitPositionEmbedding.Resize(grid, 4, 8, 32, out bool owned);
        Tensor output = new(tokens.Shape, DType.F32);
        backend.Add(output, tokens, position.Reshape(tokens.Shape));
        if (owned) position.Dispose();
        return output;
    }

    [Fact]
    public void PatchInputTrunk_MatchesUpstreamClipWithResizedPositions()
    {
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        using VitPatchInputTrunk trunk = new(new VitPatchInputConfig(32, 2, 2, 64, 1e-5f, VitActivation.QuickGelu), Group(f, "clip."), string.Empty, "test");

        using Tensor output = trunk.Encode(backend, f.GetTensor("clip_input"));

        Assert.Equal(f.GetTensor("clip_output").Shape, output.Shape);
        Assert.True(MaxDiff(f.GetTensor("clip_output"), output) < 2e-4f);
    }

    [Fact]
    public void RelPosTable_OfMatchingLength_IsIndexedByQueryMinusKey()
    {
        // Table rows 0..4 for a grid of 3: entry [q, k] is row q - k + 2.
        using Tensor table = new(new TensorShape(5, 2), DType.F32);
        for (int r = 0; r < 5; r++)
        {
            table.AsSpan<float>()[r * 2] = r;
            table.AsSpan<float>()[r * 2 + 1] = 10 * r;
        }

        float[] indexed = VitRelPosAttention.IndexRelativePositions(table, 3, 2);

        for (int q = 0; q < 3; q++)
            for (int k = 0; k < 3; k++)
                Assert.Equal(q - k + 2, indexed[(q * 3 + k) * 2]);
    }

    [Fact]
    public void RelPosTable_OfAnotherLength_IsResampledLinearlyLikePyTorch()
    {
        // A 3-row table [0, 1, 2] resized to 5 rows with align_corners=False: scale 0.6, sources -0.2 -> 0, 0.4, 1.0, 1.6, 2.2 -> 2.
        using Tensor table = new(new TensorShape(3, 1), DType.F32);
        for (int r = 0; r < 3; r++) table.AsSpan<float>()[r] = r;

        float[] indexed = VitRelPosAttention.IndexRelativePositions(table, 3, 1);

        float[] expected = [0f, 0.4f, 1.0f, 1.6f, 2f];
        for (int row = 0; row < 5; row++)
        {
            // Entry [q, k] with q - k + 2 == row; q = row - 2 + k.
            int q = Math.Max(0, row - 2), k = q - (row - 2);
            Assert.Equal(expected[row], indexed[(q * 3 + k) * 1], 1e-6f);
        }
    }

    [Fact]
    public void WindowIndices_PadToWholeWindowsAndDropPaddedTokens()
    {
        (int[] gather, int[] back) = VitBlock.WindowIndices(gridH: 4, gridW: 4, paddedW: 6, window: 3);

        Assert.Equal(6 * 6, gather.Length);
        Assert.Equal(16, back.Length);
        Assert.Equal(gather.Length, gather.Distinct().Count());
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
                Assert.Equal(y * 6 + x, gather[back[y * 4 + x]]);
    }

    [Fact]
    public void PositionEmbedding_SameSize_IsBorrowedAndOtherSizeIsOwned()
    {
        using Tensor grid = new(new TensorShape(4, 2), DType.F32);
        Tensor same = VitPositionEmbedding.Resize(grid, 2, 2, 2, out bool ownedSame);
        Assert.Same(grid, same);
        Assert.False(ownedSame);

        using Tensor bigger = VitPositionEmbedding.Resize(grid, 2, 4, 2, out bool ownedBigger);
        Assert.True(ownedBigger);
        Assert.Equal(16, bigger.Shape[0]);
    }
}
