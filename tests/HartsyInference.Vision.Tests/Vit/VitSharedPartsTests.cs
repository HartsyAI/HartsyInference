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

    private static SamVitKeys TinySamKeys { get; } = new("net_{0}", 2);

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
        using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test", TinySamKeys);

        using Tensor output = encoder.Encode(backend, f.GetTensor("sam_input"));

        Assert.Equal(f.GetTensor("sam_output").Shape, output.Shape);
        Assert.Equal(2, encoder.OutputGrid(128));
        Assert.True(MaxDiff(f.GetTensor("sam_output"), output) < Bound);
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
            Assert.True(diff < Bound, $"block {i} differs from upstream by {diff}");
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
        Assert.True(MaxDiff(f.GetTensor("clip_output"), output) < Bound);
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
        (int[] gather, int[] back) = VitWindowOrder.Indices(gridH: 4, gridW: 4, paddedW: 6, window: 3);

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

    private static SamVitConfig TinySamNeckOnly { get; } = new(16, 32, 4, 2, 4, 3, [1, 3], 16, []);

    /// <summary>The bound the tiny cases use: the largest difference measured on the fixture is about 1e-6, so this is two orders above rounding and
    /// below what a wrong LayerNorm epsilon or a wrong rotary-free score scale produces (see <see cref="WrongLayerNormEpsilon_IsCaught"/>).</summary>
    private const float Bound = 2e-5f;

    private VitBlock Block(Dictionary<string, Tensor> weights, string prefix, int window, int relPosGrid, float eps = 1e-6f) =>
        new(new VitBlockConfig(32, 2, 128, eps, VitActivation.GeluErf, window, relPosGrid), weights, prefix, VitBlockKeys.Sam, "test");

    [Theory]
    [InlineData("nsq_window", 3, 3)]
    [InlineData("nsq_global", 0, 4)]
    public void Block_OnAGridThatIsNotSquare_MatchesUpstream(string name, int window, int relPosGrid)
    {
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        using VitBlock block = Block(Group(f, name + "."), string.Empty, window, relPosGrid);

        using Tensor next = block.Forward(backend, f.GetTensor(name + "_input").Reshape(new TensorShape(1, 40, 32)), 5, 8);

        float diff = MaxDiff(f.GetTensor(name + "_output"), next);
        Assert.True(diff < Bound, $"{name} differs from upstream by {diff}");
    }

    [Fact]
    public void WrongLayerNormEpsilon_IsCaught()
    {
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        using VitBlock block = Block(Group(f, "nsq_global."), string.Empty, 0, 4, eps: 1e-5f);

        using Tensor next = block.Forward(backend, f.GetTensor("nsq_global_input").Reshape(new TensorShape(1, 40, 32)), 5, 8);

        Assert.True(MaxDiff(f.GetTensor("nsq_global_output"), next) > 10 * Bound);
    }

    [Fact]
    public void SamEncoder_OnAnInputSmallerThanItsPretrainingGrid_MatchesUpstream()
    {
        // 32 px is a 2x2 grid against the 4x4 the position grid and the global tables were trained for: both shrink.
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test", TinySamKeys);

        using Tensor output = encoder.Encode(backend, f.GetTensor("sam_small_input"));

        Assert.Equal(f.GetTensor("sam_small_output").Shape, output.Shape);
        Assert.True(MaxDiff(f.GetTensor("sam_small_output"), output) < Bound);
    }

    [Fact]
    public void SamNeck_MatchesUpstreamBeforeTheStridedConvs()
    {
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        using SamVitImageEncoder encoder = new(TinySamNeckOnly, Group(f, "sam."), string.Empty, "test");

        using Tensor output = encoder.Encode(backend, f.GetTensor("sam_input"));

        Assert.Equal(f.GetTensor("sam_neck").Shape, output.Shape);
        Assert.True(MaxDiff(f.GetTensor("sam_neck"), output) < Bound);
    }

    [Fact]
    public void PatchInputTrunk_OnAOneByOneGrid_MatchesUpstream()
    {
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        using VitPatchInputTrunk trunk = new(new VitPatchInputConfig(32, 2, 2, 64, 1e-5f, VitActivation.QuickGelu), Group(f, "clip."), string.Empty, "test");

        using Tensor output = trunk.Encode(backend, f.GetTensor("clip_small_input"));

        Assert.Equal(f.GetTensor("clip_small_output").Shape, output.Shape);
        Assert.True(MaxDiff(f.GetTensor("clip_small_output"), output) < Bound);
    }

    [Fact]
    public void RelPosTable_OfAnotherLengthThanTheConfig_IsRefusedNamingTheKey()
    {
        using SafeTensorsLoader f = Fixture();
        Dictionary<string, Tensor> weights = Group(f, "nsq_global.");

        // The table has 7 rows (a 4x4 grid); a config for a window of 3 expects 5.
        InvalidDataException ex = Assert.Throws<InvalidDataException>(() => Block(weights, string.Empty, 3, 3));

        Assert.Contains("attn.rel_pos_h", ex.Message);
        Assert.Contains("[5, 16]", ex.Message);
    }

    [Fact]
    public void EnumerateWeights_ListsEveryTensorAForwardReads()
    {
        using SafeTensorsLoader f = Fixture();
        using IBackend backend = new CpuBackend();
        using SamVitImageEncoder encoder = new(TinySam, Group(f, "sam."), string.Empty, "test", TinySamKeys);
        using VitPatchInputTrunk trunk = new(new VitPatchInputConfig(32, 2, 2, 64, 1e-5f, VitActivation.QuickGelu), Group(f, "clip."), string.Empty, "test");

        int samBefore = encoder.EnumerateWeights().Count(), clipBefore = trunk.EnumerateWeights().Count();
        using Tensor a = encoder.Encode(backend, f.GetTensor("sam_input"));
        using Tensor b = trunk.Encode(backend, f.GetTensor("clip_input"));

        // Patch conv (2), position grid, neck (1 conv + 2 norms of 2 + 1 conv + ... 6), two strided convs, 12 tensors per block; after one forward a
        // block adds its grid's tables: per row of the grid a height table, plus the width tables and the gather index.
        Assert.Equal(2 + 1 + 6 + 2 + 4 * 12, samBefore);
        Assert.True(encoder.EnumerateWeights().Count() > samBefore);
        Assert.Equal(5 + 2 * 12, clipBefore);
        Assert.All(encoder.EnumerateWeights().Concat(trunk.EnumerateWeights()), t => Assert.NotNull(t));
        Assert.Equal(encoder.EnumerateWeights().Count(), encoder.EnumerateWeights().Distinct().Count());
    }

    [Fact]
    public void Sam3WindowOrder_IsTheSharedOrderOfAGridOfWholeWindows()
    {
        int[] viaSam3 = HartsyInference.Vision.Segmentation.Sam3.Sam3WindowOrder.CreateGather(12, 4);
        int[] reference = new int[144];
        int row = 0;
        for (int wy = 0; wy < 3; wy++)
            for (int wx = 0; wx < 3; wx++)
                for (int r = 0; r < 4; r++)
                    for (int c = 0; c < 4; c++)
                        reference[row++] = (wy * 4 + r) * 12 + wx * 4 + c;

        Assert.Equal(reference, viaSam3);
    }

    [Fact]
    public void QuickGelu_IsXTimesSigmoidOf1702X()
    {
        using IBackend backend = new CpuBackend();
        using Tensor x = new(new TensorShape(5), DType.F32);
        float[] values = [-3f, -0.5f, 0f, 0.25f, 4f];
        values.CopyTo(x.AsSpan<float>());

        VitActivations.QuickGelu(backend, x);

        for (int i = 0; i < values.Length; i++)
            Assert.Equal(values[i] / (1f + MathF.Exp(-1.702f * values[i])), x.AsReadOnlySpan<float>()[i], 1e-6f);
    }
}
