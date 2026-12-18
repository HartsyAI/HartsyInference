using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines.Stages;
using HartsyInference.ThreeD.Tests.TrellisV2;
using Xunit;

namespace HartsyInference.ThreeD.Tests.Grog3D;

/// <summary>The shape condition of a mesh: the encoder's input from an O-Voxel grid, and the standardisation.</summary>
[Trait("Category", "Unit")]
public sealed class Grog3DShapeConditionStageTests
{
    [Fact]
    public void AnOVoxelGrid_EncodesLikeTheSameOffsetsGivenAsDualVertices()
    {
        (Dictionary<string, Tensor> weights, _) = ShapeVaeTestData.RandomPair(ShapeVaeTestData.Encoder(), ShapeVaeTestData.Decoder(), seed: 5);
        using CpuBackend backend = new();
        using ShapeVaeEncoderStage encoder = new(new ShapeVaeEncoder(ShapeVaeTestData.Encoder(), weights));
        int[] withBatch = ShapeVaeTestData.RandomCoords(new Random(2), 24, 16);
        int n = withBatch.Length / 4;
        int[] xyz = new int[n * 3];
        byte[] local = new byte[n * 3];
        bool[] flags = new bool[n * 3];
        Random rng = new(9);
        for (int i = 0; i < n * 3; i++)
        {
            xyz[i] = withBatch[i / 3 * 4 + 1 + i % 3];
            local[i] = (byte)rng.Next(256);
            flags[i] = rng.Next(2) == 1;
        }

        OVoxelGrid grid = new(xyz, local, flags, 16, default, 1f);
        float[] dual = new float[n * 3];
        for (int i = 0; i < dual.Length; i++)
        {
            dual[i] = xyz[i] + local[i] / 255f;
        }

        SparseTensor fromGrid = encoder.Encode(backend, grid);
        SparseTensor fromDual = encoder.Encode(backend, new DualGridVoxels(xyz, dual, flags), 16);

        Assert.Equal(fromDual.Count, fromGrid.Count);
        Assert.Equal(fromDual.Coords, fromGrid.Coords);
        ReadOnlySpan<float> a = fromGrid.Feats.AsReadOnlySpan<float>();
        ReadOnlySpan<float> b = fromDual.Feats.AsReadOnlySpan<float>();
        for (int i = 0; i < a.Length; i++)
        {
            Assert.Equal(b[i], a[i], 3);
        }

        fromGrid.Feats.Dispose();
        fromDual.Feats.Dispose();
    }

    [Fact]
    public void TheStandardisation_UndoesTheReleasesShapeLatentStatistics()
    {
        int channels = Grog3DRelease.ShapeLatentMean.Length;
        Tensor feats = new(new TensorShape(2, channels), DType.F32);
        Span<float> values = feats.AsSpan<float>();
        for (int row = 0; row < 2; row++)
        {
            for (int c = 0; c < channels; c++)
            {
                values[row * channels + c] = Grog3DRelease.ShapeLatentMean[c] + Grog3DRelease.ShapeLatentStd[c] * (row == 0 ? 1.5f : -2f);
            }
        }

        SparseTensor latent = new(feats, [0, 1, 2, 3, 0, 4, 5, 6], 32);
        Grog3DShapeConditionStage.Standardize(latent);

        for (int c = 0; c < channels; c++)
        {
            Assert.Equal(1.5f, feats.AsReadOnlySpan<float>()[c], 4);
            Assert.Equal(-2f, feats.AsReadOnlySpan<float>()[channels + c], 4);
        }

        feats.Dispose();
    }

    [Fact]
    public void ALatentWithTheWrongChannelCount_IsRefused()
    {
        Tensor feats = new(new TensorShape(1, 4), DType.F32);
        SparseTensor latent = new(feats, [0, 1, 2, 3], 32);

        Assert.Throws<ArgumentException>(() => Grog3DShapeConditionStage.Standardize(latent));

        feats.Dispose();
    }

    [Fact]
    public void TheTextureFiles_NeedTheShapeEncoderToo()
    {
        Grog3DModelFiles files = new()
        {
            Vggt = "a", StructureFlow = "b", GeometryFlow = "c", StructureDecoder = "d", ShapeDecoder = "e", Dino = "f",
            TextureFlow = "g", TextureDecoder = "h",
        };

        Assert.False(files.HasTexture);
        Assert.True((files with { ShapeEncoder = "i" }).HasTexture);
    }
}
