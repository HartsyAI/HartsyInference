using HartsyInference.Core.Backends;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.TrellisV2;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>Dual grid to shape-VAE latent: builds the vertex-offset and intersection-flag inputs, then runs <see cref="ShapeVaeEncoder"/>.</summary>
public sealed class ShapeVaeEncoderStage : ISparseShapeEncoder, IDisposable
{
    private readonly ShapeVaeEncoder _encoder;
    private bool _disposed;

    /// <param name="encoder">Built from the shape VAE encoder weights; this stage owns it.</param>
    public ShapeVaeEncoderStage(ShapeVaeEncoder encoder) => _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));

    /// <summary>Opens the shape VAE encoder checkpoint (<c>shape_enc_next_dc_f16c32_fp16</c>). The returned stage owns the encoder;
    /// <paramref name="loaders"/> receives the safetensors mapping its weights borrow from, which must outlive the stage.</summary>
    public static ShapeVaeEncoderStage LoadNextDcF16C32(string path, ICollection<IDisposable> loaders)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(loaders);
        SafeTensorsLoader loader = new();
        loaders.Add(loader);
        loader.Load(path);
        return new ShapeVaeEncoderStage(new ShapeVaeEncoder(ShapeVaeConfig.NextDcF16C32.Encoder, loader.GetAllTensors()));
    }

    /// <inheritdoc/>
    public SparseTensor Encode(IBackend backend, DualGridVoxels voxels, int resolution)
    {
        ArgumentNullException.ThrowIfNull(voxels);
        int count = voxels.Coords.Length / 3;
        float[] offsets = new float[count * 3];
        for (int i = 0; i < offsets.Length; i++)
        {
            offsets[i] = voxels.DualVertices[i] - voxels.Coords[i];
        }

        return EncodeCore(backend, voxels.Coords, offsets, voxels.Intersected, resolution);
    }

    /// <summary>Encodes an O-Voxel grid (byte dual-vertex offsets, as the training corpus stored them) to the latent mean on the grid 16x coarser.</summary>
    public SparseTensor Encode(IBackend backend, OVoxelGrid grid)
    {
        ArgumentNullException.ThrowIfNull(grid);
        return EncodeCore(backend, grid.Coords, grid.Offsets(), grid.Intersected, grid.Resolution);
    }

    private SparseTensor EncodeCore(IBackend backend, int[] xyz, float[] offsetValues, bool[] intersected, int resolution)
    {
        ArgumentNullException.ThrowIfNull(backend);
        int n = xyz.Length / 3;
        if (n == 0)
            throw new ArgumentException("The dual grid holds no voxels.", nameof(xyz));

        int[] coords = SparseCoords.WithBatch(xyz);
        Tensor offsets = new(new TensorShape(n, 3), DType.F32);
        Tensor flags = new(new TensorShape(n, 3), DType.F32);
        Span<float> o = offsets.AsSpan<float>();
        Span<float> f = flags.AsSpan<float>();
        for (int i = 0; i < n * 3; i++)
        {
            o[i] = offsetValues[i];
            f[i] = intersected[i] ? 1f : 0f;
        }

        SparseTensor mean;
        try
        {
            mean = _encoder.Encode(backend, new SparseTensor(offsets, coords, resolution), new SparseTensor(flags, coords, resolution));
        }
        finally
        {
            offsets.Dispose();
            flags.Dispose();
        }

        // The encoder returns batch-first [1, M, C]; the latent contract is [M, C] with owned storage.
        try
        {
            Tensor latent = new(new TensorShape(mean.Count, mean.Channels), DType.F32);
            mean.Feats.AsReadOnlySpan<float>().CopyTo(latent.AsSpan<float>());
            return new SparseTensor(latent, mean.Coords, mean.Resolution);
        }
        finally
        {
            mean.Feats.Dispose();
        }
    }

    /// <summary>Releases the encoder and its weights.</summary>
    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _encoder.Dispose();
    }
}
