using HartsyInference.Core.Backends;
using HartsyInference.Core.Sparse;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>
/// The first step of Grog3D texturing: a repaired mesh to the texture flow's shape condition. The mesh is voxelised in its own prep cube
/// (<see cref="OVoxelBuilder"/>, 512^3), passed through the frozen shape encoder and standardised with the shape-latent statistics the geometry flow was trained on.
/// </summary>
public sealed class Grog3DShapeConditionStage
{
    private readonly ShapeVaeEncoderStage _encoder;

    /// <param name="encoder">The shape encoder; the caller owns it and disposes it after the stage.</param>
    public Grog3DShapeConditionStage(ShapeVaeEncoderStage encoder) => _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));

    /// <summary>Encodes a mesh (any frame, any scale; arbitrary units).</summary>
    /// <param name="backend">Runs the encoder.</param>
    /// <param name="vertices">Vertex positions <c>[V·3]</c>.</param>
    /// <param name="faces">Triangle vertex indices <c>[F·3]</c>.</param>
    /// <param name="cancellationToken">Observed while the mesh is voxelised.</param>
    public Grog3DShapeCondition Encode(IBackend backend, float[] vertices, int[] faces, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        OVoxelGrid grid = OVoxelBuilder.Build(vertices, faces, Grog3DRelease.MeshResolution, OVoxelBuilder.DefaultPadding, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        SparseTensor latent = _encoder.Encode(backend, grid);
        try
        {
            Standardize(latent);
            return new Grog3DShapeCondition(latent, grid);
        }
        catch
        {
            latent.Feats.Dispose();
            throw;
        }
    }

    /// <summary>Standardises a shape latent in place: <c>(latent - mean) / std</c> per channel, with the release's shape-latent statistics.</summary>
    internal static void Standardize(SparseTensor latent)
    {
        ReadOnlySpan<float> mean = Grog3DRelease.ShapeLatentMean;
        ReadOnlySpan<float> std = Grog3DRelease.ShapeLatentStd;
        if (latent.Channels != mean.Length)
        {
            throw new ArgumentException($"The shape latent has {latent.Channels} channels; the release's statistics have {mean.Length}.", nameof(latent));
        }

        Span<float> feats = latent.Feats.AsSpan<float>();
        int channels = latent.Channels;
        for (int i = 0; i < latent.Count; i++)
        {
            for (int c = 0; c < channels; c++)
            {
                feats[i * channels + c] = (feats[i * channels + c] - mean[c]) / std[c];
            }
        }
    }
}
