using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.Vision.DepthAnything3;

namespace HartsyInference.Vision.VggtOmega;

/// <summary>The released VGGT-Omega (<c>vggt_omega_1b_512.pt</c>) as one model: the aggregator, the camera head and the dense head, run on a scene of photos already resized by
/// <see cref="VggtOmegaPixels"/>. It loads the checkpoint, uploads a part's weights to the backend for its call and frees them after, so a caller holding the device for the next stage
/// gets it back; <see cref="Dispose"/> releases the host copy.
/// <para>Non-commercial: VGGT-Omega is released under a research-only licence (see docs/Research/GROG3D_ARCHITECTURE.md); this code is for research use, not for a hosted service.</para></summary>
public sealed class VggtOmegaModel : IDisposable
{
    private readonly VggtOmegaConfig _config;
    private readonly PytorchPickleLoader _loader = new();
    private readonly VggtOmegaAggregator _aggregator;
    private readonly VggtOmegaCameraHead _camera;
    private readonly VggtOmegaDenseHead _dense;
    private bool _disposed;

    private VggtOmegaModel(VggtOmegaConfig config)
    {
        _config = config;
        _aggregator = new VggtOmegaAggregator(config);
        _camera = new VggtOmegaCameraHead(config);
        _dense = new VggtOmegaDenseHead(config);
    }

    /// <summary>Loads the checkpoint at <paramref name="path"/>; a missing or misshapen tensor throws before any photo is run.</summary>
    public static VggtOmegaModel Load(string path, VggtOmegaConfig? config = null)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        VggtOmegaModel model = new(config ?? VggtOmegaConfig.Release);
        try
        {
            model._loader.Load(path);
            Dictionary<string, Tensor> weights = model._loader.GetAllTensors();
            model._aggregator.LoadWeights(weights);
            model._camera.LoadWeights(weights);
            model._dense.LoadWeights(weights);
            return model;
        }
        catch
        {
            model.Dispose();
            throw;
        }
    }

    /// <summary>Runs <paramref name="pixels"/>, <c>[views, 3, H, W]</c> floats in <c>[0, 1]</c> from <see cref="VggtOmegaPixels.Prepare"/> (all views the same size), and decodes the cameras.</summary>
    public VggtOmegaPrediction Predict(IBackend backend, Tensor pixels, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(pixels);
        if (pixels.Shape.Rank != 4)
        {
            throw new ArgumentException($"pixels must be [views,3,H,W]; got {pixels.Shape}.", nameof(pixels));
        }

        int height = (int)pixels.Shape[2], width = (int)pixels.Shape[3];
        Tensor[] aggregatorWeights = [.. _aggregator.EnumerateWeights()];
        backend.PreloadWeights(aggregatorWeights);
        VggtOmegaTokens tokens;
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            tokens = _aggregator.Encode(backend, pixels, cancellationToken: cancellationToken);
        }
        finally
        {
            backend.FreeWeights(aggregatorWeights);
        }

        using (tokens)
        {
            float[] pose = Heads(backend, _camera.EnumerateWeights(), () => _camera.Forward(backend, tokens), cancellationToken);
            VggtOmegaDense maps = Heads(backend, _dense.EnumerateWeights(), () => _dense.Forward(backend, tokens, height, width), cancellationToken);
            int views = tokens.Views;
            float[] extrinsics = new float[views * 12], intrinsics = new float[views * 9];
            for (int v = 0; v < views; v++)
            {
                Da3Camera camera = Da3Camera.FromCameraFromWorldEncoding(pose.AsSpan(v * 9, 9), height, width);
                for (int i = 0; i < 12; i++)
                {
                    extrinsics[v * 12 + i] = (float)camera.WorldToCamera[i];
                }

                float[] k = [(float)camera.Fx, 0, (float)camera.Cx, 0, (float)camera.Fy, (float)camera.Cy, 0, 0, 1];
                k.CopyTo(intrinsics, v * 9);
            }

            return new VggtOmegaPrediction(views, maps.Height, maps.Width, maps.Depth, maps.Confidence, extrinsics, intrinsics, tokens.CameraTokens());
        }
    }

    private static T Heads<T>(IBackend backend, IEnumerable<Tensor> weights, Func<T> run, CancellationToken cancellationToken)
    {
        Tensor[] held = [.. weights];
        backend.PreloadWeights(held);
        try
        {
            cancellationToken.ThrowIfCancellationRequested();
            return run();
        }
        finally
        {
            backend.FreeWeights(held);
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _aggregator.Dispose();
        _camera.Dispose();
        _loader.Dispose();
    }
}
