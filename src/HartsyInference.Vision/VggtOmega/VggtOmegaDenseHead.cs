using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.DepthAnything;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.VggtOmega;

/// <summary>What the dense head predicts for each view, at the image's size: depth (<c>exp</c> of the logit, positive) and its confidence (<c>1 + exp</c>).</summary>
/// <param name="Views">Views in the scene.</param>
/// <param name="Height">Rows of a map.</param>
/// <param name="Width">Columns of a map.</param>
/// <param name="Depth"><c>[views, height, width]</c>.</param>
/// <param name="Confidence"><c>[views, height, width]</c>.</param>
public sealed record VggtOmegaDense(int Views, int Height, int Width, float[] Depth, float[] Confidence);

/// <summary>VGGT-Omega's dense head: the four taps' patch tokens (LayerNorm over <c>2 * dim</c>) go through a DPT neck (1x1 projects, UV position embedding, 4x/2x/1x/0.5x
/// resize, 3x3 unify, four fusion blocks that end at the finest level's size), then the UV embedding once more, and two 1x1 convolutions (<c>proj</c> for depth,
/// <c>proj_conf</c> for confidence) of <c>(patch / 4)^2</c> channels each that a pixel shuffle unpacks to the image's size. The neck is <see cref="DptHead"/>.
/// <para>Non-commercial: VGGT-Omega is released under a research-only licence (see docs/Research/GROG3D_ARCHITECTURE.md); this code is for research use, not for a hosted service.</para></summary>
public sealed class VggtOmegaDenseHead
{
    private readonly VggtOmegaConfig _config;
    private readonly DptHead _neck;
    private readonly UvPositionEmbedding _position = new();
    private Tensor? _normW, _normB, _projW, _projB, _confW, _confB;

    /// <summary>Builds the head without weights.</summary>
    public VggtOmegaDenseHead(VggtOmegaConfig config)
    {
        ArgumentNullException.ThrowIfNull(config);
        if (config.PatchSize % 4 != 0)
        {
            throw new ArgumentException($"The dense head decodes from 1/4 scale; the patch size {config.PatchSize} is not a multiple of 4.", nameof(config));
        }

        _config = config;
        _neck = new DptHead(2 * config.Dim, config.Features, [.. config.DenseChannels]);
    }

    private int ShuffleFactor => _config.PatchSize / 4;

    /// <summary>Loads the <c>dense_head.*</c> tensors; shapes are checked.</summary>
    /// <exception cref="InvalidOperationException">A tensor is missing or has another shape.</exception>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> weights, string prefix = "dense_head.")
    {
        ArgumentNullException.ThrowIfNull(weights);
        VggtOmegaKeys.RequireNoOthers(weights.Keys, prefix, VggtOmegaKeys.DenseHead());
        int width = 2 * _config.Dim, shuffled = ShuffleFactor * ShuffleFactor, features = _config.Features;
        Tensor Get(string key, params long[] shape)
        {
            if (!weights.TryGetValue(prefix + key, out Tensor? t) || t.DType != DType.F32 || !t.Shape.Equals(new TensorShape(shape)))
            {
                throw new InvalidOperationException($"VGGT-Omega weight '{prefix + key}' is missing or is not F32 {new TensorShape(shape)}.");
            }

            return t;
        }

        _normW = Get("norm.weight", width);
        _normB = Get("norm.bias", width);
        _neck.LoadWeights(weights, prefix.TrimEnd('.'), coarsestHasSkipUnit: false, outputConvs: false);
        _projW = Get("proj.weight", shuffled, features, 1, 1);
        _projB = Get("proj.bias", shuffled);
        _confW = Get("proj_conf.weight", shuffled, features, 1, 1);
        _confB = Get("proj_conf.bias", shuffled);
    }

    /// <summary>Every tensor the head reads, for preloading on a device.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor t in _neck.EnumerateWeights())
        {
            yield return t;
        }

        Tensor?[] own = [_normW, _normB, _projW, _projB, _confW, _confB];
        foreach (Tensor? t in own)
        {
            if (t is not null)
            {
                yield return t;
            }
        }
    }

    /// <summary>Views the head runs at once, as upstream's <c>frames_chunk_size</c>: every view goes through the neck on its own, so a chunk changes the peak memory and no value.</summary>
    public const int ViewsPerChunk = 8;

    /// <summary>Depth and confidence for the aggregator's tokens of an image of <paramref name="imageHeight"/> x <paramref name="imageWidth"/>, <see cref="ViewsPerChunk"/> views
    /// at a time. <paramref name="tap"/> receives <c>dense_layer1</c> (the first level after its resize) and <c>dense_fused</c> (the neck's output, before the last position
    /// embedding) of every chunk, with that chunk's views.</summary>
    public VggtOmegaDense Forward(IBackend backend, VggtOmegaTokens tokens, int imageHeight, int imageWidth, Action<string, Tensor>? tap = null)
    {
        ArgumentNullException.ThrowIfNull(tokens);
        if (_projW is null)
        {
            throw new InvalidOperationException("Call LoadWeights first.");
        }

        int views = tokens.Views, mapHeight = imageHeight, mapWidth = imageWidth;
        float[]? depth = null, confidence = null;
        for (int first = 0; first < views; first += ViewsPerChunk)
        {
            int count = Math.Min(ViewsPerChunk, views - first);
            (float[] chunkDepth, float[] chunkConfidence, int height, int columns) = ForwardChunk(backend, tokens, first, count, imageHeight, imageWidth, tap);
            if (depth is null)
            {
                (mapHeight, mapWidth) = (height, columns);
                depth = new float[(long)views * height * columns];
                confidence = new float[depth.Length];
            }

            chunkDepth.CopyTo(depth, (long)first * height * columns);
            chunkConfidence.CopyTo(confidence!, (long)first * height * columns);
        }

        return new VggtOmegaDense(views, mapHeight, mapWidth, depth ?? [], confidence ?? []);
    }

    private (float[] Depth, float[] Confidence, int Height, int Width) ForwardChunk(
        IBackend backend, VggtOmegaTokens tokens, int first, int count, int imageHeight, int imageWidth, Action<string, Tensor>? tap)
    {
        int gridH = tokens.GridHeight, gridW = tokens.GridWidth, patches = gridH * gridW, width = 2 * _config.Dim;
        Tensor[] normed = new Tensor[tokens.Taps.Length];
        try
        {
            for (int i = 0; i < normed.Length; i++)
            {
                // The chunk's views and the patch rows of each, in one strided copy.
                using Tensor patchRows = new(new TensorShape(count, patches, width), DType.F32);
                StridedView window = StridedView.Of(tokens.Taps[i].Shape).Slice(0, first, count).Slice(1, tokens.PatchStart, patches);
                backend.CopyStrided(patchRows, tokens.Taps[i], StridedCopySpec.Gather(window));
                normed[i] = new Tensor(patchRows.Shape, DType.F32);
                backend.LayerNorm(normed[i], patchRows, _normW!, _normB!, _config.Eps);
            }

            Tensor[] layers = _neck.Reassemble(backend, normed, gridH, gridW, x => _position.Add(backend, x, imageHeight, imageWidth),
                tap is null ? null : (name, t) => { if (name == "layer_1") tap("dense_layer1", t); });
            Tensor[] rn = _neck.Unify(backend, layers, null);
            using Tensor fused = DptHead.Fuse(backend, rn, _neck.Refinenets, _config.Features, null, finestScale: 1);
            tap?.Invoke("dense_fused", fused);
            _position.Add(backend, fused, imageHeight, imageWidth);
            using Tensor depthLogits = Decode(backend, fused, _projW!, _projB!);
            using Tensor confidenceLogits = Decode(backend, fused, _confW!, _confB!);

            int height = (int)depthLogits.Shape[2], columns = (int)depthLogits.Shape[3];
            ReadOnlySpan<float> d = depthLogits.AsReadOnlySpan<float>(), c = confidenceLogits.AsReadOnlySpan<float>();
            float[] depth = new float[d.Length], confidence = new float[c.Length];
            for (int i = 0; i < depth.Length; i++)
            {
                depth[i] = MathF.Exp(d[i]);
                confidence[i] = 1f + MathF.Exp(c[i]);
            }

            return (depth, confidence, height, columns);
        }
        finally
        {
            foreach (Tensor? t in normed)
            {
                t?.Dispose();
            }
        }
    }

    // A 1x1 convolution to patch^2/16 channels, then torch's pixel shuffle: [views, f^2, h, w] to [views, 1, h * f, w * f]. The shuffle takes the two tensors as they
    // are (it checks element counts): a Reshape view would be read back from a device for the host copy below to see a result.
    private Tensor Decode(IBackend backend, Tensor fused, Tensor weight, Tensor bias)
    {
        int views = (int)fused.Shape[0], h = (int)fused.Shape[2], w = (int)fused.Shape[3], f = ShuffleFactor;
        using Tensor packed = new(new TensorShape(views, (long)f * f, h, w), DType.F32);
        // These logits are exponentiated to recover depth and confidence.
        using (new F32ProjectionScope(backend))
        {
            backend.Conv2D(packed, fused, weight, bias, 1, 1, 0, 0);
        }
        Tensor output = new(new TensorShape(views, 1, (long)h * f, (long)w * f), DType.F32);
        PixelShuffles.DepthToSpace(backend, output, packed, ShuffleSpec.ChannelsFirst(views, 1, h, w, 1, 1, f, f, ChannelOrder.CTHW));
        return output;
    }
}
