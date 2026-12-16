using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
namespace HartsyInference.ThreeD.Models.TrellisV2;

/// <summary>
/// The multi-view cross-attention context of a point-conditioned flow (upstream's <c>ViewCameraEmbedding</c> and <c>pack_view_context</c>): the DINOv3 tokens of every view, each view's tokens offset by an embedding of its
/// camera token (<c>Linear, GELU(tanh), Linear</c>) and packed one view after the other without padding. A view whose tokens are all zero is the null condition of
/// classifier-free guidance and gets no offset. The weights are borrowed from <see cref="Trellis2FlowWeights"/>, which must outlive this object.
/// <para>Non-commercial: Grog3D, whose point-conditioned flow this is, is released under the FAIR Noncommercial Research License; a flow built on this type is for research use, not for a hosted service.</para>
/// </summary>
public sealed class Trellis2ViewContext
{
    private readonly Trellis2FlowWeights _weights;
    private readonly Trellis2PointConditioningConfig _config;
    private readonly int _condChannels;

    /// <summary>Reads the camera MLP of <paramref name="weights"/> (a flow config with <see cref="Trellis2FlowConfig.PointConditioning"/>).</summary>
    public Trellis2ViewContext(Trellis2FlowWeights weights)
    {
        ArgumentNullException.ThrowIfNull(weights);
        _config = weights.Config.PointConditioning ?? throw new ArgumentException("The flow has no point conditioning.", nameof(weights));
        _weights = weights;
        _condChannels = weights.Config.CondChannels;
    }

    /// <summary>The tensors the camera MLP reads, for <c>IBackend.PreloadWeights</c> and <c>FreeWeights</c>.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (string key in new[] { "view_camera.mlp.0.weight", "view_camera.mlp.0.bias", "view_camera.mlp.2.weight", "view_camera.mlp.2.bias" })
        {
            yield return _weights[key];
        }
    }

    /// <summary>The per-view offsets <c>[views, CondChannels]</c> of camera tokens <c>[views, CameraChannels]</c>. The caller owns the result.</summary>
    public Tensor Embed(IBackend backend, Tensor cameraTokens)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (cameraTokens.Shape.Rank != 2 || cameraTokens.Shape[1] != _config.CameraChannels)
        {
            throw new ArgumentException($"Camera tokens must be [views, {_config.CameraChannels}]; got {cameraTokens.Shape}.", nameof(cameraTokens));
        }

        long views = cameraTokens.Shape[0];
        using Tensor hidden = new(new TensorShape(views, _config.CameraHiddenChannels), DType.F32);
        backend.Linear(hidden, cameraTokens, _weights["view_camera.mlp.0.weight"], _weights["view_camera.mlp.0.bias"]);
        using Tensor activated = new(hidden.Shape, DType.F32);
        backend.Gelu(activated, hidden);   // GELU(approximate="tanh")
        Tensor offsets = new(new TensorShape(views, _condChannels), DType.F32);
        backend.Linear(offsets, activated, _weights["view_camera.mlp.2.weight"], _weights["view_camera.mlp.2.bias"]);
        return offsets;
    }

    /// <summary>The packed context <c>[1, views * tokens, CondChannels]</c>: <paramref name="tokens"/> (<c>[views, tokens, CondChannels]</c> DINOv3 rows) plus each active view's offset
    /// from <paramref name="cameraTokens"/> (<c>[views, CameraChannels]</c>). <paramref name="keep"/>, when given (<c>[views, tokens]</c>, true to keep), drops the other rows,
    /// as upstream does with a patch mask. The caller owns the result.</summary>
    public Tensor Pack(IBackend backend, Tensor tokens, Tensor cameraTokens, ReadOnlySpan<bool> keep = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        if (tokens.Shape.Rank != 3 || tokens.Shape[2] != _condChannels || cameraTokens.Shape.Rank != 2 || cameraTokens.Shape[0] != tokens.Shape[0])
        {
            throw new ArgumentException($"Tokens must be [views, N, {_condChannels}] with a camera token per view; got {tokens.Shape} and {cameraTokens.Shape}.", nameof(tokens));
        }

        int views = (int)tokens.Shape[0], count = (int)tokens.Shape[1], width = _condChannels;
        if (!keep.IsEmpty && keep.Length != views * count)
        {
            throw new ArgumentException($"The keep mask holds {keep.Length} flags for {views * count} tokens.", nameof(keep));
        }

        using Tensor offsets = Embed(backend, cameraTokens);
        ReadOnlySpan<float> source = tokens.AsReadOnlySpan<float>(), offset = offsets.AsReadOnlySpan<float>();
        int kept = keep.IsEmpty ? views * count : keep.Count(true);
        Tensor packed = new(new TensorShape(1, kept, width), DType.F32);
        Span<float> destination = packed.AsSpan<float>();
        int row = 0;
        for (int v = 0; v < views; v++)
        {
            bool active = false;
            for (int i = 0; i < count * width && !active; i++)
            {
                active = source[v * count * width + i] != 0f;
            }

            for (int t = 0; t < count; t++)
            {
                if (!keep.IsEmpty && !keep[v * count + t])
                {
                    continue;
                }

                ReadOnlySpan<float> from = source.Slice((v * count + t) * width, width);
                Span<float> to = destination.Slice(row++ * width, width);
                for (int c = 0; c < width; c++)
                {
                    to[c] = active ? from[c] + offset[v * width + c] : from[c];
                }
            }
        }

        return packed;
    }
}
