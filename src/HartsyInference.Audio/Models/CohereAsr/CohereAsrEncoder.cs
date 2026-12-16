using HartsyInference.Audio.Layers.Conformer;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.CohereAsr;

/// <summary>Cohere Transcribe's encoder: a three-stage convolutional subsampler (eight-fold in time and frequency), a stack of macaron Conformer
/// layers, and a closing RMS norm. The layers are the shared <see cref="ConformerLayer"/> configured for RMS pre-norms, gated SiLU feed-forwards,
/// per-head query and key norms and a folded batch norm after the depthwise convolution; this class only maps the checkpoint's keys onto them.
///
/// <para>Matrices stay in the checkpoint's BF16 and are read in place from the mapped file, which keeps the 2B model's encoder near 4 GB;
/// norm weights, biases and the convolution kernels are widened to F32. The batch norm is folded into the depthwise convolution at load,
/// so the forward pass has no batch-norm step.</para></summary>
public sealed class CohereAsrEncoder : IDisposable
{
    private readonly CohereAsrConfig _config;
    private readonly ConformerLayerConfig _layerConfig;
    private readonly ConformerLayer[] _layers;
    private readonly List<Tensor> _owned = [];
    private readonly Tensor _conv0Weight, _conv0Bias;
    private readonly Tensor _depthwise1Weight, _depthwise1Bias, _pointwise1Weight, _pointwise1Bias;
    private readonly Tensor _depthwise2Weight, _depthwise2Bias, _pointwise2Weight, _pointwise2Bias;
    private readonly Tensor _outWeight, _outBias;
    private readonly Tensor _finalNorm;
    private int _disposed;

    /// <summary>Binds the encoder to the checkpoint's tensors, naming the first one that is missing or mis-shaped.</summary>
    public CohereAsrEncoder(CohereAsrConfig config, IReadOnlyDictionary<string, Tensor> weights)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        _config = config;
        _layerConfig = ToLayerConfig(config);
        const string Family = "Cohere Transcribe encoder";
        int channels = config.SubsamplingChannels;
        Tensor F32(string key, params long[] shape) => CheckpointTensors.RequireF32(weights, Family, key, _owned, shape);
        const string pre = "encoder.pre_encode";
        _conv0Weight = F32($"{pre}.conv.0.weight", channels, 1, 3, 3);
        _conv0Bias = F32($"{pre}.conv.0.bias", channels);
        _depthwise1Weight = F32($"{pre}.conv.2.weight", channels, 1, 3, 3);
        _depthwise1Bias = F32($"{pre}.conv.2.bias", channels);
        _pointwise1Weight = F32($"{pre}.conv.3.weight", channels, channels, 1, 1);
        _pointwise1Bias = F32($"{pre}.conv.3.bias", channels);
        _depthwise2Weight = F32($"{pre}.conv.5.weight", channels, 1, 3, 3);
        _depthwise2Bias = F32($"{pre}.conv.5.bias", channels);
        _pointwise2Weight = F32($"{pre}.conv.6.weight", channels, channels, 1, 1);
        _pointwise2Bias = F32($"{pre}.conv.6.bias", channels);
        _outWeight = CheckpointTensors.Require(weights, Family, $"{pre}.out.weight", config.EncoderDim, config.SubsamplerFlatWidth);
        _outBias = F32($"{pre}.out.bias", config.EncoderDim);
        _finalNorm = F32("encoder.final_norm.weight", config.EncoderDim);
        _layers = new ConformerLayer[config.EncoderLayers];
        for (int i = 0; i < _layers.Length; i++)
        {
            _layers[i] = new ConformerLayer(_layerConfig, LoadLayer(weights, i));
        }
    }

    /// <summary>The shared layer's configuration for <paramref name="config"/>.</summary>
    public static ConformerLayerConfig ToLayerConfig(CohereAsrConfig config) => new()
    {
        Dim = config.EncoderDim,
        Heads = config.EncoderHeads,
        HeadDim = config.EncoderHeadDim,
        Intermediate = config.EncoderIntermediate,
        ConvKernel = config.ConvKernel,
        Norm = ConformerNormKind.RmsNorm,
        FeedForward = ConformerFeedForwardKind.Gated,
        FeedForwardActivation = ConformerActivation.Silu,
        ConvNorm = ConformerConvNormKind.FoldedBatchNorm,
        ConvActivation = ConformerActivation.Silu,
        FeedForwardBias = true,
        AttentionInputBias = false,
        AttentionOutputBias = true,
        ConvBias = true,
        QkNorm = true,
        FinalNorm = false,
        FeedForwardScale = config.FeedForwardScale,
        NormEps = config.NormEps,
        QkNormEps = config.NormEps,
        RopeTheta = config.EncoderRopeTheta,
    };

    /// <summary>The hidden state after the subsampler, to <see cref="Forward"/>'s tap callback.</summary>
    public const int SubsamplerTap = -1;

    /// <summary>Runs the encoder over <paramref name="features"/> <c>[frames, melBins]</c> and returns the normed output <c>[tokens, dim]</c>,
    /// freshly allocated for the caller.</summary>
    /// <param name="tap">Called with a layer index and that layer's output <c>[tokens, dim]</c> (before the closing norm) for each index in
    /// <paramref name="tapLayers"/>, and with <see cref="SubsamplerTap"/> and the subsampler's output when that is listed. The tensor is only valid
    /// during the call.</param>
    /// <param name="tapLayers">Layers to report.</param>
    public Tensor Forward(IBackend backend, Tensor features, Action<int, Tensor>? tap = null, IReadOnlySet<int>? tapLayers = null)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(features);
        if (features.Shape.Rank != 2 || features.Shape[1] != _config.MelBins)
        {
            throw new HartsyInferenceException($"The encoder takes features [frames, {_config.MelBins}]; got {features.Shape}.");
        }

        Tensor subsampled = Subsample(backend, features);
        int tokens = (int)subsampled.Shape[0];
        TensorShape shape = new(tokens, _config.EncoderDim);
        ConformerScratch? scratch = null;
        Tensor? first = null, second = null, result = null;
        try
        {
            scratch = new ConformerScratch(_layerConfig, tokens);
            first = new Tensor(shape, DType.F32);
            second = new Tensor(shape, DType.F32);
            if (tapLayers?.Contains(SubsamplerTap) == true)
            {
                tap?.Invoke(SubsamplerTap, subsampled);
            }

            Tensor current = subsampled;
            for (int i = 0; i < _layers.Length; i++)
            {
                Tensor next = ReferenceEquals(current, first) ? second : first;
                _layers[i].Forward(backend, current, next, scratch);
                current = next;
                if (tapLayers?.Contains(i) == true)
                {
                    tap?.Invoke(i, current);
                }
            }

            result = new Tensor(shape, DType.F32);
            backend.RmsNorm(result, current, _finalNorm, _config.NormEps);
            Tensor done = result;
            result = null;
            return done;
        }
        finally
        {
            result?.Dispose();
            scratch?.Dispose();
            subsampled.Dispose();
            first?.Dispose();
            second?.Dispose();
        }
    }

    /// <summary>Every tensor the backend should preload before a forward.</summary>
    public IEnumerable<Tensor> EnumerateWeights()
    {
        foreach (Tensor tensor in new[]
        {
            _conv0Weight, _conv0Bias, _depthwise1Weight, _depthwise1Bias, _pointwise1Weight, _pointwise1Bias, _depthwise2Weight,
            _depthwise2Bias, _pointwise2Weight, _pointwise2Bias, _outWeight, _outBias, _finalNorm,
        })
        {
            yield return tensor;
        }
        foreach (ConformerLayer layer in _layers)
        {
            foreach (Tensor tensor in layer.EnumerateWeights())
            {
                yield return tensor;
            }
        }
    }

    /// <summary>Frees the F32 copies this encoder made of the checkpoint's tensors; the checkpoint itself stays with its loader.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
        {
            return;
        }
        foreach (Tensor tensor in _owned)
        {
            tensor.Dispose();
        }
        _owned.Clear();
    }

    /// <summary>Conv(1 to C, stride 2) and SiLU, then two depthwise-separable stages (stride 2, then a pointwise mix and SiLU), flattened to one row per
    /// token and projected to the model width.</summary>
    private Tensor Subsample(IBackend backend, Tensor features)
    {
        int frames = (int)features.Shape[0];
        int mels = _config.MelBins;
        int channels = _config.SubsamplingChannels;
        int t1 = (frames - 1) / 2 + 1;
        int f1 = (mels - 1) / 2 + 1;
        int t2 = (t1 - 1) / 2 + 1, f2 = (f1 - 1) / 2 + 1;
        int t3 = (t2 - 1) / 2 + 1, f3 = (f2 - 1) / 2 + 1;
        using Tensor image = features.Reshape(new TensorShape(1, 1, frames, mels));
        Tensor stage1 = new(new TensorShape(1, channels, t1, f1), DType.F32);
        Tensor stage2 = new(new TensorShape(1, channels, t2, f2), DType.F32);
        Tensor stage2Mixed = new(new TensorShape(1, channels, t2, f2), DType.F32);
        Tensor stage3 = new(new TensorShape(1, channels, t3, f3), DType.F32);
        Tensor stage3Mixed = new(new TensorShape(1, channels, t3, f3), DType.F32);
        // One row of C x F values per token: the permute writes straight into the shape the projection reads, so no view of a device result is taken.
        Tensor rows = new(new TensorShape(t3, channels * f3), DType.F32);
        Tensor? projected = new(new TensorShape(t3, _config.EncoderDim), DType.F32);
        try
        {
            backend.Conv2D(stage1, image, _conv0Weight, _conv0Bias, 2, 2, 1, 1);
            backend.Silu(stage1, stage1);
            backend.Conv2dDepthwise(stage2, stage1, _depthwise1Weight, _depthwise1Bias, 2, 2, 1, 1);
            backend.Conv2D(stage2Mixed, stage2, _pointwise1Weight, _pointwise1Bias, 1, 1, 0, 0);
            backend.Silu(stage2Mixed, stage2Mixed);
            backend.Conv2dDepthwise(stage3, stage2Mixed, _depthwise2Weight, _depthwise2Bias, 2, 2, 1, 1);
            backend.Conv2D(stage3Mixed, stage3, _pointwise2Weight, _pointwise2Bias, 1, 1, 0, 0);
            backend.Silu(stage3Mixed, stage3Mixed);
            // [1, C, T, F] to [1, T, C, F]: one row of C x F values per token.
            backend.Permute0213(rows, stage3Mixed, channels, t3, f3);
            backend.Linear(projected, rows, _outWeight, _outBias);
            Tensor done = projected;
            projected = null;
            return done;
        }
        finally
        {
            stage1.Dispose();
            stage2.Dispose();
            stage2Mixed.Dispose();
            stage3.Dispose();
            stage3Mixed.Dispose();
            rows.Dispose();
            projected?.Dispose();
        }
    }

    private ConformerLayerWeights LoadLayer(IReadOnlyDictionary<string, Tensor> weights, int index)
    {
        const string Family = "Cohere Transcribe encoder";
        string p = $"encoder.layers.{index}";
        int dim = _config.EncoderDim;
        int inner = _config.EncoderIntermediate;
        Tensor Matrix(string key, params long[] shape) => CheckpointTensors.Require(weights, Family, $"{p}.{key}", shape);
        Tensor F32(string key, params long[] shape) => CheckpointTensors.RequireF32(weights, Family, $"{p}.{key}", _owned, shape);
        ConformerFeedForwardWeights FeedForward(string norm, string name) => new()
        {
            NormWeight = F32($"{norm}.weight", dim),
            Gate = Matrix($"{name}.gate_proj.weight", inner, dim),
            GateBias = F32($"{name}.gate_proj.bias", inner),
            Up = Matrix($"{name}.up_proj.weight", inner, dim),
            UpBias = F32($"{name}.up_proj.bias", inner),
            Down = Matrix($"{name}.down_proj.weight", dim, inner),
            DownBias = F32($"{name}.down_proj.bias", dim),
        };

        using Tensor taps = CheckpointTensors.Require(weights, Family, $"{p}.conv.depthwise_conv.weight", dim, 1, _config.ConvKernel).CastTo(DType.F32);
        (Tensor depthwise, Tensor depthwiseBias) = ConformerWeightFolding.FoldBatchNorm(
            taps,
            F32("conv.depthwise_conv.bias", dim),
            F32("conv.batch_norm.weight", dim),
            F32("conv.batch_norm.bias", dim),
            F32("conv.batch_norm.running_mean", dim),
            F32("conv.batch_norm.running_var", dim),
            BatchNormEps);
        _owned.Add(depthwise);
        _owned.Add(depthwiseBias);

        return new ConformerLayerWeights
        {
            FeedForward1 = FeedForward("norm_feed_forward1", "feed_forward1"),
            AttentionNormWeight = F32("norm_self_att.weight", dim),
            Query = Matrix("self_attn.linear_q.weight", dim, dim),
            Key = Matrix("self_attn.linear_k.weight", dim, dim),
            Value = Matrix("self_attn.linear_v.weight", dim, dim),
            Output = Matrix("self_attn.linear_out.weight", dim, dim),
            OutputBias = F32("self_attn.linear_out.bias", dim),
            QueryNormWeight = F32("self_attn.q_norm.weight", _config.EncoderHeadDim),
            KeyNormWeight = F32("self_attn.k_norm.weight", _config.EncoderHeadDim),
            ConvNormWeight = F32("norm_conv.weight", dim),
            ConvPointwise1 = F32("conv.pointwise_conv1.weight", 2 * dim, dim, 1),
            ConvPointwise1Bias = F32("conv.pointwise_conv1.bias", 2 * dim),
            ConvDepthwise = depthwise,
            ConvDepthwiseBias = depthwiseBias,
            ConvPointwise2 = F32("conv.pointwise_conv2.weight", dim, dim, 1),
            ConvPointwise2Bias = F32("conv.pointwise_conv2.bias", dim),
            FeedForward2 = FeedForward("norm_feed_forward2", "feed_forward2"),
        };
    }

    /// <summary>PyTorch's default <c>BatchNorm1d</c> epsilon, which the released model uses.</summary>
    private const float BatchNormEps = 1e-5f;
}
