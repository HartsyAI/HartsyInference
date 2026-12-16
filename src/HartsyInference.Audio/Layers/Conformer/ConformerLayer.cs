using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Layers.Conformer;

/// <summary>One macaron Conformer layer over a single sequence <c>[tokens, dim]</c>: half-step feed-forward, rotary self-attention,
/// gated depthwise convolution module, a second half-step feed-forward and an optional closing LayerNorm. The variant switches live in
/// <see cref="ConformerLayerConfig"/>; the tensors come in as <see cref="ConformerLayerWeights"/>, so a model owns only its key mapping.
///
/// <para>Attention runs through <see cref="IBackend.ScaledDotProductAttention"/> on head-major operands, never the decode-tuned flash path.</para></summary>
public sealed class ConformerLayer
{
    private readonly ConformerLayerConfig _config;
    private readonly ConformerLayerWeights _weights;
    private readonly AttentionLayer _attention;

    /// <summary>Binds the layer to its weights after checking that every tensor the config needs is present.</summary>
    public ConformerLayer(ConformerLayerConfig config, ConformerLayerWeights weights)
    {
        ArgumentNullException.ThrowIfNull(config);
        ArgumentNullException.ThrowIfNull(weights);
        config.Validate();
        RequireWeights(config, weights);
        _config = config;
        _weights = weights;
        _attention = new AttentionLayer(new AttentionLayerConfig
        {
            Heads = config.Heads, KvHeads = config.Heads, HeadDim = config.HeadDim, ComputeDType = DType.F32,
            AllowF16 = config.AllowF16Attention,
        });
    }

    /// <summary>Every tensor the layer reads, for a caller that places the weights ahead of a forward.</summary>
    public IEnumerable<Tensor> EnumerateWeights() => _weights.Enumerate();

    /// <summary>Runs the layer from <paramref name="input"/> into <paramref name="output"/>; the two must be different buffers and
    /// <paramref name="input"/> is only read.</summary>
    public void Forward(IBackend backend, Tensor input, Tensor output, ConformerScratch scratch)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(scratch);
        if (input.Shape.Rank != 2 || input.Shape[1] != _config.Dim)
        {
            throw new ArgumentException($"A Conformer layer takes [tokens, {_config.Dim}]; got {input.Shape}.", nameof(input));
        }
        // The residual steps alternate between two carriers so no op reads and writes the same storage.
        FeedForward(backend, input, scratch.CarrierA, scratch, _weights.FeedForward1);
        Attention(backend, scratch.CarrierA, scratch.CarrierB, scratch);
        Convolution(backend, scratch.CarrierB, scratch.CarrierA, scratch);
        if (_config.FinalNorm)
        {
            FeedForward(backend, scratch.CarrierA, scratch.CarrierB, scratch, _weights.FeedForward2);
            backend.LayerNorm(output, scratch.CarrierB, _weights.FinalNormWeight!, _weights.FinalNormBias!, _config.NormEps);
            return;
        }
        FeedForward(backend, scratch.CarrierA, output, scratch, _weights.FeedForward2);
    }

    private static void RequireWeights(ConformerLayerConfig config, ConformerLayerWeights weights)
    {
        bool layerNorm = config.Norm == ConformerNormKind.LayerNorm;
        RequireFeedForward(config, weights.FeedForward1, "FeedForward1");
        RequireFeedForward(config, weights.FeedForward2, "FeedForward2");
        Require(!layerNorm || weights.AttentionNormBias is not null, "AttentionNormBias");
        Require(!layerNorm || weights.ConvNormBias is not null, "ConvNormBias");
        Require(!config.AttentionInputBias || (weights.QueryBias is not null && weights.KeyBias is not null && weights.ValueBias is not null),
            "the query, key and value biases");
        Require(!config.AttentionOutputBias || weights.OutputBias is not null, "OutputBias");
        Require(!config.QkNorm || (weights.QueryNormWeight is not null && weights.KeyNormWeight is not null), "the query and key norms");
        Require(!config.ConvBias || (weights.ConvPointwise1Bias is not null && weights.ConvDepthwiseBias is not null
            && weights.ConvPointwise2Bias is not null), "the convolution biases");
        Require(config.ConvNorm != ConformerConvNormKind.LayerNormGelu
            || (weights.ConvInnerNormWeight is not null && weights.ConvInnerNormBias is not null), "the inner convolution norm");
        Require(!config.FinalNorm || (weights.FinalNormWeight is not null && weights.FinalNormBias is not null), "the closing norm");
    }

    private static void RequireFeedForward(ConformerLayerConfig config, ConformerFeedForwardWeights weights, string name)
    {
        Require(config.Norm == ConformerNormKind.RmsNorm || weights.NormBias is not null, $"{name}.NormBias");
        Require(config.FeedForward != ConformerFeedForwardKind.SwiGlu || weights.Gate is not null, $"{name}.Gate");
        Require(!config.FeedForwardBias || (weights.UpBias is not null && weights.DownBias is not null
            && (weights.Gate is null || weights.GateBias is not null)), $"the {name} biases");
    }

    private static void Require(bool present, string what)
    {
        if (!present)
        {
            throw new ArgumentException($"The Conformer config needs {what}, which the weights do not carry.", "weights");
        }
    }

    private void Norm(IBackend backend, Tensor output, Tensor input, Tensor weight, Tensor? bias)
    {
        if (_config.Norm == ConformerNormKind.RmsNorm)
        {
            backend.RmsNorm(output, input, weight, _config.NormEps);
            return;
        }
        backend.LayerNorm(output, input, weight, bias!, _config.NormEps);
    }

    /// <summary>Pre-normed feed-forward folded into the residual at <see cref="ConformerLayerConfig.FeedForwardScale"/>.</summary>
    private void FeedForward(IBackend backend, Tensor input, Tensor output, ConformerScratch scratch, ConformerFeedForwardWeights weights)
    {
        Norm(backend, scratch.Normed, input, weights.NormWeight, weights.NormBias);
        if (_config.FeedForward == ConformerFeedForwardKind.SwiGlu)
        {
            backend.Linear(scratch.Gate, scratch.Normed, weights.Gate!, weights.GateBias);
            backend.Silu(scratch.Activated, scratch.Gate);
            backend.Linear(scratch.Hidden, scratch.Normed, weights.Up, weights.UpBias);
            backend.Mul(scratch.Gate, scratch.Activated, scratch.Hidden);
            backend.Linear(scratch.Projected, scratch.Gate, weights.Down, weights.DownBias);
        }
        else
        {
            backend.Linear(scratch.Hidden, scratch.Normed, weights.Up, weights.UpBias);
            backend.GeluErf(scratch.Activated, scratch.Hidden);
            backend.Linear(scratch.Projected, scratch.Activated, weights.Down, weights.DownBias);
        }
        backend.AffineMix(output, input, scratch.Projected, 1f, _config.FeedForwardScale);
    }

    private void Attention(IBackend backend, Tensor input, Tensor output, ConformerScratch scratch)
    {
        int tokens = (int)input.Shape[0];
        int heads = _config.Heads;
        int headDim = _config.HeadDim;
        Norm(backend, scratch.Normed, input, _weights.AttentionNormWeight, _weights.AttentionNormBias);
        backend.Linear(scratch.Query, scratch.Normed, _weights.Query, _weights.QueryBias);
        backend.Linear(scratch.Key, scratch.Normed, _weights.Key, _weights.KeyBias);
        backend.Linear(scratch.Value, scratch.Normed, _weights.Value, _weights.ValueBias);
        Tensor query = scratch.Query;
        Tensor key = scratch.Key;
        if (_config.QkNorm)
        {
            backend.RmsNorm(scratch.QueryNormed, scratch.Query, _weights.QueryNormWeight!, _config.QkNormEps);
            backend.RmsNorm(scratch.KeyNormed, scratch.Key, _weights.KeyNormWeight!, _config.QkNormEps);
            query = scratch.QueryNormed;
            key = scratch.KeyNormed;
        }

        // Split-half rotary on queries and keys only.
        backend.Rotary(RotaryCall.TokenMajor(query, scratch.RopeCos, scratch.RopeSin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
        backend.Rotary(RotaryCall.TokenMajor(key, scratch.RopeCos, scratch.RopeSin, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));

        backend.Permute0213(scratch.QueryHeads, query, tokens, heads, headDim);
        backend.Permute0213(scratch.KeyHeads, key, tokens, heads, headDim);
        backend.Permute0213(scratch.ValueHeads, scratch.Value, tokens, heads, headDim);
        _attention.AttendHeadMajorOperands(backend, scratch.QueryHeads, scratch.KeyHeads, scratch.ValueHeads, default,
            OperandOwnership.None, scratch.AttentionHeads);
        backend.Permute0213(scratch.AttentionTokens, scratch.AttentionHeads, heads, tokens, headDim);

        backend.Linear(scratch.Attention, scratch.AttentionTokens, _weights.Output, _weights.OutputBias);
        backend.Add(output, input, scratch.Attention);
    }

    /// <summary>Pointwise expansion, gated linear unit over the channels, depthwise convolution, the module's norm and activation, and a
    /// pointwise contraction, added to the residual.</summary>
    private void Convolution(IBackend backend, Tensor input, Tensor output, ConformerScratch scratch)
    {
        int tokens = (int)input.Shape[0];
        int dim = _config.Dim;
        int pad = _config.ConvKernel / 2;
        Norm(backend, scratch.Normed, input, _weights.ConvNormWeight, _weights.ConvNormBias);
        backend.Transpose2D(scratch.ConvChannels, scratch.Normed, tokens, dim);
        backend.Conv1d(scratch.ConvGate, scratch.ConvChannels, _weights.ConvPointwise1, _weights.ConvPointwise1Bias,
            stride: 1, padLeft: 0, padRight: 0, dilation: 1, groups: 1);

        // GLU over the channel axis: the first half gated by a sigmoid of the second.
        backend.Split(scratch.GluHalves, scratch.ConvGate, dim: 1);
        backend.Sigmoid(scratch.ConvGated, scratch.ConvGateRight);
        backend.Mul(scratch.ConvChannels, scratch.ConvGateLeft, scratch.ConvGated);

        backend.Conv1d(scratch.ConvDepthwise, scratch.ConvChannels, _weights.ConvDepthwise, _weights.ConvDepthwiseBias,
            stride: 1, padLeft: pad, padRight: pad, dilation: 1, groups: dim);
        if (_config.ConvNorm == ConformerConvNormKind.LayerNormGelu)
        {
            backend.Transpose2D(scratch.ConvTokens, scratch.ConvDepthwise, dim, tokens);
            backend.LayerNorm(scratch.Normed, scratch.ConvTokens, _weights.ConvInnerNormWeight!, _weights.ConvInnerNormBias!,
                _config.NormEps);
            backend.Transpose2D(scratch.ConvChannels, scratch.Normed, tokens, dim);
            backend.GeluErf(scratch.ConvGated, scratch.ConvChannels);
        }
        else
        {
            backend.Silu(scratch.ConvGated, scratch.ConvDepthwise);
        }
        backend.Conv1d(scratch.ConvDepthwise, scratch.ConvGated, _weights.ConvPointwise2, _weights.ConvPointwise2Bias,
            stride: 1, padLeft: 0, padRight: 0, dilation: 1, groups: 1);
        backend.Transpose2D(scratch.ConvTokens, scratch.ConvDepthwise, dim, tokens);
        backend.Add(output, input, scratch.ConvTokens);
    }
}
