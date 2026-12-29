using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Backends.Rotary;
using HartsyInference.Core.Rope;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Audio.Models.Codecs.Oobleck;

/// <summary>EAR 44.1 kHz stereo decoder. Two rotary blocks condition Oobleck's 1024-sample hops.</summary>
public static class EarVae
{
    /// <summary>Decode normalized F32 [frames,64] to owned [1,2,samples] PCM. The caller owns all weights.</summary>
    public static Tensor Decode(IBackend backend, Tensor latent, Tensor mean, Tensor std,
        IReadOnlyDictionary<string, Tensor> weights, CancellationToken cancel = default)
    {
        if (latent.DType != DType.F32 || latent.Shape.Rank != 2 || latent.Shape[1] != 64 || latent.Shape[0] < 1)
            throw new ArgumentException("EAR expects [frames,64] F32 latents.", nameof(latent));
        int n = checked((int)latent.Shape[0]);
        using Tensor x = new(latent.Shape, DType.F32);
        backend.AffineBroadcastLastDim(x, latent, std, mean);
        using Tensor cos = new(new TensorShape(n, 32), DType.F32);
        using Tensor sin = new(cos.Shape, DType.F32);
        float[] positions = new float[n];
        for (int i = 0; i < n; i++)
            positions[i] = i;
        RopeFrequencyPlan plan = RopeFrequencyPlan.Create(new RopeSpec { AxisDims = [32], Theta = 10000 });
        MultiAxisRopeTables.BuildRows(plan, positions, n, RopeAngleOrder.MultiplyByInverse,
            RopeTableLayout.RotateHalf, 32, RopeTablePadding.Identity, cos.AsSpan<float>(), sin.AsSpan<float>());
        for (int i = 0; i < 2; i++)
        {
            cancel.ThrowIfCancellationRequested();
            string prefix = $"transformers.layers.{i}.";
            Tensor W(string name) => weights[prefix + name];
            using Tensor norm = new(x.Shape, DType.F32);
            backend.LayerNorm(norm, x, W("pre_norm.gamma"), W("pre_norm.beta"), 1e-5f);
            using Tensor packed = new(new TensorShape(n, 192), DType.F32);
            backend.Linear(packed, norm, W("self_attn.to_qkv.weight"), null);
            using Tensor q = new(x.Shape, DType.F32);
            using Tensor k = new(x.Shape, DType.F32);
            using Tensor v = new(x.Shape, DType.F32);
            backend.Split([q, k, v], packed, 1);
            backend.Rotary(RotaryCall.Rows(q, cos, sin, n, 2, 32, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
            backend.Rotary(RotaryCall.Rows(k, cos, sin, n, 2, 32, RotaryPairing.RotateHalf, RopeTableLayout.RotateHalf));
            using Tensor hq = new(new TensorShape(1, 2, n, 32), DType.F32);
            using Tensor hk = new(hq.Shape, DType.F32);
            using Tensor hv = new(hq.Shape, DType.F32);
            using Tensor result = new(hq.Shape, DType.F32);
            backend.Permute0213(hq, q, n, 2, 32);
            backend.Permute0213(hk, k, n, 2, 32);
            backend.Permute0213(hv, v, n, 2, 32);
            backend.ScaledDotProductAttention(result, hq, hk, hv, null, 1 / MathF.Sqrt(32), allowF16: true);
            backend.Permute0213(norm, result, 2, n, 32);
            backend.Linear(q, norm, W("self_attn.to_out.weight"), null);
            backend.Add(x, x, q);
            backend.LayerNorm(norm, x, W("ff_norm.gamma"), W("ff_norm.beta"), 1e-5f);
            using Tensor proj = new(new TensorShape(n, 512), DType.F32);
            using Tensor hidden = new(new TensorShape(n, 256), DType.F32);
            backend.Linear(proj, norm, W("ff.ff.0.proj.weight"), W("ff.ff.0.proj.bias"));
            backend.Glu(hidden, proj, new GluSpec(GluActivation.Silu, GluGateHalf.Second));
            backend.Linear(q, hidden, W("ff.ff.2.weight"), W("ff.ff.2.bias"));
            backend.Add(x, x, q);
        }
        using Tensor channels = new(new TensorShape(1, 64, n), DType.F32);
        backend.Transpose2D(channels, x, n, 64);
        using OobleckVae decoder = new(new OobleckConfig { DownsamplingRatios = [2, 4, 4, 4, 8] });
        decoder.LoadWeights(weights);
        return decoder.DecodeTiled(backend, channels, OobleckVae.DefaultCoreFrames, OobleckVae.DefaultHaloFrames, cancel);
    }
}
