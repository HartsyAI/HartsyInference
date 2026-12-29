using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Gating;
using HartsyInference.Core.Layers.Attention;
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
            AttentionLayer attention = new(
                new AttentionLayerConfig { Heads = 2, KvHeads = 2, HeadDim = 32, Projection = AttentionProjection.FusedSlice, AllowF16 = true },
                new AttentionLayerWeights { Qkv = W("self_attn.to_qkv.weight"), Output = W("self_attn.to_out.weight") });
            QkRotation rotation = new(QkRotationKind.RotateHalf, cos, sin);
            using Tensor rows = norm.Reshape(new TensorShape(1, n, 64));
            using Tensor attended = attention.Forward(backend, rows, rows, new AttentionCallContext { QueryRotation = rotation, KeyRotation = rotation });
            using Tensor residual = attended.Reshape(x.Shape);
            backend.Add(x, x, residual);
            backend.LayerNorm(norm, x, W("ff_norm.gamma"), W("ff_norm.beta"), 1e-5f);
            using Tensor proj = new(new TensorShape(n, 512), DType.F32);
            using Tensor hidden = new(new TensorShape(n, 256), DType.F32);
            backend.Linear(proj, norm, W("ff.ff.0.proj.weight"), W("ff.ff.0.proj.bias"));
            backend.Glu(hidden, proj, new GluSpec(GluActivation.Silu, GluGateHalf.Second));
            backend.Linear(norm, hidden, W("ff.ff.2.weight"), W("ff.ff.2.bias"));
            backend.Add(x, x, norm);
        }
        using Tensor channels = new(new TensorShape(1, 64, n), DType.F32);
        backend.Transpose2D(channels, x, n, 64);
        using OobleckVae decoder = new(new OobleckConfig { DownsamplingRatios = [2, 4, 4, 4, 8] });
        decoder.LoadWeights(weights);
        return decoder.DecodeTiled(backend, channels, OobleckVae.DefaultCoreFrames, OobleckVae.DefaultHaloFrames, cancel);
    }
}
