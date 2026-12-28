using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.ThreeD.Models.ActionMeshV2;

/// <summary>F32 factorization of one pose using a borrowed checkpoint.</summary>
internal sealed class ActionMeshFactorization(IBackend ops, HfQuantCheckpoint source)
{
    private const int Width = 2048;
    private const int Heads = 16;
    private const int Size = 128;
    private const float RmsEps = 1.1920928955078125e-7f;

    private readonly ActionMeshLayers _layers = new(ops, source);

    private void Attend(Tensor output, Tensor x, string name)
    {
        int n = (int)x.Shape[0];
        using Tensor stacked = new(new TensorShape(n, 3 * Width), DType.F32);
        _layers.Linear(stacked, x, name + ".qkv", false);
        using Tensor q = new(x.Shape, DType.F32);
        using Tensor k = new(x.Shape, DType.F32);
        using Tensor v = new(x.Shape, DType.F32);
        ops.Split([q, k, v], stacked, 1);
        _layers.HeadNorm(q, name + ".q_norm", Size, RmsEps);
        _layers.HeadNorm(k, name + ".k_norm", Size, RmsEps);
        TensorShape map = new(1, Heads, n, Size);
        using Tensor tq = new(map, DType.F32);
        using Tensor tk = new(map, DType.F32);
        using Tensor tv = new(map, DType.F32);
        using Tensor context = new(map, DType.F32);
        ops.Permute0213(tq, q, n, Heads, Size);
        ops.Permute0213(tk, k, n, Heads, Size);
        ops.Permute0213(tv, v, n, Heads, Size);
        ops.ScaledDotProductAttention(context, tq, tk, tv, null, 1f);
        ops.Permute0213(v, context, Heads, n, Size);
        _layers.Linear(output, v, name + ".proj");
    }

    private void Refine(Tensor x, string path, int count, CancellationToken cancellationToken)
    {
        int n = (int)x.Shape[0];
        using Tensor norm = new(x.Shape, DType.F32);
        using Tensor buffer = new(x.Shape, DType.F32);
        using Tensor residual = new(x.Shape, DType.F32);
        using Tensor ffn = new(new TensorShape(n, 4 * Width), DType.F32);
        using Tensor activated = new(ffn.Shape, DType.F32);
        for (int i = 0; i < count; ++i)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string key = $"{path}.{i}.";
            _layers.Normalize(norm, x, key + "norm_attn");
            Attend(buffer, norm, key + "attn");
            ops.Add(residual, x, buffer);
            _layers.Normalize(norm, residual, key + "norm_mlp");
            _layers.Linear(ffn, norm, key + "mlp.fc1");
            ops.GeluErf(activated, ffn);
            _layers.Linear(buffer, activated, key + "mlp.fc2");
            ops.Add(x, residual, buffer);
        }
    }

    private void ProjectNodes(Tensor output, Tensor nodes)
    {
        int n = (int)nodes.Shape[0];
        using Tensor feature = new(new TensorShape(n, 57), DType.F32);
        using Tensor time = new(new TensorShape(n, 256), DType.F32);
        for (int row = 0; row < n; ++row)
        {
            ReadOnlySpan<float> point = nodes.AsReadOnlySpan<float>().Slice(row * 9, 9);
            Span<float> dst = feature.AsSpan<float>().Slice(row * 57, 57);
            point[..3].CopyTo(dst);
            point[3..].CopyTo(dst[51..]);
            for (int i = 0; i < 24; ++i)
                (dst[3 + i], dst[27 + i]) = MathF.SinCos(point[i / 8] * (1 << (i % 8)));
            Span<float> pos = time.AsSpan<float>().Slice(row * 256, 256);
            for (int i = 0; i < 128; ++i)
                (pos[i], pos[128 + i]) = MathF.SinCos(row * MathF.Exp(-MathF.Log(10000f) * i / 128));
        }
        using Tensor location = new(output.Shape, DType.F32);
        using Tensor index = new(output.Shape, DType.F32);
        _layers.Linear(location, feature, "node_proj_in");
        _layers.Linear(index, time, "node_index_embedder.linear");
        ops.Add(output, location, index);
    }

    /// <summary>Maps latent to identity with a decoupler checkpoint, or the inverse with a coupler checkpoint.</summary>
    internal void Forward(Tensor tokens, Tensor nodes, Tensor output, CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        int length = (int)tokens.Shape[0];
        if (tokens.Shape.Rank != 2 || length is < 1 or > 2048 || output.Shape.Rank != 2 || output.Shape[0] != length ||
            !(tokens.Shape[1] is 16 or 64) || !(output.Shape[1] is 16 or 64) ||
            nodes.Shape != new TensorShape(128, 9) || tokens.DType != DType.F32 || nodes.DType != DType.F32 || output.DType != DType.F32)
            throw new ArgumentException("Expected single-sequence F32 tokens and [128,9] pose.");
        using Tensor identities = new(new TensorShape(length, Width), DType.F32);
        using Tensor pose = new(new TensorShape(128, Width), DType.F32);
        _layers.Linear(identities, tokens, "token_proj_in");
        ProjectNodes(pose, nodes);
        Refine(identities, "token_blocks", 2, cancellationToken);
        Refine(pose, "node_blocks", 2, cancellationToken);
        using Tensor joint = new(new TensorShape(128 + length, Width), DType.F32);
        ops.Concat(joint, [pose, identities], 0);
        Refine(joint, "joint_blocks", 6, cancellationToken);
        using Tensor slots = joint.SliceRows(128, length);
        _layers.Normalize(identities, slots, "norm_out");
        _layers.Linear(output, identities, "proj_out");
    }
}
