using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Upstream <c>BasicDecBlkDualBranch</c>: a 64-channel bottleneck with a boundary branch (two depthwise convolutions) and a context branch
/// (<c>LKABlock</c>: large-kernel attention, then a feed-forward), blended by a learned gate, plus a projected shortcut.</summary>
internal sealed class BiRefNetV2DecoderBlock
{
    private const float PlainNormEps = 1e-5f, FusionWeight = 0.1f;

    private readonly BiRefNetV2Conv _shortcut = new(), _in = new(gelu: true), _out = new();
    private readonly BiRefNetV2Conv _boundary1 = new(gelu: true), _boundary2 = new();
    private readonly BiRefNetV2Conv _projectIn = new(gelu: true), _near = new(), _far = new(dilation: 3), _mix = new(), _projectOut = new();
    private readonly BiRefNetV2Conv _expand = new(gelu: true), _reduce = new(), _gate = new(), _fusion = new();
    private Tensor? _norm1W, _norm1B, _norm2W, _norm2B;

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, BiRefNetWeights weights)
    {
        string dual = $"{prefix}.dual_branch", context = $"{dual}.context_branch";
        _shortcut.Load(w, $"{prefix}.shortcut.0", $"{prefix}.shortcut.1", weights);
        _in.Load(w, $"{prefix}.conv_in", $"{prefix}.norm_in", weights);
        _out.Load(w, $"{prefix}.conv_out", $"{prefix}.norm_out", weights);
        _boundary1.Load(w, $"{dual}.boundary_branch.0", $"{dual}.boundary_branch.1", weights);
        _boundary2.Load(w, $"{dual}.boundary_branch.3", $"{dual}.boundary_branch.4", weights);
        _norm1W = weights.Take(w[$"{context}.norm1.weight"]);
        _norm1B = weights.Take(w[$"{context}.norm1.bias"]);
        _projectIn.Load(w, $"{context}.proj_in", null, weights);
        _near.Load(w, $"{context}.lka.dw", null, weights);
        _far.Load(w, $"{context}.lka.dw_dilated", null, weights);
        _mix.Load(w, $"{context}.lka.pw", null, weights);
        _projectOut.Load(w, $"{context}.proj_out", null, weights);
        _norm2W = weights.Take(w[$"{context}.norm2.weight"]);
        _norm2B = weights.Take(w[$"{context}.norm2.bias"]);
        _expand.Load(w, $"{context}.ffn.fc1", null, weights);
        _reduce.Load(w, $"{context}.ffn.fc2", null, weights);
        _gate.Load(w, $"{dual}.fusion_gate.0", null, weights);
        _fusion.Load(w, $"{dual}.fusion_proj", null, weights);
    }

    public Tensor Forward(IBackend backend, Tensor x)
    {
        using Tensor bottleneck = _in.Forward(backend, x);
        using Tensor fused = DualBranch(backend, bottleneck);
        using Tensor expanded = _out.Forward(backend, fused);
        using Tensor identity = _shortcut.Forward(backend, x);
        return BiRefNetOps.Add(backend, expanded, identity);
    }

    /// <summary><c>gate · boundary + (1 − gate) · context + 0.1 · fusion</c>.</summary>
    private Tensor DualBranch(IBackend backend, Tensor x)
    {
        using Tensor edges = _boundary1.Forward(backend, x);
        using Tensor boundary = _boundary2.Forward(backend, edges);
        using Tensor context = Context(backend, x);
        using Tensor both = BiRefNetOps.Concat(backend, boundary, context);
        using Tensor logits = _gate.Forward(backend, both);
        using Tensor gate = BiRefNetOps.Sigmoid(backend, logits);
        using Tensor fusion = _fusion.Forward(backend, both);
        using Tensor difference = new(x.Shape, DType.F32);
        backend.AffineMix(difference, boundary, context, 1f, -1f);
        using Tensor gated = new(x.Shape, DType.F32);
        backend.Mul(gated, gate, difference);
        using Tensor blended = BiRefNetOps.Add(backend, context, gated);
        Tensor o = new(x.Shape, DType.F32);
        backend.AffineMix(o, blended, fusion, 1f, FusionWeight);
        return o;
    }

    private Tensor Context(IBackend backend, Tensor x)
    {
        using Tensor normed = BiRefNetV2Conv.Normalize(backend, x, _norm1W!, _norm1B!, 1e-6f);
        using Tensor projected = _projectIn.Forward(backend, normed);
        using Tensor near = _near.Forward(backend, projected);
        using Tensor far = _far.Forward(backend, near);
        using Tensor attention = _mix.Forward(backend, far);
        using Tensor attended = new(x.Shape, DType.F32);
        backend.Mul(attended, projected, attention);
        using Tensor update = _projectOut.Forward(backend, attended);
        using Tensor residual = BiRefNetOps.Add(backend, x, update);

        using Tensor normed2 = BiRefNetV2Conv.Normalize(backend, residual, _norm2W!, _norm2B!, PlainNormEps);
        using Tensor expanded = _expand.Forward(backend, normed2);
        using Tensor reduced = _reduce.Forward(backend, expanded);
        return BiRefNetOps.Add(backend, residual, reduced);
    }
}
