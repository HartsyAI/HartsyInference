using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Swin;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>Upstream <c>InwardReferenceModule</c>: the image cut into overlapping patches of one decoder cell each, projected to 96 channels, and gated by the
/// decoder feature. The four coarse stages gate with attention inside 16 × 16 windows (<c>SemanticallyGuidedGateWindowAttn</c>); the full-resolution one gates
/// with convolutions (<c>SemanticallyGuidedGateConv</c>).</summary>
internal sealed class BiRefNetV2InwardReference(bool windowed)
{
    private const int Window = 16, HeadDim = 16;
    private const float Overlap = 0.2f;

    private readonly BiRefNetV2Conv _block1 = new(gelu: true), _block2 = new(gelu: true);
    private BiRefNetV2Conv? _compress;
    private readonly BiRefNetV2Conv _query = new(), _keyValue = new(), _project = new(), _windowGate = new();
    private readonly BiRefNetV2Conv _alignSemantic = new(), _alignDetail = new(), _point = new(), _depthwise = new(), _depthwisePoint = new(), _convGate = new();
    private Tensor? _normW, _normB;

    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, BiRefNetWeights weights)
    {
        string convs = $"{prefix}.ipt_blk", gate = $"{prefix}.gate";
        _compress = w.ContainsKey($"{convs}.compress.proj.weight")
            ? new BiRefNetV2Conv(gelu: true).Load(w, $"{convs}.compress.proj", $"{convs}.compress.norm", weights) : null;
        _block1.Load(w, $"{convs}.blocks.0", $"{convs}.blocks.1", weights);
        _block2.Load(w, $"{convs}.blocks.3", $"{convs}.blocks.4", weights);
        if (windowed)
        {
            _query.Load(w, $"{gate}.q_proj.0", $"{gate}.q_proj.1", weights);
            _keyValue.Load(w, $"{gate}.kv_proj.0", $"{gate}.kv_proj.1", weights);
            _project.Load(w, $"{gate}.out_proj", null, weights);
            _windowGate.Load(w, $"{gate}.gate_proj", null, weights);
            return;
        }
        _alignSemantic.Load(w, $"{gate}.conv_sem_align", null, weights);
        _alignDetail.Load(w, $"{gate}.conv_det_align", null, weights);
        _point.Load(w, $"{gate}.branch_1x1", null, weights);
        _depthwise.Load(w, $"{gate}.branch_3x3.0", null, weights);
        _depthwisePoint.Load(w, $"{gate}.branch_3x3.1", null, weights);
        _normW = weights.Take(w[$"{gate}.norm.weight"]);
        _normB = weights.Take(w[$"{gate}.norm.bias"]);
        _convGate.Load(w, $"{gate}.conv_out", null, weights);
    }

    /// <summary>The gated reference at the size of <paramref name="feature"/>.</summary>
    public Tensor Forward(IBackend backend, Tensor image, Tensor feature)
    {
        Tensor x = Patches(backend, image, (int)(image.Shape[2] / feature.Shape[2]));
        foreach (BiRefNetV2Conv? conv in (ReadOnlySpan<BiRefNetV2Conv?>)[_compress, _block1, _block2])
        {
            if (conv is null) continue;
            Tensor next = conv.Forward(backend, x);
            x.Dispose();
            x = next;
        }
        using Tensor detail = x;
        using Tensor logits = windowed ? WindowGate(backend, feature, detail) : ConvGate(backend, feature, detail);
        using Tensor gate = BiRefNetOps.Sigmoid(backend, logits);
        Tensor o = new(detail.Shape, DType.F32);
        backend.Mul(o, detail, gate);
        return o;
    }

    /// <summary>Upstream <c>image2patches</c> with overlap: every <paramref name="cell"/>-pixel cell with a fifth of its size more on each side (reflected at the
    /// border), its pixels stacked as channels <c>c · side² + row · side + column</c>.</summary>
    internal static Tensor Patches(IBackend backend, Tensor image, int cell)
    {
        long c = image.Shape[1], h = image.Shape[2], w = image.Shape[3];
        int margin = (int)(Overlap * cell), side = cell + 2 * margin;
        using Tensor? reflected = margin == 0 ? null : new Tensor(new TensorShape(1, c, h + 2 * margin, w + 2 * margin), DType.F32);
        if (reflected is not null)
            backend.Pad(reflected, image, new PadSpec(PadMode.Reflect, [0, 0, margin, margin], [0, 0, margin, margin]));
        long rowStride = w + 2 * margin, planeStride = rowStride * (h + 2 * margin);
        Tensor patches = new(new TensorShape(1, c * side * side, h / cell, w / cell), DType.F32);
        backend.CopyStrided(patches, reflected ?? image, StridedCopySpec.Gather(
            new StridedView([c, side, side, h / cell, w / cell], [planeStride, rowStride, 1, rowStride * cell, cell])));
        return patches;
    }

    /// <summary>The detail attends the decoder feature inside each window; upstream resizes nothing here, because both maps already have one size. A map that is
    /// no multiple of the window is padded with zeros after the projections and attends them unmasked, as upstream does (no catalog size needs it).</summary>
    private Tensor WindowGate(IBackend backend, Tensor semantic, Tensor detail)
    {
        int h = (int)detail.Shape[2], w = (int)detail.Shape[3], width = _query.Channels, heads = width / HeadDim;
        using Tensor queryMap = _query.Forward(backend, detail);
        using Tensor keyValueMap = _keyValue.Forward(backend, semantic);
        bool whole = h <= Window && w <= Window;   // a map no larger than a window attends as a whole, without padding
        using SwinWindowLayout? layout = whole ? null : new SwinWindowLayout(h, w, Window, shift: 0);
        int windows = layout?.Windows ?? 1, area = whole ? h * w : Window * Window;

        using Tensor queries = Rows(queryMap, width), both = Rows(keyValueMap, 2 * width);
        using Tensor keys = new(queries.Shape, DType.F32), values = new(queries.Shape, DType.F32);
        backend.SliceLastDim(keys, both, 0);
        backend.SliceLastDim(values, both, width);
        using Tensor attended = AttentionLayer.Shared(heads, HeadDim, computeDType: DType.F32)
            .AttendHeadMajorOperands(backend, HeadMajor(queries), HeadMajor(keys), HeadMajor(values), default);
        Tensor rows = new(queries.Shape, DType.F32);
        backend.Permute0213(rows, attended, heads, area, HeadDim);
        if (layout is not null)
        {
            Tensor tokens = layout.ToTokens(backend, rows, width);
            rows.Dispose();
            rows = tokens;
        }
        using Tensor map = new(detail.Shape, DType.F32);
        backend.Transpose2D(map, rows, h * w, width);
        rows.Dispose();
        using Tensor projected = _project.Forward(backend, map);
        return _windowGate.Forward(backend, projected);

        // The map's positions as rows, in window order.
        Tensor Rows(Tensor source, int channels)
        {
            Tensor tokens = SwinOps.ChannelsToTokens(backend, source, channels, h * w);
            if (layout is null) return tokens;
            Tensor ordered = layout.ToWindows(backend, tokens, channels);
            tokens.Dispose();
            return ordered;
        }

        Tensor HeadMajor(Tensor source)
        {
            Tensor split = new(new TensorShape(windows, heads, area, HeadDim), DType.F32);
            backend.Permute0213(split, source, area, heads, HeadDim);
            return split;
        }
    }

    private Tensor ConvGate(IBackend backend, Tensor semantic, Tensor detail)
    {
        using Tensor a = _alignSemantic.Forward(backend, semantic), b = _alignDetail.Forward(backend, detail);
        using Tensor both = BiRefNetOps.Concat(backend, a, b);
        using Tensor point = _point.Forward(backend, both);
        using Tensor local = _depthwise.Forward(backend, both);
        using Tensor localPoint = _depthwisePoint.Forward(backend, local);
        using Tensor sum = BiRefNetOps.Add(backend, point, localPoint);
        using Tensor normed = BiRefNetV2Conv.Normalize(backend, sum, _normW!, _normB!, 1e-6f);
        backend.GeluErf(normed, normed);
        return _convGate.Forward(backend, normed);
    }
}
