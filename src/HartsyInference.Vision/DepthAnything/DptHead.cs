using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.DepthAnything;

/// <summary>DPT head of Depth-Anything-V2: four backbone taps are projected to per-branch widths, resized to a
/// 4×/2×/1×/½× feature pyramid, unified to <c>features</c> channels (3×3, no bias), fused coarse→fine through
/// residual-conv-unit fusion blocks (bilinear <c>align_corners=True</c> upsampling to the next skip's size), and
/// decoded by the output convs to a single-channel relative-depth map at <c>14·patchGrid</c> resolution.
/// Matches the official <c>DPTHead</c> with <c>use_bn=False</c>, <c>use_clstoken=False</c>. All math routes
/// through <see cref="IBackend"/>.</summary>
public sealed class DptHead
{
    private readonly int _inChannels;
    private readonly int _features;
    private readonly int[] _outChannels;

    private readonly Tensor?[] _projW = new Tensor?[4];
    private readonly Tensor?[] _projB = new Tensor?[4];
    private Tensor? _resize0W, _resize0B;   // ConvTranspose2d k4 s4
    private Tensor? _resize1W, _resize1B;   // ConvTranspose2d k2 s2
    private Tensor? _resize3W, _resize3B;   // Conv2d k3 s2 p1
    private readonly Tensor?[] _layerRnW = new Tensor?[4];
    private readonly FusionBlock[] _refinenets = new FusionBlock[4];
    private Tensor? _outConv1W, _outConv1B;
    private Tensor? _outConv2AW, _outConv2AB;
    private Tensor? _outConv2BW, _outConv2BB;
    private Tensor? _skyAW, _skyAB, _skyBW, _skyBB;   // Depth Anything 3 mono/metric: sky_output_conv2, a second decoder on the shared output_conv1 features

    public DptHead(int inChannels, int features, int[] outChannels)
    {
        if (outChannels.Length != 4)
            throw new ArgumentException($"DPT head expects 4 reassemble widths; got {outChannels.Length}.", nameof(outChannels));
        _inChannels = inChannels;
        _features = features;
        _outChannels = outChannels;
        for (int i = 0; i < 4; i++) _refinenets[i] = new FusionBlock();
    }

    /// <summary>Loads the official checkpoint's <c>depth_head.*</c> tensors. <paramref name="coarsestHasSkipUnit"/> false is for a checkpoint whose coarsest
    /// fusion block has no <c>resConfUnit1</c> (Depth Anything 3 builds it without one); every other block always needs it. <paramref name="skyHead"/> also loads the
    /// <c>scratch.sky_output_conv2</c> decoder of Depth Anything 3's mono and metric models (<see cref="ForwardWithSky"/>). <paramref name="outputConvs"/> false is for a head
    /// with its own output layers (a <c>proj</c> and a <c>proj_conf</c> convolution), which loads only the reassemble, unify and fusion parts.</summary>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix = "depth_head", bool coarsestHasSkipUnit = true, bool skyHead = false,
        bool outputConvs = true)
    {
        string p = prefix.Length == 0 ? "" : prefix + ".";
        for (int i = 0; i < 4; i++)
        {
            _projW[i] = Dinov2VisionEncoder.F32(Need(w, $"{p}projects.{i}.weight", (long)_outChannels[i] * _inChannels));
            _projB[i] = Dinov2VisionEncoder.F32(Need(w, $"{p}projects.{i}.bias", _outChannels[i]));
            _layerRnW[i] = Dinov2VisionEncoder.F32(Need(w, $"{p}scratch.layer{i + 1}_rn.weight", 9L * _features * _outChannels[i]));
            _refinenets[i].LoadWeights(w, $"{p}scratch.refinenet{i + 1}", hasSkipUnit: i < 3 || coarsestHasSkipUnit);
        }
        _resize0W = Dinov2VisionEncoder.F32(Need(w, $"{p}resize_layers.0.weight", 16L * _outChannels[0] * _outChannels[0]));
        _resize0B = Dinov2VisionEncoder.F32(Need(w, $"{p}resize_layers.0.bias", _outChannels[0]));
        _resize1W = Dinov2VisionEncoder.F32(Need(w, $"{p}resize_layers.1.weight", 4L * _outChannels[1] * _outChannels[1]));
        _resize1B = Dinov2VisionEncoder.F32(Need(w, $"{p}resize_layers.1.bias", _outChannels[1]));
        _resize3W = Dinov2VisionEncoder.F32(Need(w, $"{p}resize_layers.3.weight", 9L * _outChannels[3] * _outChannels[3]));
        _resize3B = Dinov2VisionEncoder.F32(Need(w, $"{p}resize_layers.3.bias", _outChannels[3]));
        if (!outputConvs) return;
        _outConv1W = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv1.weight"]);
        _outConv1B = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv1.bias"]);
        _outConv2AW = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv2.0.weight"]);
        _outConv2AB = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv2.0.bias"]);
        _outConv2BW = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv2.2.weight"]);
        _outConv2BB = Dinov2VisionEncoder.F32(w[$"{p}scratch.output_conv2.2.bias"]);
        if (!skyHead) return;
        _skyAW = Dinov2VisionEncoder.F32(w[$"{p}scratch.sky_output_conv2.0.weight"]);
        _skyAB = Dinov2VisionEncoder.F32(w[$"{p}scratch.sky_output_conv2.0.bias"]);
        _skyBW = Dinov2VisionEncoder.F32(w[$"{p}scratch.sky_output_conv2.2.weight"]);
        _skyBB = Dinov2VisionEncoder.F32(w[$"{p}scratch.sky_output_conv2.2.bias"]);
    }

    // A named refusal in place of a bare KeyNotFoundException, and a check of the element count the architecture gives the tensor.
    private static Tensor Need(IReadOnlyDictionary<string, Tensor> w, string key, long elements)
    {
        if (!w.TryGetValue(key, out Tensor? t))
            throw new InvalidOperationException($"DPT head weight '{key}' is missing.");
        if (t.ElementCount != elements)
            throw new InvalidOperationException($"DPT head weight '{key}' is {t.Shape} ({t.ElementCount} values), expected {elements} values.");
        return t;
    }

    public IEnumerable<Tensor> EnumerateWeights()
    {
        Tensor?[] flat =
        [
            _projW[0], _projB[0], _projW[1], _projB[1], _projW[2], _projB[2], _projW[3], _projB[3],
            _resize0W, _resize0B, _resize1W, _resize1B, _resize3W, _resize3B,
            _layerRnW[0], _layerRnW[1], _layerRnW[2], _layerRnW[3],
            _outConv1W, _outConv1B, _outConv2AW, _outConv2AB, _outConv2BW, _outConv2BB,
            _skyAW, _skyAB, _skyBW, _skyBB,
        ];
        foreach (Tensor? t in flat) if (t is not null) yield return t;
        foreach (FusionBlock f in _refinenets) foreach (Tensor t in f.EnumerateWeights()) yield return t;
    }

    /// <summary>Decodes the four tapped patch-token features <c>[B, gridH·gridW, hidden]</c> into a
    /// relative-depth map <c>[B, 1, 14·gridH, 14·gridW]</c> (already ReLU'd, ≥ 0).
    /// <paramref name="tap"/> receives named intermediates for the parity harness.</summary>
    public Tensor Forward(IBackend backend, Tensor[] patchFeatures, int gridH, int gridW, Action<string, Tensor>? tap = null)
    {
        Tensor[] rn = Unify(backend, Reassemble(backend, patchFeatures, gridH, gridW, null, tap), tap);
        Tensor path = Fuse(backend, rn, _refinenets, _features, tap);
        Tensor logits = OutputConvs(backend, path, gridH * 14, gridW * 14, null);
        Tensor relu = new(logits.Shape, DType.F32);
        backend.LeakyRelu(relu, logits, 0f);
        logits.Dispose();
        return relu;
    }

    /// <summary>Depth Anything 3's single-view decoder (<c>DPT</c> with <c>use_sky_head</c>): the same reassemble, fusion and shared <c>output_conv1</c> features as
    /// <see cref="Forward"/>, then two decoders on those features. Depth is <c>exp</c> of the main logits (<c>[B, 1, 14·gridH, 14·gridW]</c>, positive); sky is the ReLU of the
    /// sky logits (<c>[B, 1, H, W]</c>, not a probability: upstream thresholds it at 0.3 and 0.5). The caller owns both. Needs <c>skyHead</c> weights.</summary>
    internal (Tensor Depth, Tensor Sky) ForwardWithSky(IBackend backend, Tensor[] patchFeatures, int gridH, int gridW, Action<string, Tensor>? tap = null)
    {
        if (_skyAW is null) throw new InvalidOperationException("The head was loaded without a sky decoder.");
        Tensor[] rn = Unify(backend, Reassemble(backend, patchFeatures, gridH, gridW, null, tap), tap);
        Tensor path = Fuse(backend, rn, _refinenets, _features, tap);
        using Tensor up = UpsampleOutput(backend, path, gridH * 14, gridW * 14, tap);
        Tensor depthLogits = DecodeOutput(backend, up, _outConv2AW!, _outConv2AB!, _outConv2BW!, _outConv2BB!);
        tap?.Invoke("depth_logits", depthLogits);
        Tensor depth = new(depthLogits.Shape, DType.F32);
        backend.Exp(depth, depthLogits);
        depthLogits.Dispose();
        Tensor skyLogits = DecodeOutput(backend, up, _skyAW, _skyAB!, _skyBW!, _skyBB!);
        tap?.Invoke("sky_logits", skyLogits);
        Tensor sky = new(skyLogits.Shape, DType.F32);
        backend.LeakyRelu(sky, skyLogits, 0f);
        skyLogits.Dispose();
        return (depth, sky);
    }

    /// <summary>Reassemble: <c>[B,N,C]</c> → <c>[B,C,gridH,gridW]</c> → 1×1 project → <paramref name="afterProject"/> (in place; Depth Anything 3 adds its UV
    /// position embedding here) → per-branch resize (4×, 2×, 1×, ½×). The caller owns the four maps.</summary>
    internal Tensor[] Reassemble(IBackend backend, Tensor[] patchFeatures, int gridH, int gridW, Action<Tensor>? afterProject, Action<string, Tensor>? tap)
    {
        if (patchFeatures.Length != 4)
            throw new ArgumentException($"DPT head expects 4 tapped features; got {patchFeatures.Length}.", nameof(patchFeatures));
        int batch = (int)patchFeatures[0].Shape[0];
        int numPatches = gridH * gridW;
        Tensor[] layers = new Tensor[4];
        for (int i = 0; i < 4; i++)
        {
            Tensor feat = patchFeatures[i];
            if (feat.Shape[1] != numPatches || feat.Shape[2] != _inChannels)
                throw new ArgumentException($"Tap {i} must be [B,{numPatches},{_inChannels}]; got {feat.Shape}.");
            Tensor chw = new(new TensorShape(batch, _inChannels, numPatches), DType.F32);
            backend.Transpose2D(chw, feat, numPatches, _inChannels);
            Tensor grid = chw.Reshape(new TensorShape(batch, _inChannels, gridH, gridW));
            Tensor proj = new(new TensorShape(batch, _outChannels[i], gridH, gridW), DType.F32);
            backend.Conv2D(proj, grid, _projW[i]!, _projB[i]!, 1, 1, 0, 0);
            chw.Dispose();
            afterProject?.Invoke(proj);
            layers[i] = Resize(backend, proj, i, gridH, gridW);
            tap?.Invoke($"layer_{i + 1}", layers[i]);
        }
        return layers;
    }

    /// <summary>Unify channel widths (3×3, no bias) → the <c>scratch.layerN_rn</c> features. Disposes <paramref name="layers"/>; the caller owns the result.</summary>
    internal Tensor[] Unify(IBackend backend, Tensor[] layers, Action<string, Tensor>? tap)
    {
        int batch = (int)layers[0].Shape[0];
        Tensor[] rn = new Tensor[4];
        for (int i = 0; i < 4; i++)
        {
            rn[i] = new Tensor(new TensorShape(batch, _features, layers[i].Shape[2], layers[i].Shape[3]), DType.F32);
            backend.Conv2D(rn[i], layers[i], _layerRnW[i]!, null, 1, 1, 1, 1);
            layers[i].Dispose();
            tap?.Invoke($"layer_{i + 1}_rn", rn[i]);
        }
        return rn;
    }

    /// <summary>Coarse→fine fusion through <paramref name="refinenets"/>. refinenet4 has no skip input; refinenet1 upsamples by exactly 2×. Disposes
    /// <paramref name="rn"/> unless <paramref name="ownsRn"/> is false (a second chain reads the same features); the caller owns the result (the output of refinenet1).
    /// <paramref name="finestScale"/> is how much refinenet1 upsamples (2 for Depth Anything; 1 for a head that keeps the finest feature's size).</summary>
    internal static Tensor Fuse(IBackend backend, Tensor[] rn, FusionBlock[] refinenets, int features, Action<string, Tensor>? tap, string tapSuffix = "",
        bool ownsRn = true, int finestScale = 2)
    {
        Tensor path = refinenets[3].Forward(backend, rn[3], null, (int)rn[2].Shape[2], (int)rn[2].Shape[3], features);
        tap?.Invoke("path_4" + tapSuffix, path);
        for (int i = 2; i >= 0; i--)
        {
            int outH = i > 0 ? (int)rn[i - 1].Shape[2] : (int)rn[0].Shape[2] * finestScale;
            int outW = i > 0 ? (int)rn[i - 1].Shape[3] : (int)rn[0].Shape[3] * finestScale;
            Tensor next = refinenets[i].Forward(backend, path, rn[i], outH, outW, features);
            path.Dispose();
            if (ownsRn) rn[i].Dispose();
            path = next;
            tap?.Invoke($"path_{i + 1}{tapSuffix}", path);
        }
        if (ownsRn) rn[3].Dispose();
        return path;
    }

    /// <summary>The main branch's output convs: 3×3 → half features, bilinear to <paramref name="height"/>×<paramref name="width"/> (<c>align_corners=True</c>),
    /// <paramref name="beforeConv2"/> (in place), 3×3 → 32, ReLU, 1×1 → the checkpoint's output channels. Returns the raw logits <c>[B, outChannels, H, W]</c>;
    /// disposes <paramref name="path"/>.</summary>
    internal Tensor OutputConvs(IBackend backend, Tensor path, int height, int width, Action<Tensor>? beforeConv2)
    {
        Tensor up = UpsampleOutput(backend, path, height, width);
        beforeConv2?.Invoke(up);
        Tensor logits = DecodeOutput(backend, up, _outConv2AW!, _outConv2AB!, _outConv2BW!, _outConv2BB!);
        up.Dispose();
        return logits;
    }

    /// <summary>The shared neck: <c>output_conv1</c> (3×3 → half the features) then bilinear to <paramref name="height"/>×<paramref name="width"/> (<c>align_corners=True</c>).
    /// Disposes <paramref name="path"/>; the caller owns the result.</summary>
    private Tensor UpsampleOutput(IBackend backend, Tensor path, int height, int width, Action<string, Tensor>? tap = null)
    {
        int batch = (int)path.Shape[0], half = _features / 2;
        Tensor c1 = new(new TensorShape(batch, half, path.Shape[2], path.Shape[3]), DType.F32);
        backend.Conv2D(c1, path, _outConv1W!, _outConv1B!, 1, 1, 1, 1);
        path.Dispose();
        tap?.Invoke("output_conv1", c1);
        Tensor up = new(new TensorShape(batch, half, height, width), DType.F32);
        backend.InterpolateBilinear2D(up, c1, alignCorners: true);
        c1.Dispose();
        return up;
    }

    /// <summary>One output decoder on the shared features: 3×3 → 32, ReLU, 1×1 → the decoder's channels. Leaves <paramref name="up"/> alone; the caller owns the logits.</summary>
    private static Tensor DecodeOutput(IBackend backend, Tensor up, Tensor conv2W, Tensor conv2B, Tensor outW, Tensor outB)
    {
        int batch = (int)up.Shape[0];
        Tensor c2 = new(new TensorShape(batch, 32, up.Shape[2], up.Shape[3]), DType.F32);
        backend.Conv2D(c2, up, conv2W, conv2B, 1, 1, 1, 1);
        Tensor c2r = new(c2.Shape, DType.F32);
        backend.LeakyRelu(c2r, c2, 0f);
        c2.Dispose();
        Tensor logits = new(new TensorShape(batch, outW.Shape[0], c2r.Shape[2], c2r.Shape[3]), DType.F32);
        backend.Conv2D(logits, c2r, outW, outB, 1, 1, 0, 0);
        c2r.Dispose();
        return logits;
    }

    /// <summary>The four main-branch fusion blocks.</summary>
    internal FusionBlock[] Refinenets => _refinenets;

    /// <summary>Per-branch resize: ConvTranspose 4×/2× for the two fine taps, identity for the third,
    /// strided 3×3 conv (½×) for the coarsest.</summary>
    private Tensor Resize(IBackend backend, Tensor proj, int branch, int gridH, int gridW)
    {
        switch (branch)
        {
            case 0:
            {
                Tensor o = new(new TensorShape(proj.Shape[0], _outChannels[0], gridH * 4, gridW * 4), DType.F32);
                backend.ConvTranspose2d(o, proj, _resize0W!, _resize0B!, 4, 4, 0, 0);
                proj.Dispose();
                return o;
            }
            case 1:
            {
                Tensor o = new(new TensorShape(proj.Shape[0], _outChannels[1], gridH * 2, gridW * 2), DType.F32);
                backend.ConvTranspose2d(o, proj, _resize1W!, _resize1B!, 2, 2, 0, 0);
                proj.Dispose();
                return o;
            }
            case 2:
                return proj;
            default:
            {
                int oh = (gridH + 2 - 3) / 2 + 1, ow = (gridW + 2 - 3) / 2 + 1;
                Tensor o = new(new TensorShape(proj.Shape[0], _outChannels[3], oh, ow), DType.F32);
                backend.Conv2D(o, proj, _resize3W!, _resize3B!, 2, 2, 1, 1);
                proj.Dispose();
                return o;
            }
        }
    }

    /// <summary>DPT's residual conv unit, <c>x + conv2(relu(conv1(relu(x))))</c> with both convolutions 3×3, pad 1, keeping the width; Depth Pro 2's decoder
    /// uses it too. The caller owns the result.</summary>
    internal static Tensor ResidualConvUnit(IBackend backend, Tensor x, Tensor c1W, Tensor c1B, Tensor c2W, Tensor c2B)
    {
        using Tensor act = new(x.Shape, DType.F32);
        backend.LeakyRelu(act, x, 0f);
        using Tensor mid = new(x.Shape, DType.F32);
        backend.Conv2D(mid, act, c1W, c1B, 1, 1, 1, 1);
        backend.LeakyRelu(mid, mid, 0f);
        Tensor output = new(x.Shape, DType.F32);
        backend.Conv2D(output, mid, c2W, c2B, 1, 1, 1, 1);
        backend.Add(output, output, x);
        return output;
    }

    /// <summary>One DPT feature-fusion block: optional skip through a residual conv unit, a second residual
    /// conv unit, bilinear <c>align_corners=True</c> resize to the target size, then a 1×1 out conv.</summary>
    internal sealed class FusionBlock
    {
        private Tensor? _outW, _outB;
        private Tensor? _rcu1C1W, _rcu1C1B, _rcu1C2W, _rcu1C2B;
        private Tensor? _rcu2C1W, _rcu2C1B, _rcu2C2W, _rcu2C2B;

        public void LoadWeights(IReadOnlyDictionary<string, Tensor> w, string prefix, bool hasSkipUnit = true)
        {
            _outW = Dinov2VisionEncoder.F32(w[$"{prefix}.out_conv.weight"]);
            _outB = Dinov2VisionEncoder.F32(w[$"{prefix}.out_conv.bias"]);
            // The coarsest block takes no skip input, and Depth Anything 3's checkpoints leave its (unused) first unit out.
            if (hasSkipUnit)
            {
                _rcu1C1W = Dinov2VisionEncoder.F32(w[$"{prefix}.resConfUnit1.conv1.weight"]);
                _rcu1C1B = Dinov2VisionEncoder.F32(w[$"{prefix}.resConfUnit1.conv1.bias"]);
                _rcu1C2W = Dinov2VisionEncoder.F32(w[$"{prefix}.resConfUnit1.conv2.weight"]);
                _rcu1C2B = Dinov2VisionEncoder.F32(w[$"{prefix}.resConfUnit1.conv2.bias"]);
            }
            _rcu2C1W = Dinov2VisionEncoder.F32(w[$"{prefix}.resConfUnit2.conv1.weight"]);
            _rcu2C1B = Dinov2VisionEncoder.F32(w[$"{prefix}.resConfUnit2.conv1.bias"]);
            _rcu2C2W = Dinov2VisionEncoder.F32(w[$"{prefix}.resConfUnit2.conv2.weight"]);
            _rcu2C2B = Dinov2VisionEncoder.F32(w[$"{prefix}.resConfUnit2.conv2.bias"]);
        }

        public IEnumerable<Tensor> EnumerateWeights()
        {
            Tensor?[] all = [_outW, _outB, _rcu1C1W, _rcu1C1B, _rcu1C2W, _rcu1C2B, _rcu2C1W, _rcu2C1B, _rcu2C2W, _rcu2C2B];
            foreach (Tensor? t in all) if (t is not null) yield return t;
        }

        public Tensor Forward(IBackend backend, Tensor x, Tensor? skip, int outH, int outW, int features)
        {
            Tensor cur;
            if (skip is not null)
            {
                Tensor res = ResidualConvUnit(backend, skip, _rcu1C1W!, _rcu1C1B!, _rcu1C2W!, _rcu1C2B!);
                cur = new Tensor(x.Shape, DType.F32);
                backend.Add(cur, x, res);
                res.Dispose();
            }
            else
            {
                cur = x;
            }

            Tensor r2 = ResidualConvUnit(backend, cur, _rcu2C1W!, _rcu2C1B!, _rcu2C2W!, _rcu2C2B!);
            if (!ReferenceEquals(cur, x)) cur.Dispose();
            Tensor up = new(new TensorShape(r2.Shape[0], features, outH, outW), DType.F32);
            backend.InterpolateBilinear2D(up, r2, alignCorners: true);
            r2.Dispose();
            Tensor outp = new(up.Shape, DType.F32);
            backend.Conv2D(outp, up, _outW!, _outB!, 1, 1, 0, 0);
            up.Dispose();
            return outp;
        }
    }
}
