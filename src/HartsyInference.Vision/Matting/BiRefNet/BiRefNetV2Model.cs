using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;
using HartsyInference.Vision.Dinov3;

namespace HartsyInference.Vision.Matting.BiRefNet;

/// <summary>BiRefNet-v2 in inference form: a DINOv3 ViT (L/16, or S+/16 for the lite checkpoint) whose raw output after four of its blocks is the feature
/// pyramid, a squeeze block on the last one, and the decoder. Output is the raw logit map; the caller applies the sigmoid.</summary>
internal sealed class BiRefNetV2Model : IBiRefNetNetwork
{
    private const string BackbonePrefix = "bb";

    private readonly BiRefNetWeights _weights = new();
    private readonly BiRefNetV2Squeeze _squeeze = new();
    private readonly BiRefNetV2Decoder _decoder = new();
    private Dinov3VisionEncoder? _backbone;
    private int[] _taps = [];
    private int _disposed;

    /// <summary>Whether <paramref name="weights"/> is a BiRefNet-v2 checkpoint.</summary>
    public static bool Matches(IReadOnlyDictionary<string, Tensor> weights) => weights.ContainsKey("decoder.pyramid_necks.0.weight");

    /// <inheritdoc/>
    public void LoadWeights(IReadOnlyDictionary<string, Tensor> converted)
    {
        ArgumentNullException.ThrowIfNull(converted);
        (Dinov2Preset preset, _taps) = Backbone(converted);
        // Upstream runs the whole network under bf16 autocast on CUDA; F16 attention is the engine's fused path and the closer one. The knob that keeps
        // attention out of TF32 asks for exact numbers, so it keeps F32 here too.
        _backbone = new Dinov3VisionEncoder(preset, EngineKnobs.SdpaNoTf32.Value ? Dinov3AttentionPrecision.Exact : Dinov3AttentionPrecision.F16);
        _backbone.LoadWeights(converted, BackbonePrefix);
        _squeeze.LoadWeights(converted, _weights);
        _decoder.LoadWeights(converted, _weights);
    }

    /// <inheritdoc/>
    public Tensor Forward(IBackend backend, Tensor image, Action<string, Tensor>? tap = null)
    {
        Dinov3VisionEncoder backbone = _backbone ?? throw new InvalidOperationException("Call LoadWeights first.");
        int h = (int)image.Shape[2], w = (int)image.Shape[3];
        if (h % 32 != 0 || w % 32 != 0)
            throw new ArgumentException($"BiRefNet input must have height and width divisible by 32; got {h}x{w}.", nameof(image));
        backend.PreloadWeights(backbone.EnumerateWeights());
        backend.PreloadWeights(_weights.Resident);

        Tensor[] features = backbone.EncodeIntermediates(backend, image, _taps);
        try
        {
            for (int i = 0; i < features.Length; i++)
            {
                Tensor map = PatchMap(backend, features[i], h / backbone.Preset.PatchSize, w / backbone.Preset.PatchSize);
                features[i].Dispose();
                features[i] = map;
                tap?.Invoke($"bb_{i}", map);
            }
            Tensor squeezed = _squeeze.Forward(backend, features[^1]);
            features[^1].Dispose();
            features[^1] = squeezed;
            tap?.Invoke("squeeze_out", squeezed);
            return _decoder.Forward(backend, image, features, tap);
        }
        finally
        {
            foreach (Tensor feature in features) feature.Dispose();
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _weights.Dispose();
        _backbone?.Dispose();
    }

    /// <summary>The backbone a checkpoint was built on, as upstream takes it from timm: no q, k or v bias and no final norm, and the four tapped blocks.</summary>
    private static (Dinov2Preset Preset, int[] Taps) Backbone(IReadOnlyDictionary<string, Tensor> weights)
    {
        long width = weights[$"{BackbonePrefix}.embeddings.cls_token"].Shape[2];
        bool gated = weights.ContainsKey($"{BackbonePrefix}.layer.0.mlp.gate_proj.weight");
        (Dinov2Preset preset, int[] taps) = (width, gated) switch
        {
            (1024, false) => (Dinov2Preset.V3Large16, new[] { 5, 11, 17, 23 }),
            (384, true) => (Dinov2Preset.V3Small16 with { Name = "vit_small_plus_patch16_dinov3", GatedMlp = true }, new[] { 3, 5, 7, 11 }),
            _ => throw new NotSupportedException($"No BiRefNet-v2 backbone is {width} wide with a {(gated ? "gated" : "plain")} MLP; known: ViT-L/16 (1024) and ViT-S+/16 (384, gated)."),
        };
        return (preset with { AttentionQkvBias = false, HasFinalNorm = false, RopeNormalizesByLongSide = true, RoundRopePeriodsToBf16 = false }, taps);
    }

    /// <summary>The patch tokens of <c>[1, prefix + h·w, C]</c> as <c>[1, C, h, w]</c>; the CLS and storage tokens are dropped.</summary>
    private static Tensor PatchMap(IBackend backend, Tensor tokens, int h, int w)
    {
        long count = tokens.Shape[1], channels = tokens.Shape[2], patches = (long)h * w;
        Tensor map = new(new TensorShape(1, channels, h, w), DType.F32);
        backend.CopyStrided(map, tokens, StridedCopySpec.Gather(StridedView.Of([count, channels]).Slice(0, count - patches, patches).Permute([1, 0])));
        return map;
    }
}
