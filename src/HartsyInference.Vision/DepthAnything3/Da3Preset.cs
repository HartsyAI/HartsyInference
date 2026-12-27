using HartsyInference.Core.Tensors;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.Vision.DepthAnything3;

/// <summary>Configuration of a Depth Anything 3 any-view model (ByteDance-Seed, <c>depth-anything/DA3-SMALL</c> and <c>-BASE</c>): a DINOv2 ViT whose blocks from
/// <see cref="AltStart"/> on alternate between per-view and all-view attention, with the Q/K LayerNorm and rotary positions those blocks add, feeding a dual
/// DPT head (depth and ray maps) and a camera decoder. Mirrors the <c>config.json</c> of each repo.</summary>
public sealed record Da3Preset
{
    /// <summary>Hub-style identifier.</summary>
    public required string Name { get; init; }

    /// <summary>The DINOv2 backbone (patch 14, no registers). Its final LayerNorm uses torch's default 1e-5 while the blocks use 1e-6
    /// (<see cref="Dinov2Preset.FinalNormEps"/>).</summary>
    public required Dinov2Preset Backbone { get; init; }

    /// <summary>The first block that carries Q/K norm and RoPE; from it on every odd block attends across all views. Upstream's <c>alt_start</c>,
    /// <c>qknorm_start</c> and <c>rope_start</c> are one number in every shipped config. -1 is a single-view model (<see cref="IsSingleView"/>).</summary>
    public required int AltStart { get; init; }

    /// <summary>Zero-based blocks whose outputs the head reads.</summary>
    public required int[] OutLayers { get; init; }

    /// <summary>DPT fusion width.</summary>
    public required int Features { get; init; }

    /// <summary>Per-tap projection widths of the four reassemble branches.</summary>
    public required int[] OutChannels { get; init; }

    /// <summary>A tap is <c>[last per-view block output | normed current output]</c>, twice the backbone width (<c>cat_token</c>, true in every any-view config).</summary>
    public bool CatToken { get; init; } = true;

    /// <summary>Channels of the head's tapped features.</summary>
    public int HeadWidth => Backbone.HiddenSize * (CatToken ? 2 : 1);

    /// <summary>True for the mono and metric models: a plain DINOv2 (no camera token, Q/K norm, RoPE or all-view attention) feeding a single DPT head with a sky decoder.
    /// They run each image on its own (<see cref="Da3SingleViewModel"/>).</summary>
    public bool IsSingleView => AltStart < 0;

    /// <summary>DA3-SMALL: ViT-S/14, 34.3M parameters.</summary>
    public static Da3Preset Small => new()
    {
        Name = "depth-anything/DA3-SMALL", Backbone = Dinov2Preset.Small with { FinalNormEps = 1e-5f }, AltStart = 4, OutLayers = [5, 7, 9, 11],
        Features = 64, OutChannels = [48, 96, 192, 384],
    };

    /// <summary>DA3-BASE: ViT-B/14, 135M parameters.</summary>
    public static Da3Preset Base => new()
    {
        Name = "depth-anything/DA3-BASE", Backbone = Dinov2Preset.Base with { FinalNormEps = 1e-5f }, AltStart = 4, OutLayers = [5, 7, 9, 11],
        Features = 128, OutChannels = [96, 192, 384, 768],
    };

    /// <summary>DA3MONO-LARGE and DA3METRIC-LARGE: ViT-L/14 (335M, 24 blocks tapped at 4, 11, 17, 23) with a 256-wide DPT head. The two repos share this shape and
    /// their tensors cannot tell them apart; only what the caller knows (the catalog row) does. The head's output is the same <c>exp</c> depth in both: the mono model's is
    /// relative, the metric model's is canonical depth that <c>focal·depth/300</c> turns into metres.</summary>
    public static Da3Preset SingleViewLarge => new()
    {
        Name = "depth-anything/DA3-SINGLE-VIEW-LARGE", Backbone = Dinov2Preset.Large with { FinalNormEps = 1e-5f }, AltStart = -1, OutLayers = [4, 11, 17, 23],
        Features = 256, OutChannels = [256, 512, 1024, 1024], CatToken = false,
    };

    /// <summary>The released model a DA3 checkpoint (official or Comfy-Org repack) was trained as, read from its tensors: the backbone width and block count, the first
    /// block with a Q/K norm, and the head's widths. A file with no camera token and a sky decoder is the single-view large model (<see cref="SingleViewLarge"/>; mono or
    /// metric is the caller's to say). Throws for a file whose shape no released size has, rather than building a model the weights don't fit.</summary>
    public static Da3Preset FromWeights(IReadOnlyDictionary<string, Tensor> weights) =>
        FromShapes(weights, static tensor => tensor.Shape);

    internal static Da3Preset FromShapes<T>(IReadOnlyDictionary<string, T> weights, Func<T, TensorShape> shape)
    {
        Da3Layout layout = Da3Layout.Detect(weights);
        if (!weights.ContainsKey(layout.BackboneKey(layout.CameraTokenName)))
        {
            TensorShape token = shape(weights[layout.BackboneKey(layout.ClsTokenName)]);
            if (weights.ContainsKey($"{layout.Root}head.scratch.sky_output_conv2.0.weight") && token[token.Rank - 1] == 1024 && layout.CountBlocks(weights) == 24)
                return SingleViewLarge;
            throw new NotSupportedException("This Depth Anything 3 checkpoint has no camera token and is not the 1024-wide, 24-block mono/metric large model with a sky decoder; "
                + "only DA3-SMALL, DA3-BASE, DA3MONO-LARGE and DA3METRIC-LARGE are supported.");
        }
        if (!weights.ContainsKey($"{layout.Root}head.scratch.refinenet1_aux.out_conv.weight"))
            throw new NotSupportedException("The checkpoint has no auxiliary (ray) head; only the dual-head any-view models are supported.");

        TensorShape cls = shape(weights[layout.BackboneKey(layout.ClsTokenName)]);
        int hidden = (int)cls[cls.Rank - 1];
        int blocks = layout.CountBlocks(weights);
        int altStart = layout.FirstQkNormBlock(weights, blocks);
        int[] outChannels = [.. Enumerable.Range(0, 4).Select(i => (int)shape(weights[$"{layout.Root}head.projects.{i}.weight"])[0])];
        int features = (int)shape(weights[$"{layout.Root}head.scratch.layer1_rn.weight"])[0];

        (Dinov2Preset Backbone, int[] Taps, string Name)? size = (hidden, blocks) switch
        {
            (384, 12) => (Dinov2Preset.Small, [5, 7, 9, 11], "depth-anything/DA3-SMALL"),
            (768, 12) => (Dinov2Preset.Base, [5, 7, 9, 11], "depth-anything/DA3-BASE"),
            _ => null,
        };
        if (size is null || altStart < 0)
        {
            throw new NotSupportedException(
                $"Depth Anything 3 checkpoint with a {hidden}-wide, {blocks}-block backbone (alternating attention from block {altStart}) is not a supported size (Small 384×12, Base 768×12).");
        }
        return new Da3Preset
        {
            Name = size.Value.Name, Backbone = size.Value.Backbone with { FinalNormEps = 1e-5f }, AltStart = altStart, OutLayers = size.Value.Taps,
            Features = features, OutChannels = outChannels,
        };
    }
}
