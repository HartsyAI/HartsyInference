using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.CheckpointConverters;

/// <summary>Splits a Hunyuan3D-2 checkpoint into the three component weight dicts the pipeline loads: the shape <c>Dit</c>, the <c>ShapeVae</c> decoder, and the <c>Dinov2</c> image conditioner. Follows the project's converter pattern (detect layout → route keys by prefix → strip component prefix).
/// <para>Keys route by coarse prefix; the key layout was checked against the <c>tencent/Hunyuan3D-2</c> header (see <c>docs/Research/HUNYUAN3D_ARCHITECTURE.md</c>).</para></summary>
public static class Hunyuan3DCheckpointConverter
{
    /// <summary>Per-component weight dictionaries, keyed by the names each component's <c>LoadWeights</c> expects.</summary>
    public sealed class ConvertedWeights
    {
        public required Dictionary<string, Tensor> Dit { get; init; }
        public required Dictionary<string, Tensor> ShapeVae { get; init; }
        public required Dictionary<string, Tensor> Dinov2 { get; init; }
    }

    // Real tencent/Hunyuan3D-2 layout: DiT = `model.*`, ShapeVAE = `vae.*`, DINOv2-giant conditioner =
    // `conditioner.main_image_encoder.model.*` (strip the whole prefix → HF ViT `embeddings.*`/`encoder.layer.*`).
    private static readonly string[] VaePrefixes = ["vae.", "shapevae.", "shape_model."];
    private static readonly string[] DinoPrefixes = ["conditioner.main_image_encoder.model.", "conditioner.", "image_encoder.", "dinov2.", "dino."];
    private static readonly string[] DitPrefixes = ["model.", "denoiser.", "dit.", "transformer."];

    /// <summary>Routes every weight to its component, stripping the matched component prefix. Keys that don't match a VAE/DINO prefix default to the DiT bucket.</summary>
    public static ConvertedWeights Convert(IReadOnlyDictionary<string, Tensor> all)
    {
        ArgumentNullException.ThrowIfNull(all);
        Dictionary<string, Tensor> dit = new(), vae = new(), dino = new();

        foreach ((string key, Tensor t) in all)
        {
            (string component, string name) = Route(key);
            Dictionary<string, Tensor> target = component switch { "vae" => vae, "dino" => dino, _ => dit };
            target[name] = t;
        }

        return new ConvertedWeights { Dit = dit, ShapeVae = vae, Dinov2 = dino };
    }

    /// <summary>Returns the component (<c>vae</c>, <c>dino</c> or <c>dit</c>) and its local tensor name,
    /// so header-only callers can follow the same prefix precedence as <see cref="Convert"/>.</summary>
    internal static (string Component, string Name) Route(string key)
    {
        ArgumentNullException.ThrowIfNull(key);
        if (StripFirst(key, VaePrefixes) is { } vae) return ("vae", vae);
        if (StripFirst(key, DinoPrefixes) is { } dino) return ("dino", dino);
        return ("dit", StripFirst(key, DitPrefixes) ?? key);
    }

    private static string? StripFirst(string key, string[] prefixes)
    {
        foreach (string p in prefixes)
            if (key.StartsWith(p, StringComparison.Ordinal)) return key[p.Length..];
        return null;
    }
}
