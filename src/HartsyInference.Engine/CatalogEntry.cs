using HartsyInference.Engine.Worlds;

namespace HartsyInference.Engine;

/// <summary>One selectable model in the catalog: its CLI id, modality, backing architecture, and maturity.</summary>
public sealed record CatalogEntry
{
    /// <summary>Short CLI selector passed to <c>--model</c> (e.g. "sdxl", "qwen3", "whisper-large-v3").</summary>
    public required string Id { get; init; }

    /// <summary>Which command family this model belongs to.</summary>
    public required Modality Modality { get; init; }

    /// <summary>Human-readable model name for tables and menus.</summary>
    public required string DisplayName { get; init; }

    /// <summary>Underlying architecture family (e.g. "UNet", "MMDiT", "Qwen2", "flow-matching DiT").</summary>
    public required string Architecture { get; init; }

    /// <summary>Real-weight validation maturity.</summary>
    public required ModelStatus Status { get; init; }

    /// <summary>Whether the CLI can actually drive this model today. The engine supports every catalogued architecture,
    /// but the CLI's per-modality handlers currently wire only a subset; the rest are reachable via the SwarmUI
    /// extension or the library API. This keeps <c>hartsy list</c> honest about what <c>hartsy &lt;cmd&gt;</c> can run.</summary>
    public bool CliDrivable { get; init; }

    /// <summary>HuggingFace repo id used by <c>hartsy pull</c> when no local copy is given, when known.</summary>
    public string? HuggingFaceRepo { get; init; }

    /// <summary>Terms of the weights a user has to know before building on them, shown by <c>hartsy list</c> and <c>/admin/catalog</c>. Null when
    /// none is recorded here, which does not mean that there are none.</summary>
    public string? Licence { get; init; }

    /// <summary>The complete set of files this model needs to run (transformer + text encoder + VAE + …). When the
    /// model is selected but not present, the CLI offers to download exactly these into their target folders. Empty
    /// when no preset download is defined.</summary>
    public IReadOnlyList<ModelAsset> Assets { get; init; } = Array.Empty<ModelAsset>();

    /// <summary>Whether the loader reads every file of the model from the folder named with <c>--model-path</c> (SAM 3D Objects does), so that a folder holding the
    /// <see cref="Assets"/> is the install wherever the catalog would have put them. False for models whose loaders look their side files up under the catalog folders.</summary>
    public bool LoadsFromFolder { get; init; }

    /// <summary>What a world model accepts, checked before any weight loads. Null for every non-world entry; a
    /// catalog-less world spec gets the defaults.</summary>
    public WorldCapabilities? World { get; init; }

    /// <summary>Derivatives of this model (different quantizations or conversions), each with its own pinned download and
    /// the components it ships. Empty for a model with a single form; such a model's files are <see cref="Assets"/>.</summary>
    public IReadOnlyList<CatalogVariant> Variants { get; init; } = Array.Empty<CatalogVariant>();

    /// <summary>What the model is for beyond generation (background removal, alpha matte). Consumers test these flags rather than the id.</summary>
    public CatalogFeatures Features { get; init; }
}
