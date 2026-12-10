using System.Text.Json;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Registry;

namespace HartsyInference.Engine.Recipes.Image;

/// <summary>What a caller asks of a Ming-Image package. <see cref="Path"/> is a package directory (component configs, or a
/// legacy <c>inference_profile.json</c>) or a transformer file. <see cref="Variant"/> names the build of an unidentified file;
/// it never overrides a file the manifest identifies. <see cref="TextEncoderPath"/> and <see cref="VaePath"/> are optional
/// components supplied by the caller; an unidentified one loads with a "pairing not verified" warning.</summary>
public sealed record MingImageRequest(string Path, string? Variant = null, string? TextEncoderPath = null, string? VaePath = null);

/// <summary>The task a package is about to serve. <see cref="MingImagePackageResolver.RequireSupported"/> refuses the ones the
/// engine does not implement yet, by name.</summary>
public enum MingImageTask
{
    /// <summary>Text to image (Design, 0.2).</summary>
    TextToImage,

    /// <summary>Image edit: needs the vision tower and a reference-image path, a later milestone.</summary>
    Edit,

    /// <summary>Layer decomposition (Design-Layer), a later milestone.</summary>
    LayerDecomposition,
}

/// <summary>One component of a resolved package.</summary>
/// <param name="Kind">Which component this is.</param>
/// <param name="Path">The file (or, for a directory VAE, the <c>vae</c> folder).</param>
/// <param name="Identified">True when the manifest or a validated config identifies the component.</param>
/// <param name="Sha256">The SHA-256 read for this file, or null when it was not read (its size matches no manifest row).</param>
/// <param name="Evidence">Where the identity came from, in words for logs and errors.</param>
public sealed record MingImageComponent(MingImageComponentKind Kind, string Path, bool Identified, string? Sha256, string Evidence);

/// <summary>A resolved Ming-Image package: the capability and release the engine acts on, with where each came from.
/// <see cref="Release"/> is <see cref="MingImageRelease.Unidentified"/> for a directory whose transformer is not in the manifest
/// and that no caller variant names.</summary>
public sealed record MingImagePackage
{
    /// <summary>The path the caller gave.</summary>
    public required string Path { get; init; }

    /// <summary>The transformer's capability: Design (<c>zero_masked</c>) or Design-Layer (<c>learned</c>).</summary>
    public required MingImageCapability Capability { get; init; }

    /// <summary>The release, or Unidentified.</summary>
    public required MingImageRelease Release { get; init; }

    /// <summary>How capability and release were decided.</summary>
    public required string Evidence { get; init; }

    /// <summary>The transformer.</summary>
    public required MingImageComponent Transformer { get; init; }

    /// <summary>The text encoder, when one was given.</summary>
    public MingImageComponent? TextEncoder { get; init; }

    /// <summary>The VAE: from <c>vae/config.json</c> in a directory, or the caller's file.</summary>
    public MingImageComponent? Vae { get; init; }

    /// <summary>Non-fatal findings, such as an unverified pairing. Each is also logged.</summary>
    public IReadOnlyList<string> Warnings { get; init; } = [];
}

/// <summary>A package contradiction, an incomplete package, or an unidentified file the caller did not name. Thrown by name; nothing is guessed.</summary>
public sealed class MingImagePackageException : HartsyInferenceException
{
    /// <summary>Creates the exception with a message that names the package file.</summary>
    public MingImagePackageException(string message) : base(message)
    {
    }
}

/// <summary>Header and config facts about one file, gathered before the pure decision runs.</summary>
/// <param name="Path">The file (or transformer folder for a sharded directory).</param>
/// <param name="Bytes">The file size, or -1 when it is not one file.</param>
/// <param name="Sha256">The SHA-256, read only when some manifest row has this size; null otherwise.</param>
/// <param name="CapPad">Whether the tensor names include <c>cap_pad_token</c>.</param>
/// <param name="XPad">Whether the tensor names include <c>x_pad_token</c>.</param>
public sealed record MingImageFact(string Path, long Bytes, string? Sha256 = null, bool CapPad = false, bool XPad = false);

/// <summary>A component-config profile already validated against upstream's rules: the capability it declares and the file it came from.</summary>
/// <param name="Capability">The declared capability.</param>
/// <param name="Source">The config file(s) the capability came from, for evidence and errors.</param>
/// <param name="VaeValidated">True when <c>vae/config.json</c> was read and validated; a legacy root profile does not read it.</param>
public sealed record MingImageConfigProfile(MingImageCapability Capability, string Source, bool VaeValidated = false);

/// <summary>Everything <see cref="MingImagePackageResolver.Decide"/> needs, gathered by <see cref="MingImagePackageResolver.ResolveAsync"/>
/// (or built directly by a test). Pure data: no file is read by the decision.</summary>
/// <param name="Path">The package path the caller gave.</param>
/// <param name="IsDirectory">True for a package directory.</param>
/// <param name="Configs">The validated component-config profile of a directory; null for a single file.</param>
/// <param name="Transformer">The transformer facts.</param>
/// <param name="Variant">The caller's variant, or null.</param>
/// <param name="TextEncoder">The caller's text encoder, or null.</param>
/// <param name="Vae">The caller's VAE file, or null.</param>
public sealed record MingImageEvidence(string Path, bool IsDirectory, MingImageConfigProfile? Configs, MingImageFact Transformer,
    ModelVariant? Variant, MingImageFact? TextEncoder, MingImageFact? Vae);

/// <summary>The one Ming-Image package resolver. The engine's CLI, HTTP API, and the SwarmUI extension call it; so does the
/// generation path. Identity is the manifest's SHA-256 (after a size match), the directory's validated component configs, or the
/// caller's variant for an unidentified file. A filename never decides it. Pad-token keys never select a capability: they are
/// checked against it.</summary>
public static class MingImagePackageResolver
{
    /// <summary>Resolves a package: reads headers, configs and (for a size match only) the file's SHA-256, then decides.</summary>
    /// <exception cref="FileNotFoundException">The path does not exist.</exception>
    /// <exception cref="MingImagePackageException">The package is contradictory, incomplete or unidentified.</exception>
    /// <exception cref="ArgumentException">The variant names no Ming-Image build.</exception>
    public static async Task<MingImagePackage> ResolveAsync(MingImageRequest request, CancellationToken cancel = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Path);
        ModelVariant? variant = request.Variant is null ? null : FindVariant(request.Variant);
        string path = System.IO.Path.GetFullPath(request.Path);
        bool isDirectory = Directory.Exists(path);
        if (!isDirectory && !File.Exists(path))
        {
            throw new FileNotFoundException("Ming-Image package path was not found.", path);
        }

        MingImageEvidence evidence;
        if (isDirectory)
        {
            string transformerDirectory = System.IO.Path.Combine(path, "transformer");
            if (!Directory.Exists(transformerDirectory))
            {
                throw new MingImagePackageException($"Ming-Image package '{Name(path)}' has no transformer/ folder.");
            }
            MingImageConfigProfile configs = MingImageConfigs.ReadDirectory(path);
            string[] weights = Directory.GetFiles(transformerDirectory, "*.safetensors").OrderBy(name => name, StringComparer.Ordinal).ToArray();
            if (weights.Length == 0)
            {
                throw new MingImagePackageException($"Ming-Image package '{Name(path)}' has no transformer/*.safetensors weights.");
            }
            // A sharded transformer has no single file to hash, so it is never identified by the manifest; a caller variant names it.
            MingImageFact transformer = weights.Length == 1
                ? await FactAsync(weights[0], cancel, probe: true)
                : await FactAsync(transformerDirectory, cancel, probe: true, bytes: -1);
            evidence = new MingImageEvidence(path, true, configs, transformer, variant,
                await OptionalFactAsync(request.TextEncoderPath, cancel), await OptionalFactAsync(request.VaePath, cancel));
        }
        else
        {
            MingImageFact transformer = await FactAsync(path, cancel, probe: true);
            evidence = new MingImageEvidence(path, false, null, transformer, variant,
                await OptionalFactAsync(request.TextEncoderPath, cancel), await OptionalFactAsync(request.VaePath, cancel));
        }

        MingImagePackage package = Decide(evidence);
        Logs.Info($"[MingImage] '{Name(path)}' → {CapabilityLabel(package.Capability)} {ReleaseLabel(package.Release)} from {package.Evidence}.");
        foreach (string warning in package.Warnings)
        {
            Logs.Warning($"[MingImage] {warning}");
        }
        return package;
    }

    /// <summary>Whether a checkpoint file or package directory is a Ming-Image transformer, by its header metadata or its
    /// transformer folder's capability config (see <see cref="ModelArchitectureDetector"/>). Reads headers only.</summary>
    public static bool IsMingImagePath(string path) =>
        PipelineFactory.DetectArchitecture(path) == ModelArchitecture.MingImage;

    /// <summary>The pure decision over gathered facts. No I/O, no logging.</summary>
    /// <exception cref="MingImagePackageException">A contradiction, or an unidentified file with no variant named.</exception>
    public static MingImagePackage Decide(MingImageEvidence evidence)
    {
        ArgumentNullException.ThrowIfNull(evidence);
        List<string> warnings = [];
        MingImageFact transformer = evidence.Transformer;
        MingImageFile? known = transformer.Sha256 is null ? null : MingImageManifest.FindBySha256(transformer.Bytes, transformer.Sha256);
        if (known is not null && known.Kind != MingImageComponentKind.Transformer)
        {
            throw Mismatch(evidence.Path, $"'{known.FileName}' is a {KindLabel(known.Kind)}, not a transformer");
        }

        MingImageCapability capability;
        MingImageRelease release;
        string source;
        bool identified;
        if (known is not null)
        {
            capability = known.Capability!.Value;
            release = known.Release!.Value;
            source = $"manifest {MingImageManifest.Repository} {known.FileName}";
            identified = true;
            if (evidence.Configs is { } configs && configs.Capability != capability)
            {
                throw Mismatch(evidence.Path, $"{configs.Source} declares {CapabilityLabel(configs.Capability)}, but the transformer is the "
                    + $"manifest's {known.FileName}, which is {CapabilityLabel(capability)}");
            }
        }
        else if (evidence.IsDirectory)
        {
            if (evidence.Configs is null)
            {
                throw Mismatch(evidence.Path, "no component configs declare its capability");
            }
            capability = evidence.Configs.Capability;
            release = MingImageRelease.Unidentified;
            source = evidence.Configs.Source;
            identified = false;
        }
        else
        {
            if (evidence.Variant is null)
            {
                string hash = transformer.Sha256 is null ? "not read, its size matches no manifest row" : transformer.Sha256;
                throw new MingImagePackageException($"'{Name(evidence.Path)}' is not a Ming-Image file the engine identifies "
                    + $"(SHA-256 {hash}). Name its build with a variant ({VariantNames()}) to load it; the file name never decides it.");
            }
            (release, capability) = MingImageVariants.Describe(evidence.Variant);
            source = $"caller variant '{evidence.Variant.Id}'";
            identified = false;
        }

        // A caller variant on a manifest file must agree with it. On a directory or an unidentified file it is the caller's
        // declaration: it sets the release, which stays unidentified (not hashed) and is labelled as the caller's.
        if (evidence.Variant is not null && (known is not null || evidence.IsDirectory))
        {
            (MingImageRelease variantRelease, MingImageCapability variantCapability) = MingImageVariants.Describe(evidence.Variant);
            if (variantCapability != capability)
            {
                throw Mismatch(evidence.Path, $"the caller's variant '{evidence.Variant.Id}' is {CapabilityLabel(variantCapability)}, "
                    + $"but the package is {CapabilityLabel(capability)}");
            }
            if (known is not null && variantRelease != release)
            {
                throw Mismatch(evidence.Path, $"the caller's variant '{evidence.Variant.Id}' is {ReleaseLabel(variantRelease)}, "
                    + $"but the manifest says {ReleaseLabel(release)}");
            }
            if (known is null)
            {
                release = variantRelease;
                source += $"; caller variant '{evidence.Variant.Id}' declares {ReleaseLabel(variantRelease)} (not hashed)";
            }
        }

        // Pad-token keys never choose the capability; they must agree with it, both tokens or neither.
        if (capability == MingImageCapability.Design && (transformer.CapPad || transformer.XPad))
        {
            throw Mismatch(evidence.Path, "the weights carry cap_pad_token or x_pad_token, which only Design-Layer (learned padding) "
                + "has, but the package is Design (zero_masked)");
        }
        if (capability == MingImageCapability.DesignLayer && !(transformer.CapPad && transformer.XPad))
        {
            throw Mismatch(evidence.Path, "the weights lack cap_pad_token or x_pad_token, which Design-Layer (learned padding) "
                + "requires as a pair");
        }

        MingImageComponent transformerComponent = new(MingImageComponentKind.Transformer, transformer.Path, identified,
            transformer.Sha256, source);

        MingImageComponent? textEncoder = null;
        if (evidence.TextEncoder is { } te)
        {
            MingImageFile? teKnown = te.Sha256 is null ? null : MingImageManifest.FindBySha256(te.Bytes, te.Sha256);
            if (teKnown is not null && teKnown.Kind != MingImageComponentKind.TextEncoder)
            {
                throw Mismatch(te.Path, $"'{teKnown.FileName}' is a {KindLabel(teKnown.Kind)}, not a text encoder");
            }
            if (teKnown is not null)
            {
                if (release != MingImageRelease.Unidentified && teKnown.Release != release)
                {
                    throw Mismatch(te.Path, $"{teKnown.FileName} is release {ReleaseLabel(teKnown.Release!.Value)}, but the transformer is "
                        + $"{ReleaseLabel(release)}: a known mismatch");
                }
                if (teKnown.LayerTextEncoder && capability == MingImageCapability.Design)
                {
                    throw Mismatch(te.Path, $"{teKnown.FileName} is a layer text encoder, which pairs only with Design-Layer, "
                        + "but the transformer is Design: a known mismatch");
                }
                if (release == MingImageRelease.Unidentified)
                {
                    warnings.Add($"text encoder '{Name(te.Path)}' is identified, but the transformer's release is not: pairing not verified");
                }
                textEncoder = new MingImageComponent(MingImageComponentKind.TextEncoder, te.Path, true, te.Sha256,
                    $"manifest {teKnown.FileName}");
            }
            else
            {
                warnings.Add($"text encoder '{Name(te.Path)}' is not identified: pairing not verified");
                textEncoder = new MingImageComponent(MingImageComponentKind.TextEncoder, te.Path, false, te.Sha256, "caller, not identified");
            }
        }

        MingImageComponent? vae = null;
        if (evidence.Vae is { } vaeFact)
        {
            MingImageFile? vaeKnown = vaeFact.Sha256 is null ? null : MingImageManifest.FindBySha256(vaeFact.Bytes, vaeFact.Sha256);
            if (vaeKnown is not null && vaeKnown.Kind != MingImageComponentKind.Vae)
            {
                throw Mismatch(vaeFact.Path, $"'{vaeKnown.FileName}' is a {KindLabel(vaeKnown.Kind)}, not a VAE");
            }
            if (vaeKnown is not null)
            {
                vae = new MingImageComponent(MingImageComponentKind.Vae, vaeFact.Path, true, vaeFact.Sha256,
                    $"manifest {vaeKnown.FileName} (shared by both releases)");
            }
            else
            {
                warnings.Add($"VAE '{Name(vaeFact.Path)}' is not identified: pairing not verified");
                vae = new MingImageComponent(MingImageComponentKind.Vae, vaeFact.Path, false, vaeFact.Sha256, "caller, not identified");
            }
        }
        else if (evidence.IsDirectory)
        {
            bool validated = evidence.Configs?.VaeValidated ?? false;
            string vaeFolder = System.IO.Path.Combine(evidence.Path, "vae");
            if (validated)
            {
                vae = new MingImageComponent(MingImageComponentKind.Vae, vaeFolder, true, null, "vae/config.json (validated)");
            }
            else
            {
                vae = new MingImageComponent(MingImageComponentKind.Vae, vaeFolder, false, null,
                    "not read: the legacy inference_profile.json does not validate vae/config.json");
                warnings.Add($"VAE '{Name(vaeFolder)}' was not validated: the legacy inference_profile.json does not read vae/config.json");
            }
        }

        return new MingImagePackage
        {
            Path = evidence.Path,
            Capability = capability,
            Release = release,
            Evidence = source,
            Transformer = transformerComponent,
            TextEncoder = textEncoder,
            Vae = vae,
            Warnings = warnings,
        };
    }

    /// <summary>Refuses a task the package cannot serve yet, by name: Design-Layer, 0.1, and an unidentified release for generation;
    /// edit and layer decomposition as tasks.</summary>
    /// <exception cref="NotSupportedException">The task or the package is not implemented.</exception>
    public static void RequireSupported(MingImagePackage package, MingImageTask task)
    {
        ArgumentNullException.ThrowIfNull(package);
        switch (task)
        {
            case MingImageTask.Edit:
                throw new NotSupportedException("Ming-Image image edit is not implemented yet (a later milestone: vision tower and reference images).");
            case MingImageTask.LayerDecomposition:
                throw new NotSupportedException("Ming-Image layer decomposition (Design-Layer) is not implemented yet (a later milestone).");
        }

        if (package.Capability == MingImageCapability.DesignLayer)
        {
            throw new NotSupportedException($"Ming-Image Design-Layer generation is not implemented yet: '{Name(package.Path)}' is Design-Layer.");
        }
        if (package.Release == MingImageRelease.V0_1)
        {
            throw new NotSupportedException($"Ming-Image 0.1 generation is not implemented yet: '{Name(package.Path)}' is 0.1. Use 0.2 Design.");
        }
        if (package.Release != MingImageRelease.V0_2)
        {
            throw new NotSupportedException($"The Ming-Image release of '{Name(package.Path)}' is not identified, so generation is refused. "
                + "Name its build with a variant (0.2-design) or use a manifest file.");
        }
    }

    /// <summary>The user-facing name of a release: <c>0.1</c>, <c>0.2</c>, or <c>unidentified</c>.</summary>
    public static string ReleaseLabel(MingImageRelease release) => release switch
    {
        MingImageRelease.V0_1 => "0.1",
        MingImageRelease.V0_2 => "0.2",
        _ => "unidentified",
    };

    /// <summary>The user-facing name of a capability: <c>Design</c> or <c>Design-Layer</c>.</summary>
    public static string CapabilityLabel(MingImageCapability capability) =>
        capability == MingImageCapability.DesignLayer ? "Design-Layer" : "Design";

    private static string KindLabel(MingImageComponentKind kind) => kind switch
    {
        MingImageComponentKind.Transformer => "transformer",
        MingImageComponentKind.TextEncoder => "text encoder",
        _ => "VAE",
    };

    private static async Task<MingImageFact?> OptionalFactAsync(string? path, CancellationToken cancel)
    {
        if (string.IsNullOrWhiteSpace(path))
        {
            return null;
        }
        if (!File.Exists(path))
        {
            throw new FileNotFoundException("Ming-Image component file was not found.", path);
        }
        return await FactAsync(System.IO.Path.GetFullPath(path), cancel, probe: false);
    }

    private static async Task<MingImageFact> FactAsync(string path, CancellationToken cancel, bool probe, long? bytes = null)
    {
        long size = bytes ?? new FileInfo(path).Length;
        string? sha = size >= 0 && MingImageManifest.HasSize(size) && File.Exists(path)
            ? await VideoCheckpointHashCache.GetSha256Async(path, cancel)
            : null;
        if (!probe)
        {
            return new MingImageFact(path, size, sha);
        }
        CheckpointProbe header = CheckpointProbe.Read(path);
        if (header.Keys.Count == 0)
        {
            // An unreadable header would make the pad check pass vacuously, so it is refused instead.
            throw new MingImagePackageException($"Ming-Image transformer '{Name(path)}' has no readable tensor header; its pad tokens cannot be checked.");
        }
        return new MingImageFact(path, size, sha, HasKey(header, "cap_pad_token"), HasKey(header, "x_pad_token"));
    }

    private static bool HasKey(CheckpointProbe probe, string name) =>
        probe.Keys.Any(key => string.Equals(key, name, StringComparison.Ordinal) || key.EndsWith("." + name, StringComparison.Ordinal));

    // Hints match ids and aliases (SwarmUI-style names), which Catalog.Find does not: Find matches ids only.
    private static ModelVariant FindVariant(string name)
    {
        string trimmed = name.Trim();
        return MingImageVariants.Catalog.Variants.FirstOrDefault(variant => variant.MatchesHint(trimmed))
            ?? throw new ArgumentException($"'{name}' is not a Ming-Image variant. Use one of: {VariantNames()}.", nameof(name));
    }

    private static string VariantNames() => string.Join(", ", MingImageVariants.Catalog.Variants.Select(variant => variant.Id));

    private static MingImagePackageException Mismatch(string path, string detail) =>
        new($"Ming-Image package '{Name(path)}' is inconsistent: {detail}.");

    private static string Name(string path) => System.IO.Path.GetFileName(System.IO.Path.TrimEndingDirectorySeparator(path));
}

/// <summary>Strict readers for the component configs and the legacy root profile, following upstream <c>inference_profile.py</c>
/// (pinned at 041945f5c36d20cbf0fc6debc0a810a747e19644): a partial capability pair is an error, unknown or missing legacy fields are
/// errors, booleans and integers are checked by JSON kind before any conversion, and a legacy profile must agree with the component
/// configs when both exist.</summary>
internal static class MingImageConfigs
{
    private const string TransformerConfig = "transformer/config.json";
    private const string VaeConfig = "vae/config.json";
    private const string LegacyProfile = "inference_profile.json";
    private const string QwenVaeClass = "AutoencoderKLQwenImage";

    private static readonly string[] LegacyFields =
    [
        "schema_version", "inference_profile", "alignment_padding_mode", "multi_frame_output", "vae_input_channels", "vae_sample_mode",
    ];

    /// <summary>The profile of a package directory: its component configs, or the legacy root profile when it has none.</summary>
    /// <exception cref="MingImagePackageException">A config is missing, partial, unsupported, or disagrees with the legacy profile.</exception>
    public static MingImageConfigProfile ReadDirectory(string directory)
    {
        string transformerPath = Path.Combine(directory, TransformerConfig);
        string legacyPath = Path.Combine(directory, LegacyProfile);
        if (!File.Exists(transformerPath))
        {
            return LegacyOrNeither(directory, legacyPath);
        }

        using JsonDocument document = Read(transformerPath);
        JsonElement root = RequireObject(document, transformerPath);
        bool hasPadding = root.TryGetProperty("alignment_padding_mode", out JsonElement padding);
        bool hasMultiFrame = root.TryGetProperty("multi_frame_output", out JsonElement multiFrame);
        if (hasPadding != hasMultiFrame)
        {
            throw Fail(transformerPath, $"carries only {(hasPadding ? "alignment_padding_mode" : "multi_frame_output")}; "
                + "alignment_padding_mode and multi_frame_output must be declared together");
        }
        if (!hasPadding)
        {
            return LegacyOrNeither(directory, legacyPath);
        }

        MingImageCapability capability = CapabilityOf(transformerPath, padding, multiFrame);
        ValidateVae(directory);
        string source = $"{TransformerConfig} and {VaeConfig}";
        if (File.Exists(legacyPath))
        {
            MingImageConfigProfile legacy = ReadLegacy(legacyPath);
            if (legacy.Capability != capability)
            {
                throw Fail(legacyPath, $"disagrees with {TransformerConfig}: the component configs derive "
                    + $"{MingImagePackageResolver.CapabilityLabel(capability)}, but this declares "
                    + MingImagePackageResolver.CapabilityLabel(legacy.Capability));
            }
            source += $" (agrees with {LegacyProfile})";
        }
        return new MingImageConfigProfile(capability, source, VaeValidated: true);
    }

    private static MingImageConfigProfile LegacyOrNeither(string directory, string legacyPath)
    {
        if (!File.Exists(legacyPath))
        {
            throw new MingImagePackageException($"Ming-Image package '{Path.GetFileName(directory)}' has neither {TransformerConfig} "
                + $"with alignment_padding_mode and multi_frame_output, nor {LegacyProfile}.");
        }
        return ReadLegacy(legacyPath);
    }

    private static MingImageCapability CapabilityOf(string path, JsonElement padding, JsonElement multiFrame)
    {
        if (padding.ValueKind != JsonValueKind.String)
        {
            throw Fail(path, "alignment_padding_mode must be a string");
        }
        if (multiFrame.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
        {
            throw Fail(path, "multi_frame_output must be a boolean");
        }
        string mode = padding.GetString()!;
        bool frames = multiFrame.GetBoolean();
        return (mode, frames) switch
        {
            ("zero_masked", false) => MingImageCapability.Design,
            ("learned", true) => MingImageCapability.DesignLayer,
            _ => throw Fail(path, $"unsupported capability pair ({mode}, multi_frame_output={frames.ToString().ToLowerInvariant()}); "
                + "expected (zero_masked, false) or (learned, true)"),
        };
    }

    private static void ValidateVae(string directory)
    {
        string path = Path.Combine(directory, VaeConfig);
        if (!File.Exists(path))
        {
            throw new MingImagePackageException($"Ming-Image package '{Path.GetFileName(directory)}' is missing {VaeConfig}.");
        }
        using JsonDocument document = Read(path);
        JsonElement root = RequireObject(document, path);
        if (!root.TryGetProperty("_class_name", out JsonElement className) || className.ValueKind != JsonValueKind.String
            || className.GetString() != QwenVaeClass)
        {
            throw Fail(path, $"_class_name must be '{QwenVaeClass}' for argmax reference encoding");
        }
        List<int> declared = [];
        foreach (string key in new[] { "input_channels", "in_channels" })
        {
            if (root.TryGetProperty(key, out JsonElement channels))
            {
                declared.Add(RequireInteger(path, channels, key));
            }
        }
        if (declared.Count == 0)
        {
            throw Fail(path, "must declare input_channels or in_channels");
        }
        if (declared.Distinct().Count() != 1)
        {
            throw Fail(path, $"input_channels and in_channels disagree: {string.Join(", ", declared)}");
        }
        if (declared[0] != 4)
        {
            throw Fail(path, $"the supported families require a 4-channel VAE, got {declared[0]}");
        }
    }

    private static MingImageConfigProfile ReadLegacy(string path)
    {
        using JsonDocument document = Read(path);
        JsonElement root = RequireObject(document, path);
        string[] missing = LegacyFields.Where(field => !root.TryGetProperty(field, out _)).Order(StringComparer.Ordinal).ToArray();
        if (missing.Length > 0)
        {
            throw Fail(path, $"is missing required fields: {string.Join(", ", missing)}");
        }
        string[] unknown = root.EnumerateObject().Select(property => property.Name)
            .Where(name => !LegacyFields.Contains(name, StringComparer.Ordinal)).Order(StringComparer.Ordinal).ToArray();
        if (unknown.Length > 0)
        {
            throw Fail(path, $"contains unsupported fields: {string.Join(", ", unknown)}");
        }
        if (RequireInteger(path, root.GetProperty("schema_version"), "schema_version") != 1)
        {
            throw Fail(path, "schema_version must be the integer 1");
        }
        string profile = StringField(path, root, "inference_profile");
        string padding = StringField(path, root, "alignment_padding_mode");
        JsonElement multiFrame = root.GetProperty("multi_frame_output");
        if (multiFrame.ValueKind is not (JsonValueKind.True or JsonValueKind.False))
        {
            throw Fail(path, "multi_frame_output must be a boolean");
        }
        int channels = RequireInteger(path, root.GetProperty("vae_input_channels"), "vae_input_channels");
        string sampleMode = StringField(path, root, "vae_sample_mode");
        if (channels != 4 || sampleMode != "argmax")
        {
            throw Fail(path, "the supported families require vae_input_channels 4 and vae_sample_mode 'argmax'");
        }
        bool frames = multiFrame.GetBoolean();
        return (profile, padding, frames) switch
        {
            ("generation_edit", "zero_masked", false) => new MingImageConfigProfile(MingImageCapability.Design, LegacyProfile),
            ("layer_decompose", "learned", true) => new MingImageConfigProfile(MingImageCapability.DesignLayer, LegacyProfile),
            _ => throw Fail(path, $"profile '{profile}' is inconsistent with alignment_padding_mode '{padding}' and "
                + $"multi_frame_output {frames.ToString().ToLowerInvariant()}"),
        };
    }

    /// <summary>A JSON number with an integer value, named by its field. The kind is checked before any conversion, so a string or
    /// boolean is refused by name rather than as a type exception.</summary>
    private static int RequireInteger(string path, JsonElement value, string field)
    {
        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt32(out int number))
        {
            throw Fail(path, $"{field} must be an integer");
        }
        return number;
    }

    private static string StringField(string path, JsonElement root, string field)
    {
        JsonElement value = root.GetProperty(field);
        if (value.ValueKind != JsonValueKind.String)
        {
            throw Fail(path, $"{field} must be a string");
        }
        return value.GetString()!;
    }

    private static JsonDocument Read(string path)
    {
        try
        {
            return JsonDocument.Parse(File.ReadAllBytes(path));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            throw Fail(path, $"could not be read as JSON: {ex.Message}");
        }
    }

    private static JsonElement RequireObject(JsonDocument document, string path) =>
        document.RootElement.ValueKind == JsonValueKind.Object
            ? document.RootElement
            : throw Fail(path, "must be a JSON object");

    private static MingImagePackageException Fail(string path, string detail) =>
        new($"Ming-Image config '{Path.GetFileName(path)}' {detail}.");
}
