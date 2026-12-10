using HartsyInference.Core.Logging;
using HartsyInference.Core.Runtime;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Locates MiniMax-H3's four component files, which ship in two incompatible layouts.</summary>
/// <remarks><para>The vendor (ModelScope / MiniMaxAI) publishes a <b>folder tree</b> — <c>transformer/</c>,
/// <c>video_vae/</c>, <c>audio_vae/</c>, <c>text_encoder/</c>, optionally nested under an <c>FL2VA</c>/<c>Ref2VA</c>
/// variant folder. Comfy-Org repackages the same weights <b>flat</b>, one file per component spread across
/// <c>diffusion_models/</c>, <c>vae/</c> and <c>text_encoders/</c>, and that is the layout SwarmUI's own H3 support
/// downloads into. A checkpoint path therefore identifies either a folder root or just the DiT file.</para>
/// <para>Flat-layout components are found by walking up from the DiT to a models root and searching known component
/// folders. Nothing is downloaded: SwarmUI has already fetched these files, and re-fetching them under the engine's
/// own model directory would duplicate ~5.8 GB of VAEs plus a 16-51 GB text encoder.</para></remarks>
public sealed record MiniMaxH3Assets
{
    /// <summary>The DiT weights.</summary>
    public required string Dit { get; init; }

    public required string VideoVae { get; init; }

    /// <summary>Null when the checkpoint ships no audio VAE — video still decodes, the soundtrack is dropped.</summary>
    public string? AudioVae { get; init; }

    public required string TextEncoder { get; init; }

    /// <summary>Folder holding <c>vocab.json</c> + <c>merges.txt</c>; null falls back to the embedded Qwen BPE, which the flat layout has no tokenizer files for.</summary>
    public string? TokenizerDir { get; init; }

    /// <summary>True when the components came from a vendor folder tree rather than the flat repack.</summary>
    public required bool IsFolderLayout { get; init; }

    private static readonly string[] _variantFolders = ["FL2VA", "Ref2VA"];
    // "vae"/"VAE" cover Comfy and SwarmUI. Do NOT add SwarmUI's "Video" folder: it holds video assets, not VAEs, and
    // a recursive name match there would hand a non-VAE file to LoadWeights.
    private static readonly string[] _vaeFolders = ["vae", "VAE"];
    private static readonly string[] _textEncoderFolders = ["text_encoders", "clip", "llm"];

    /// <summary>Resolves every component from whatever the caller pointed at.</summary>
    public static MiniMaxH3Assets Resolve(string checkpointPath) => Resolve(checkpointPath, null);

    /// <summary>Resolves the component set while allowing explicit request overrides to replace missing defaults.</summary>
    public static MiniMaxH3Assets Resolve(string checkpointPath, ComponentOverrides? components)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(checkpointPath);
        string? root = FolderRoot(checkpointPath);
        if (root is not null)
        {
            return FromFolder(root, components);
        }
        if (!File.Exists(checkpointPath))
        {
            throw new FileNotFoundException(
                $"MiniMax-H3 checkpoint not found at '{checkpointPath}' (expected a folder with a transformer/ "
                + "subfolder, or the DiT .safetensors or .gguf file itself).");
        }
        return FromFlat(checkpointPath, components);
    }

    /// <summary>The vendor folder root for <paramref name="path"/>, or null when this is the flat layout.</summary>
    private static string? FolderRoot(string path)
    {
        if (File.Exists(path))
        {
            // <root>/transformer/dit.safetensors — only the transformer/ parent identifies the tree.
            string? dir = Path.GetDirectoryName(path);
            string? parent = dir is null ? null : Path.GetDirectoryName(dir);
            bool underTransformer = dir is not null
                && string.Equals(Path.GetFileName(dir), "transformer", StringComparison.OrdinalIgnoreCase);
            return underTransformer && parent is not null && Directory.Exists(Path.Combine(parent, "video_vae"))
                ? parent : null;
        }
        if (!Directory.Exists(path))
        {
            return null;
        }
        if (Directory.Exists(Path.Combine(path, "transformer")))
        {
            return path;
        }
        foreach (string variant in _variantFolders)
        {
            string candidate = Path.Combine(path, variant);
            if (Directory.Exists(Path.Combine(candidate, "transformer")))
            {
                return candidate;
            }
        }
        return null;
    }

    private static MiniMaxH3Assets FromFolder(string root, ComponentOverrides? components)
    {
        string? audioDir = Directory.Exists(Path.Combine(root, "audio_vae")) ? Path.Combine(root, "audio_vae") : null;
        string? tokenizer = null;
        foreach (string sub in new[] { "tokenizer", "processor", "text_encoder" })
        {
            string dir = Path.Combine(root, sub);
            if (File.Exists(Path.Combine(dir, "vocab.json")) && File.Exists(Path.Combine(dir, "merges.txt")))
            {
                tokenizer = dir;
                break;
            }
        }
        Logs.Info($"[MiniMaxH3Assets] Folder layout at {root}.");
        return new MiniMaxH3Assets
        {
            Dit = FirstSafetensors(Path.Combine(root, "transformer")),
            VideoVae = components?.VideoVae ?? components?.Vae ?? FirstSafetensors(Path.Combine(root, "video_vae")),
            AudioVae = components?.AudioVae ?? (audioDir is null ? null : FirstSafetensors(audioDir)),
            TextEncoder = components?.Qwen ?? FirstSafetensors(Path.Combine(root, "text_encoder")),
            TokenizerDir = tokenizer,
            IsFolderLayout = true,
        };
    }

    /// <summary>The folders a flat-layout component search walks: the DiT's own folder and up to three ancestors, so a
    /// VAE or text encoder beside the checkpoint or under its models root is found.</summary>
    internal static List<string> FlatSearchRoots(string ditFile)
    {
        List<string> roots = [];
        for (string? d = Path.GetDirectoryName(ditFile); d is not null && roots.Count < 4; d = Path.GetDirectoryName(d))
        {
            roots.Add(d);
        }
        return roots;
    }

    private static MiniMaxH3Assets FromFlat(string ditFile, ComponentOverrides? components)
    {
        List<string> roots = FlatSearchRoots(ditFile);
        string video = components?.VideoVae ?? components?.Vae
            ?? FindFlat(roots, _vaeFolders, ["video_vae"], preferQuantized: false)
            ?? throw new FileNotFoundException(
                $"MiniMax-H3 video VAE not found near '{ditFile}'. The flat layout expects a file whose name contains "
                + "'minimax_h3' and 'video_vae' under a vae/ folder (SwarmUI downloads it to Models/vae/MiniMaxH3/).");
        string? audio = components?.AudioVae ?? FindFlat(roots, _vaeFolders, ["audio_vae"]);
        string text = components?.Qwen ?? FindFlat(roots, _textEncoderFolders, ["qwen3vl", "qwen3_vl"])
            ?? throw new FileNotFoundException(
                $"MiniMax-H3 text encoder not found near '{ditFile}'. Expected a Qwen3-VL file whose name contains "
                + "'minimax_h3' under a text_encoders/ folder.");
        if (audio is null)
        {
            Logs.Warning("[MiniMaxH3Assets] No audio VAE found — video will decode without its soundtrack.");
        }
        Logs.Info($"[MiniMaxH3Assets] Flat layout: video VAE {video}, audio VAE {audio ?? "(none)"}, text {text}.");
        return new MiniMaxH3Assets
        {
            Dit = ditFile,
            VideoVae = video,
            AudioVae = audio,
            TextEncoder = text,
            TokenizerDir = null,
            IsFolderLayout = false,
        };
    }

    /// <summary>Searches each root's component folders for a <c>minimax_h3</c> file also matching one of
    /// <paramref name="hints"/>. Quantized text encoders remain the practical default, but a validation-pending
    /// quantized video VAE must be selected explicitly instead of displacing the proven FP16/BF16 component.</summary>
    internal static string? FindFlat(List<string> roots, string[] folders, string[] hints,
        bool preferQuantized = true)
    {
        foreach (string root in roots)
        {
            foreach (string folder in folders)
            {
                string dir = Path.Combine(root, folder);
                if (!Directory.Exists(dir))
                {
                    continue;
                }
                string? best = EnumerateCheckpoints(dir, SearchOption.AllDirectories)
                    .Where(f => Matches(Path.GetFileName(f), hints))
                    .OrderBy(f => FormatRank(Path.GetFileName(f), preferQuantized))
                    .ThenBy(LinkedFileLength.OrZero)
                    .FirstOrDefault();
                if (best is not null)
                {
                    return best;
                }
            }
        }
        return null;
    }

    private static readonly string[] _quantMarkers =
        ["nvfp4", "fp8", "int8", "mxfp", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "q8_k",
         "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4", "iq3", "iq2"];

    private static readonly string[] _denseMarkers = ["fp32", "f32", "fp16", "f16", "bf16"];

    /// <summary>Ranks quantized variants before or after dense precision according to the component's release
    /// status. File size breaks ties within the selected precision class.</summary>
    /// <remarks><para><c>int8_convrot</c> used to rank last because the engine could not load it at all; it is now a
    /// first-class resident format (<c>CudaBackend</c>'s int8 IMMA path), so it ranks with the other quantized
    /// builds and the size tie-break below decides between them.</para>
    /// <para>A <c>.gguf</c> counts as quantized unless it names a dense precision. Reading only the ComfyUI markers
    /// classified <c>…video_vae-Q4_K.gguf</c> as dense, which put it in the same class as the proven FP16 build under
    /// <c>preferQuantized: false</c> — and the size tie-break then chose it, which is the silent substitution that
    /// argument exists to prevent.</para></remarks>
    private static int FormatRank(string name, bool preferQuantized)
    {
        string lower = name.ToLowerInvariant();
        bool quantized = _quantMarkers.Any(lower.Contains)
            || (lower.EndsWith(".gguf", StringComparison.Ordinal) && !_denseMarkers.Any(lower.Contains));
        return quantized == preferQuantized ? 0 : 1;
    }

    private static bool Matches(string name, string[] hints)
    {
        string lower = name.ToLowerInvariant();
        if (!lower.Contains("minimax") || !lower.Contains("h3"))
        {
            return false;
        }
        foreach (string hint in hints)
        {
            if (lower.Contains(hint))
            {
                return true;
            }
        }
        return false;
    }

    private static string FirstSafetensors(string dir)
    {
        if (!Directory.Exists(dir))
        {
            throw new FileNotFoundException($"MiniMax-H3 component folder not found: {dir}");
        }
        List<string> files = EnumerateCheckpoints(dir, SearchOption.TopDirectoryOnly).ToList();
        if (files.Count == 0)
        {
            files = EnumerateCheckpoints(dir, SearchOption.AllDirectories).ToList();
        }
        return files.Count > 0 ? files.OrderBy(f => f, StringComparer.Ordinal).First()
            : throw new FileNotFoundException($"No .safetensors or .gguf in {dir}.");
    }

    /// <summary>Every checkpoint file under <paramref name="dir"/>, in either container.</summary>
    /// <remarks><para>Extension is only how candidates are found; what a file is gets settled by
    /// <c>CheckpointSource.Sniff</c> when it is opened. This was safetensors-only for one release, while the planner
    /// could read a GGUF header but the recipe still opened components with <c>SafeTensorsLoader</c> — offering a
    /// candidate the recipe could not load moved the failure later and made it less clear. Every H3 component now
    /// opens through the container, so the candidates match what can actually load.</para>
    /// <para>Deliberately not <c>CheckpointConvertUtils.DiscoverContainerFiles</c>, which sniffs leading bytes: this
    /// walks several model roots recursively and ranks by filename, so it would read every unrelated checkpoint under
    /// <c>text_encoders/</c> to answer a question about names. The container still decides what a file is — when the
    /// recipe opens it.</para></remarks>
    private static IEnumerable<string> EnumerateCheckpoints(string dir, SearchOption option) =>
        Directory.EnumerateFiles(dir, "*.safetensors", option)
            .Concat(Directory.EnumerateFiles(dir, "*.gguf", option));
}
