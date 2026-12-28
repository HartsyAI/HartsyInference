using HartsyInference.Core.IO;
using HartsyInference.Engine.Dispatch;

namespace HartsyInference.Engine.Registry;

/// <summary>The three files of one restore. Resolve the same set for acquisition, admission and cache reuse.</summary>
internal sealed record SeedVr2Files(string Transformer, string Vae, string Embedding)
{
    // A local export can replace one companion while the previous pipeline is still warm.
    private (long Length, long Modified) TransformerStamp { get; } = Stamp(Transformer);
    private (long Length, long Modified) VaeStamp { get; } = Stamp(Vae);
    private (long Length, long Modified) EmbeddingStamp { get; } = Stamp(Embedding);

    private static (long, long) Stamp(string path)
    {
        FileInfo info = new(path);
        return (info.Length, info.LastWriteTimeUtc.Ticks);
    }

    internal bool IsArchive => Transformer.EndsWith(".pth", StringComparison.OrdinalIgnoreCase)
        || Transformer.EndsWith(".pt", StringComparison.OrdinalIgnoreCase);

    internal static SeedVr2Files Resolve(ModelSpec spec)
    {
        if (spec.LocalPath is not string path || !File.Exists(path))
            throw new FileNotFoundException($"SeedVR2 needs a local transformer file for '{spec.Requested}'.", spec.LocalPath);
        string dit = Path.GetFullPath(path);
        (string? vae, string? embedding) = FindSidecars(spec.Catalog, dit);
        if (vae is null || embedding is null)
        {
            string missing = (vae, embedding) switch
            {
                (null, null) => "a VAE safetensors file and a positive embedding (pos_emb.pt or pos_emb.safetensors)",
                (null, _) => "a VAE safetensors file",
                _ => "a positive embedding (pos_emb.pt or pos_emb.safetensors)",
            };
            throw new FileNotFoundException($"SeedVR2 needs {missing} beside '{dit}' or in its catalog location.");
        }
        // Check all three files before the engine gives up another model's residency.
        foreach (string file in new[] { dit, vae, embedding })
        {
            using FileStream stream = File.OpenRead(file);
            if (stream.Length == 0) throw new InvalidDataException($"SeedVR2 file '{file}' is empty.");
        }
        return new(dit, vae, embedding);
    }

    /// <summary>A catalog install uses its own sidecars. An explicit transformer outside that install prefers
    /// local siblings, falling back to the catalog separately for each missing role.</summary>
    internal static (string? Vae, string? Embedding) FindSidecars(CatalogEntry? catalog, string transformer)
    {
        string? catalogVae = Installed("vae");
        string? catalogEmbedding = Installed("embeddings");
        string fullPath = Path.GetFullPath(transformer);
        bool catalogFile = catalog is not null && ModelDownloader.PrimaryLocalPath(catalog) is string primary
            && CaseInsensitivePath.PathComparer.Equals(fullPath, Path.GetFullPath(primary));
        if (catalogFile && catalogVae is not null && catalogEmbedding is not null)
            return (catalogVae, catalogEmbedding);

        string folder = Path.GetDirectoryName(fullPath)!;
        string[] files = Directory.EnumerateFiles(folder)
            .Where(path => !CaseInsensitivePath.PathComparer.Equals(path, fullPath)
                && (path.EndsWith(".pt", StringComparison.OrdinalIgnoreCase) || path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)))
            .ToArray();
        string? vae = Named(SeedVr2Variants.Vae().FileName) ?? Named("vae.safetensors");
        string? embedding = Named(SeedVr2Variants.Embeddings().FileName) ?? Named("pos_emb.safetensors")
            ?? Named("positive_embedding.pt") ?? Named("positive_embedding.safetensors");
        // The shared diffusion_models folder may contain unrelated models. Only probe alternate names
        // in a local bundle. A bare negative .pt has no tensor name to tell it from a positive embedding.
        if (!catalogFile)
        {
            vae ??= Unique(path => path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
                && Path.GetFileName(path).Contains("vae", StringComparison.OrdinalIgnoreCase));
            embedding ??= Unique(path =>
            {
                string name = Path.GetFileName(path);
                return path != vae && name.Contains("emb", StringComparison.OrdinalIgnoreCase)
                    && !name.Contains("neg", StringComparison.OrdinalIgnoreCase)
                    && !name.Contains("uncond", StringComparison.OrdinalIgnoreCase);
            });
        }
        return catalogFile ? (catalogVae ?? vae, catalogEmbedding ?? embedding) : (vae ?? catalogVae, embedding ?? catalogEmbedding);

        string? Installed(string role)
        {
            if (catalog?.Assets.FirstOrDefault(item => item.Role == role) is not ModelAsset asset) return null;
            string path = ModelDownloader.TargetPath(asset);
            return File.Exists(path) ? path : null;
        }

        string? Named(string name) => files.FirstOrDefault(path => Path.GetFileName(path) == name)
            ?? Unique(path => Path.GetFileName(path).Equals(name, StringComparison.OrdinalIgnoreCase));

        string? Unique(Func<string, bool> matches)
        {
            string[] candidates = files.Where(matches).Take(2).ToArray();
            return candidates.Length == 1 ? candidates[0] : null;
        }
    }
}
