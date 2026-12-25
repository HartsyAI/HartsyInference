using System.Text.Json;
using HartsyInference.Audio.Cache;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.Engine.Audio;

/// <summary>Loads a HuggingFace checkpoint into one merged tensor map plus the loaders whose mmapped buffers the tensors reference: single-file safetensors, then the sharded index, then a PyTorch pickle.</summary>
internal static class AudioCheckpoints
{
    /// <summary>Resolves and loads <paramref name="repo"/>'s weights, downloading them on first use. With <paramref name="keyPrefixes"/> only the tensors under those prefixes are kept and, for a sharded repo, only the shards that hold any are fetched.</summary>
    internal static async Task<(IReadOnlyDictionary<string, Tensor> Dict, IDisposable[] Loaders)> LoadAsync(string repo, string category, CancellationToken cancel,
        IReadOnlyList<string>? keyPrefixes = null)
    {
        // Local first: a complete checkpoint already on disk loads with no request at all.
        (IReadOnlyDictionary<string, Tensor> Dict, IDisposable[] Loaders)? local = TryLoadLocal(repo, category, keyPrefixes);
        if (local is not null)
        {
            return local.Value;
        }

        try
        {
            string path = await AudioModelCache.GetAsync(repo, "model.safetensors", category, ct: cancel).ConfigureAwait(false);
            SafeTensorsLoader loader = new SafeTensorsLoader();
            loader.Load(path);
            return (FilterByPrefix(loader.GetAllTensors(), keyPrefixes), [loader]);
        }
        catch (FileNotFoundException ex)
        {
            Logs.Debug($"[Audio] '{repo}' has no single-file model.safetensors ({ex.Message}); trying the shard index.");
        }

        try
        {
            string indexPath = await AudioModelCache.GetAsync(repo, "model.safetensors.index.json", category, ct: cancel).ConfigureAwait(false);
            HashSet<string> shards = ReadShardNames(indexPath, keyPrefixes);
            Dictionary<string, Tensor> merged = new Dictionary<string, Tensor>(StringComparer.Ordinal);
            List<IDisposable> loaders = [];
            foreach (string shard in shards)
            {
                string shardPath = await AudioModelCache.GetAsync(repo, shard, category, ct: cancel).ConfigureAwait(false);
                SafeTensorsLoader shardLoader = new SafeTensorsLoader();
                shardLoader.Load(shardPath);
                loaders.Add(shardLoader);
                foreach (KeyValuePair<string, Tensor> entry in FilterByPrefix(shardLoader.GetAllTensors(), keyPrefixes))
                {
                    merged[entry.Key] = entry.Value;
                }
            }
            return (merged, [.. loaders]);
        }
        catch (FileNotFoundException ex)
        {
            Logs.Debug($"[Audio] '{repo}' has no safetensors shard index ({ex.Message}); falling back to pytorch_model.bin.");
        }

        string binPath = await AudioModelCache.GetAsync(repo, "pytorch_model.bin", category, ct: cancel).ConfigureAwait(false);
        AnyFormatCheckpointLoader pickle = new AnyFormatCheckpointLoader();
        pickle.Load(binPath);
        return (FilterByPrefix(pickle.GetAllTensors(), keyPrefixes), [pickle]);
    }

    /// <summary>Loads from local files only, in <see cref="LoadAsync"/>'s order: single-file safetensors, then a
    /// sharded set with every shard present, then a pickle. Returns null when no candidate is complete, so the
    /// caller falls through to the network. An index with a missing shard is not complete.</summary>
    private static (IReadOnlyDictionary<string, Tensor> Dict, IDisposable[] Loaders)? TryLoadLocal(
        string repo, string category, IReadOnlyList<string>? keyPrefixes)
    {
        string? single = AudioModelCache.TryGetLocal(repo, "model.safetensors", category);
        if (single is not null)
        {
            SafeTensorsLoader loader = new SafeTensorsLoader();
            loader.Load(single);
            return (FilterByPrefix(loader.GetAllTensors(), keyPrefixes), [loader]);
        }

        string? indexPath = AudioModelCache.TryGetLocal(repo, "model.safetensors.index.json", category);
        if (indexPath is not null)
        {
            List<string> shardPaths = [];
            bool complete = true;
            foreach (string shard in ReadShardNames(indexPath, keyPrefixes))
            {
                string? shardPath = AudioModelCache.TryGetLocal(repo, shard, category);
                if (shardPath is null)
                {
                    complete = false;
                    break;
                }
                shardPaths.Add(shardPath);
            }
            if (complete)
            {
                Dictionary<string, Tensor> merged = new Dictionary<string, Tensor>(StringComparer.Ordinal);
                List<IDisposable> loaders = [];
                try
                {
                    foreach (string shardPath in shardPaths)
                    {
                        SafeTensorsLoader shardLoader = new SafeTensorsLoader();
                        shardLoader.Load(shardPath);
                        loaders.Add(shardLoader);
                        foreach (KeyValuePair<string, Tensor> entry in FilterByPrefix(shardLoader.GetAllTensors(), keyPrefixes))
                        {
                            merged[entry.Key] = entry.Value;
                        }
                    }
                }
                catch
                {
                    // A later shard failed: release the mmaps already opened before the error propagates.
                    foreach (IDisposable opened in loaders)
                    {
                        opened.Dispose();
                    }
                    throw;
                }
                return (merged, [.. loaders]);
            }
        }

        string? bin = AudioModelCache.TryGetLocal(repo, "pytorch_model.bin", category);
        if (bin is not null)
        {
            AnyFormatCheckpointLoader pickle = new AnyFormatCheckpointLoader();
            pickle.Load(bin);
            return (FilterByPrefix(pickle.GetAllTensors(), keyPrefixes), [pickle]);
        }
        return null;
    }

    /// <summary>Names the files <see cref="LoadAsync"/> would read, without loading any tensors — for
    /// prefetching a checkpoint ahead of first use.
    ///
    /// <para>Resolution mirrors <see cref="LoadAsync"/>'s: single-file safetensors, else the shard index, else
    /// the pickle. A sharded repo cannot state its own file list without the index, so that one small file is
    /// downloaded here to read the shard names out of it.</para></summary>
    internal static async Task<IReadOnlyList<AudioModelFile>> ResolveCheckpointFilesAsync(string repo, string category,
        CancellationToken cancel, IReadOnlyList<string>? keyPrefixes = null)
    {
        // Probed, not downloaded: fetching the weights here to find out whether they exist would land the
        // primary artifact before its companions, which is the one ordering this whole path guarantees.
        if (await AudioModelCache.ExistsAsync(repo, "model.safetensors", category, ct: cancel).ConfigureAwait(false))
        {
            return [new AudioModelFile("model.safetensors")];
        }
        if (await AudioModelCache.ExistsAsync(repo, "model.safetensors.index.json", category, ct: cancel).ConfigureAwait(false))
        {
            string indexPath = await AudioModelCache.GetAsync(repo, "model.safetensors.index.json", category, ct: cancel).ConfigureAwait(false);
            List<AudioModelFile> files = [new AudioModelFile("model.safetensors.index.json")];
            foreach (string shard in ReadShardNames(indexPath, keyPrefixes))
            {
                files.Add(new AudioModelFile(shard));
            }
            return files;
        }
        Logs.Debug($"[Audio] '{repo}' has neither a single-file nor a sharded safetensors layout; assuming a pickle.");
        return [new AudioModelFile("pytorch_model.bin")];
    }

    /// <summary>Prefetch and loading must pick the same component. Check both single-file names and both
    /// indexes locally before probing a different layout, especially for offline Transformers packages.</summary>
    internal static async Task<IReadOnlyList<AudioModelFile>> ResolveSubfolderFilesAsync(
        string repo, string subfolder, string category, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        string diffusion = $"{subfolder}/diffusion_pytorch_model.safetensors";
        string model = $"{subfolder}/model.safetensors";
        string[] alternatives = [model, $"{diffusion}.index.json", $"{model}.index.json"];
        string? local = AudioModelCache.TryGetLocal(repo, diffusion, category, alternatives);
        string? selected = local is null ? null : $"{subfolder}/{Path.GetFileName(local)}";
        if (selected is null)
        {
            foreach (string candidate in alternatives.Prepend(diffusion))
            {
                if (await AudioModelCache.ExistsAsync(repo, candidate, category, ct: cancel).ConfigureAwait(false))
                {
                    selected = candidate;
                    break;
                }
            }
        }
        if (selected is null)
        {
            throw new FileNotFoundException($"'{repo}/{subfolder}' has no safetensors weights (single-file or sharded).");
        }
        List<AudioModelFile> files = [new(selected, Repo: repo)];
        if (selected.EndsWith(".index.json", StringComparison.Ordinal))
        {
            string index = local ?? await AudioModelCache.GetAsync(repo, selected, category, ct: cancel).ConfigureAwait(false);
            foreach (string shard in ReadShardNames(index))
            {
                if (shard.IndexOfAny(['/', '\\', ':']) >= 0 || !shard.EndsWith(".safetensors", StringComparison.Ordinal))
                {
                    throw new InvalidDataException($"Unexpected shard name in '{selected}'.");
                }
                files.Add(new AudioModelFile($"{subfolder}/{shard}", Repo: repo));
            }
            if (files.Count == 1)
            {
                throw new InvalidDataException($"No shards in '{selected}'.");
            }
        }
        return files;
    }

    /// <summary>Loads just one component of a multi-component checkpoint.</summary>
    internal static async Task<(IReadOnlyDictionary<string, Tensor> Dict, IDisposable[] Loaders)> LoadSubfolderAsync(
        string repo, string subfolder, string category, CancellationToken cancel)
    {
        IReadOnlyList<AudioModelFile> files = await ResolveSubfolderFilesAsync(repo, subfolder, category, cancel).ConfigureAwait(false);
        Dictionary<string, Tensor> merged = new(StringComparer.Ordinal);
        List<IDisposable> loaders = [];
        try
        {
            foreach (AudioModelFile file in files)
            {
                if (file.Name.EndsWith(".index.json", StringComparison.Ordinal)) continue;
                string path = await AudioModelCache.GetAsync(repo, file.Name, category, ct: cancel).ConfigureAwait(false);
                SafeTensorsLoader loader = new();
                loaders.Add(loader);
                loader.Load(path);
                foreach (KeyValuePair<string, Tensor> entry in loader.GetAllTensors())
                {
                    merged.Add(entry.Key, entry.Value);
                }
            }
            return (merged, [.. loaders]);
        }
        catch
        {
            foreach (IDisposable loader in loaders) loader.Dispose();
            throw;
        }
    }

    /// <summary>Loads a local checkpoint by extension: safetensors (mmap) or a PyTorch pickle.</summary>
    internal static (IReadOnlyDictionary<string, Tensor> Tensors, IDisposable Loader) LoadFile(string path)
    {
        if (path.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase))
        {
            SafeTensorsLoader safeTensors = new SafeTensorsLoader();
            safeTensors.Load(path);
            return (safeTensors.GetAllTensors(), safeTensors);
        }
        AnyFormatCheckpointLoader pickle = new AnyFormatCheckpointLoader();
        pickle.Load(path);
        return (pickle.GetAllTensors(), pickle);
    }

    private static IReadOnlyDictionary<string, Tensor> FilterByPrefix(IReadOnlyDictionary<string, Tensor> all, IReadOnlyList<string>? keyPrefixes)
    {
        if (keyPrefixes is null)
        {
            return all;
        }
        Dictionary<string, Tensor> kept = new Dictionary<string, Tensor>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, Tensor> entry in all)
        {
            if (HasPrefix(entry.Key, keyPrefixes))
            {
                kept[entry.Key] = entry.Value;
            }
        }
        return kept;
    }

    private static bool HasPrefix(string key, IReadOnlyList<string> prefixes)
    {
        foreach (string prefix in prefixes)
        {
            if (key.StartsWith(prefix, StringComparison.Ordinal))
            {
                return true;
            }
        }
        return false;
    }

    internal static HashSet<string> ReadShardNames(string indexPath, IReadOnlyList<string>? keyPrefixes = null)
    {
        HashSet<string> shards = new HashSet<string>(StringComparer.Ordinal);
        using FileStream stream = File.OpenRead(indexPath);
        using JsonDocument document = JsonDocument.Parse(stream);
        if (!document.RootElement.TryGetProperty("weight_map", out JsonElement weightMap))
        {
            throw new InvalidDataException($"Safetensors index '{indexPath}' has no weight_map.");
        }
        foreach (JsonProperty entry in weightMap.EnumerateObject())
        {
            if (entry.Value.GetString() is { Length: > 0 } shard && (keyPrefixes is null || HasPrefix(entry.Name, keyPrefixes)))
            {
                shards.Add(shard);
            }
        }
        return shards;
    }
}
