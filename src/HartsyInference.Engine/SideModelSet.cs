namespace HartsyInference.Engine;

/// <summary>A side model as the weight files it is published in: one file, or several that open as one checkpoint (each file
/// names its own folder). <see cref="ModelDownloader.EnsureSideModelSetAsync(SideModelSet, Action{ModelAsset, double}?, CancellationToken)"/>
/// fetches the set and returns the paths in load order. A shard index is not part of a set: the loader opens the files it is given.</summary>
public sealed record SideModelSet
{
    /// <summary>Every file of the set, in load order. Opened as one checkpoint, a tensor a later file holds replaces the same-named
    /// tensor of an earlier one.</summary>
    public required IReadOnlyList<ModelAsset> Files { get; init; }

    /// <summary>A side model that is one file.</summary>
    public static SideModelSet Of(ModelAsset file)
    {
        ArgumentNullException.ThrowIfNull(file);
        return new SideModelSet { Files = [file] };
    }

    /// <summary>A sharded checkpoint from one Hugging Face repository at one commit, kept under its repository file names in
    /// <paramref name="folder"/> of <paramref name="targetSubdir"/>. Every shard carries its SHA-256.</summary>
    /// <param name="revision">The commit the files are pinned to.</param>
    /// <param name="shards">Each shard's repository path and SHA-256, in load order.</param>
    public static SideModelSet Sharded(string repo, string revision, string targetSubdir, string folder, string role,
        params (string RepoPath, string Sha256)[] shards)
    {
        ArgumentException.ThrowIfNullOrEmpty(repo);
        ArgumentException.ThrowIfNullOrEmpty(revision);
        ArgumentException.ThrowIfNullOrEmpty(folder);
        ArgumentNullException.ThrowIfNull(shards);
        if (shards.Length == 0)
            throw new ArgumentException("A sharded side model needs at least one shard.", nameof(shards));
        List<ModelAsset> files = new(shards.Length);
        foreach ((string repoPath, string sha256) in shards)
        {
            if (string.IsNullOrWhiteSpace(sha256))
                throw new ArgumentException($"Shard '{repoPath}' of '{repo}' has no SHA-256.", nameof(shards));
            files.Add(new ModelAsset
            {
                Repo = repo,
                RepoPath = repoPath,
                Revision = revision,
                TargetSubdir = targetSubdir,
                TargetName = $"{folder}/{Path.GetFileName(repoPath)}",
                Role = role,
                Sha256 = sha256,
            });
        }
        return new SideModelSet { Files = files };
    }

    /// <summary>This set with one more file, loaded after the others, so the tensors it holds replace theirs.</summary>
    public SideModelSet WithOverride(ModelAsset file)
    {
        ArgumentNullException.ThrowIfNull(file);
        return new SideModelSet { Files = [.. Files, file] };
    }
}
