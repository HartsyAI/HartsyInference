namespace HartsyInference.Engine;

/// <summary>A side model as the files it is published in: one file, or the weight shards of one checkpoint with the index that names
/// them, saved together in one folder. <see cref="ModelDownloader.EnsureSideModelSetAsync(SideModelSet, Action{ModelAsset, double}?, CancellationToken)"/>
/// fetches the set, and the weight paths it returns open as one checkpoint.</summary>
public sealed record SideModelSet
{
    /// <summary>The <see cref="ModelAsset.Role"/> of a shard index: fetched with the set, not opened as weights.</summary>
    public const string IndexRole = "config";

    /// <summary>Every file of the set: the weight files in load order, then the index when there is one.</summary>
    public required IReadOnlyList<ModelAsset> Files { get; init; }

    /// <summary>The weight files, in load order.</summary>
    public IReadOnlyList<ModelAsset> Weights => [.. Files.Where(file => file.Role != IndexRole)];

    /// <summary>A side model that is one file.</summary>
    public static SideModelSet Of(ModelAsset file)
    {
        ArgumentNullException.ThrowIfNull(file);
        return new SideModelSet { Files = [file] };
    }

    /// <summary>A sharded checkpoint from one Hugging Face repository at one commit, kept under its repository file names in
    /// <paramref name="folder"/> of <paramref name="targetSubdir"/>. Every shard carries its SHA-256.</summary>
    /// <param name="revision">The commit the files are pinned to.</param>
    /// <param name="index">The shard index's repository path and SHA-256.</param>
    /// <param name="shards">Each shard's repository path and SHA-256, in load order.</param>
    public static SideModelSet Sharded(string repo, string revision, string targetSubdir, string folder, string role,
        (string RepoPath, string Sha256) index, params (string RepoPath, string Sha256)[] shards)
    {
        ArgumentException.ThrowIfNullOrEmpty(repo);
        ArgumentException.ThrowIfNullOrEmpty(revision);
        ArgumentException.ThrowIfNullOrEmpty(folder);
        ArgumentNullException.ThrowIfNull(shards);
        if (shards.Length == 0)
            throw new ArgumentException("A sharded side model needs at least one shard.", nameof(shards));
        List<ModelAsset> files = new(shards.Length + 1);
        foreach ((string repoPath, string sha256) in shards)
        {
            if (string.IsNullOrWhiteSpace(sha256))
                throw new ArgumentException($"Shard '{repoPath}' of '{repo}' has no SHA-256.", nameof(shards));
            files.Add(File(repo, revision, targetSubdir, folder, repoPath, role, sha256));
        }
        files.Add(File(repo, revision, targetSubdir, folder, index.RepoPath, IndexRole, index.Sha256));
        return new SideModelSet { Files = files };
    }

    private static ModelAsset File(string repo, string revision, string targetSubdir, string folder, string repoPath, string role,
        string sha256) => new()
    {
        Repo = repo,
        RepoPath = repoPath,
        Revision = revision,
        TargetSubdir = targetSubdir,
        TargetName = $"{folder}/{Path.GetFileName(repoPath)}",
        Role = role,
        Sha256 = sha256,
    };
}
