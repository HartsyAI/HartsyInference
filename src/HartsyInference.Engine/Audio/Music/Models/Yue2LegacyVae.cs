using HartsyInference.Audio.Cache;

namespace HartsyInference.Engine.Audio;

/// <summary>The legacy VAE decoder of YuE2 (<c>m-a-p/YuE2-Vae-legacy</c>), the file a caller names as <c>--vae legacy</c>: pinned to one commit and one hash, so the file a caller gets is the one that was checked.
/// It holds the checkpoint's own <c>vae.</c> tensors without that prefix, 435 of them. CC BY-NC 4.0, like the rest of YuE2.</summary>
internal static class Yue2LegacyVae
{
    /// <summary>The name a request uses for it.</summary>
    internal const string Name = "legacy";

    /// <summary>The hub repository.</summary>
    internal const string Repo = "m-a-p/YuE2-Vae-legacy";

    /// <summary>The commit the file is fetched at.</summary>
    internal const string Revision = "d0585a9cdbb36e8b6930046974500ad7078317ca";

    /// <summary>The file in the repository.</summary>
    internal const string FileName = "model.safetensors";

    /// <summary>The file's size in bytes.</summary>
    internal const long Size = 530_512_720;

    /// <summary>The file's SHA-256.</summary>
    internal const string Sha256 = "b6d283628913bb41145ba99e2314eef613905ee95f690eb70e8212d5f4965044";

    /// <summary>The audio cache category it is stored under, beside the YuE2 checkpoint.</summary>
    internal const string Category = "music";

    /// <summary>The local file, fetched at the pinned commit and checked against the pinned hash when it is not already there.</summary>
    internal static Task<string> FetchAsync(CancellationToken cancel)
        => AudioModelCache.GetPinnedAsync(Repo, FileName, Category, Revision, Sha256, progress: null, cancel);
}
