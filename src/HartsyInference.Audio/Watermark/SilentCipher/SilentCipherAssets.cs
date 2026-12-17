using HartsyInference.Audio.Cache;
using HartsyInference.Core.Exceptions;

namespace HartsyInference.Audio.Watermark.SilentCipher;

/// <summary>A SilentCipher file the watermark needs is not where it was looked for. The message names the file, where it should be, and where it is fetched from.</summary>
public sealed class SilentCipherAssetMissingException(string message) : HartsyInferenceException(message);

/// <summary>The pinned SilentCipher checkpoint and where it lives. Models that mark their audio require these files; a missing one stops the run instead of
/// returning unmarked audio.
/// <para>Licence: the code is MIT (© Sony Research Inc., <c>SesameAILabs/silentcipher</c> d46d7d08, the fork Irodori-TTS follows). The Hugging Face card of
/// <c>sony/silentcipher</c> carries no licence metadata for the weights and its README states the MIT licence for the code only; that is recorded here as found.</para></summary>
public static class SilentCipherAssets
{
    /// <summary>Hugging Face repository of the checkpoint.</summary>
    public const string Repo = "sony/silentcipher";

    /// <summary>The commit the files are pinned to.</summary>
    public const string Revision = "a1c4d021905e0dc5b24be5f68db5fc4dba410ee1";

    /// <summary>Audio cache category the files are kept under.</summary>
    public const string Category = "watermark";

    /// <summary>Folder of the 44.1 kHz checkpoint inside the repo.</summary>
    public const string Subfolder = "44_1_khz/73999_iteration";

    /// <summary>Settings file name.</summary>
    public const string HparamsFile = "hparams.yaml";

    /// <summary>Carrier encoder file name.</summary>
    public const string EncoderFile = "enc_c.ckpt";

    /// <summary>Carrier decoder file name.</summary>
    public const string CarrierDecoderFile = "dec_c.ckpt";

    /// <summary>Message decoder file name.</summary>
    public const string MessageDecoderFile = "dec_m_0.ckpt";

    private static readonly (string Name, string Sha256)[] Pins =
    [
        (HparamsFile, "27735fd4db0c00c29fef7af872ad1e5efe854e48d530a86c75beac2b87f09ce3"),
        (EncoderFile, "ff64f80d2391fdfc888e4103c499be4a2c958e59626587a1eab6db93204814c7"),
        (CarrierDecoderFile, "c23b57635172b2fbd3a8531d15ba76b5885a10d0fe902ccb823c521c56041b33"),
        (MessageDecoderFile, "829540c058270d29788f05294894d45bf436e44add0e1099422242ebb94b7088"),
    ];

    /// <summary>The pinned files a role needs, with their digests.</summary>
    public static IReadOnlyList<AudioModelFile> Files(bool embedder = true, bool detector = true) =>
    [
        .. Pins.Where(p => p.Name == HparamsFile || (embedder && p.Name is EncoderFile or CarrierDecoderFile) || (detector && p.Name == MessageDecoderFile))
            .Select(p => new AudioModelFile($"{Subfolder}/{p.Name}", Sha256: p.Sha256)),
    ];

    /// <summary>Fetches what is not on disk yet (pinned commit, digest checked) and returns the folder that holds the files.</summary>
    /// <exception cref="SilentCipherAssetMissingException">The files could not be fetched.</exception>
    public static async Task<string> FetchAsync(bool embedder = true, bool detector = true, CancellationToken ct = default)
    {
        try
        {
            IReadOnlyDictionary<string, string> paths = await AudioModelCache
                .FetchAllAsync(Repo, Files(embedder, detector), Category, Revision, ct: ct).ConfigureAwait(false);
            return Path.GetDirectoryName(paths[$"{Subfolder}/{HparamsFile}"])!;
        }
        catch (Exception ex) when (ex is not OperationCanceledException and not SilentCipherAssetMissingException)
        {
            throw new SilentCipherAssetMissingException(
                $"The SilentCipher watermark files could not be fetched ({ex.Message}). They come from https://huggingface.co/{Repo} at commit {Revision} "
                + $"({Subfolder}/{HparamsFile}, {EncoderFile}, {CarrierDecoderFile}, {MessageDecoderFile}) and are kept under '{AudioModelCache.GetRepoDirectory(Repo, Category)}'. "
                + "Audio from a model that carries this watermark is never returned without it.");
        }
    }

    /// <summary>Checks that the files a role needs are in <paramref name="folder"/>.</summary>
    /// <exception cref="SilentCipherAssetMissingException">One is not; the message names it and where it is fetched from.</exception>
    public static void RequireFiles(string folder, bool embedder, bool detector)
    {
        foreach (AudioModelFile file in Files(embedder, detector))
        {
            string name = Path.GetFileName(file.Name);
            if (!File.Exists(Path.Combine(folder, name)))
                throw new SilentCipherAssetMissingException(
                    $"SilentCipher file '{name}' is missing from '{folder}'. It is fetched from https://huggingface.co/{Repo} ({file.Name}, commit {Revision}, sha256 {file.Sha256}) "
                    + $"into '{AudioModelCache.GetRepoDirectory(Repo, Category)}'. Audio from a model that carries this watermark is never returned without it.");
        }
    }
}
