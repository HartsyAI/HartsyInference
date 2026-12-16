namespace HartsyInference.Engine.Registry;

/// <summary>
/// The Universal Brain row (Meta FAIR, <c>facebook/universal-brain-base</c> at <c>dacd78fe5461a94a094c3fbba84858eff74de3a7</c>, code <c>facebookresearch/universal-brain</c>): an encoder that turns a
/// brain recording into one 768-wide token per channel and 0.5 s patch, plus four register tokens. This build runs EEG; MEG, iEEG, fMRI and fNIRS are refused by name.
/// <para>Licence: <b>CC-BY-NC-4.0</b>, non-commercial. Local research use is fine; hosting it on hartsy.ai or any paid service is not covered. It is a research encoder, not a medical device, and
/// its tokens are not a diagnosis. Recorded, not enforced: a licence never blocks a model here.</para>
/// <para>Files: <c>model.safetensors</c> (0.5 GB, F32) and <c>config.json</c>, both pinned by sha256.</para>
/// </summary>
internal static class UniversalBrainCatalog
{
    /// <summary>Catalog id of the base row.</summary>
    internal const string BaseId = "universal-brain-base";

    private const string Repo = "facebook/universal-brain-base";
    private const string Revision = "dacd78fe5461a94a094c3fbba84858eff74de3a7";
    private const string Folder = "Signal/universal-brain-base";

    /// <summary>The base row.</summary>
    internal static CatalogEntry Base() => new()
    {
        Id = BaseId, Modality = Modality.Signal,
        DisplayName = "Universal Brain base (EEG encoder; research use, CC-BY-NC-4.0 non-commercial, not a medical device)",
        Architecture = "per-patch conv CNN, Fourier channel-position and time embeddings, 12 bidirectional pre-norm RMSNorm/SwiGLU blocks, 4 register tokens",
        Status = ModelStatus.ValidationPending, CliDrivable = true, LoadsFromFolder = true, HuggingFaceRepo = Repo,
        Assets =
        [
            new() { Repo = Repo, RepoPath = "model.safetensors", Revision = Revision, TargetSubdir = Folder, Role = "transformer",
                Sha256 = "43ff00ec3aa96ea2756def8be94512de01d24df99c53ed02903253e7ef3aad83" },
            new() { Repo = Repo, RepoPath = "config.json", Revision = Revision, TargetSubdir = Folder, Role = "config",
                Sha256 = "e60b67f7346927e7e781cdba48a7d1071793f8095f23703b0cd9bbc25a21b8fb" },
        ],
    };
}
