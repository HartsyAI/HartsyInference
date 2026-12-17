namespace HartsyInference.Engine.Registry;

/// <summary>
/// The Magenta RealTime 3 row (Google, <c>google/magenta-realtime-3</c> at <c>d432ee581d834114ee99e1b11cca1b1d91f5b61b</c>, code
/// <c>magenta/magenta-realtime</c>): text-to-music that streams 40 ms stereo frames at 48 kHz for as long as it runs and takes style
/// changes while it plays. Audio input and audio style prompts are not part of this build.
/// <para>Licence: the weights are <b>CC-BY-4.0</b>; credit "Magenta RealTime by Google" wherever the music or the model is shown.
/// Recorded, not enforced.</para>
/// <para>Files keep the repository's layout under one folder: the depthformer checkpoint (9.5 GB, F32), the SpectroStream decoder and the
/// four MusicCoCa text files, each pinned by sha256. The encoder, quantizer and audio-embedding files of the repository are not
/// fetched; nothing here reads them.</para>
/// </summary>
internal static class MagentaRtCatalog
{
    /// <summary>Catalog id of the row.</summary>
    internal const string Id = "magenta-rt3";

    /// <summary>Folder under the models root that holds the repository's layout.</summary>
    internal const string Folder = "Audio/magenta-realtime-3";

    private const string Repo = "google/magenta-realtime-3";
    private const string Revision = "d432ee581d834114ee99e1b11cca1b1d91f5b61b";

    /// <summary>The row.</summary>
    internal static CatalogEntry Base() => new()
    {
        Id = Id, Modality = Modality.LiveMusic,
        DisplayName = "Magenta RealTime 3 (live text-to-music with style changes while it plays; CC-BY-4.0, credit Google)",
        Architecture = "MusicCoCa text style tokens; depthformer (encoder, temporal and depth transformers over ring windows); "
            + "SpectroStream decoder, 12 codebooks at 25 frames per second",
        Status = ModelStatus.ValidationPending, CliDrivable = true, HuggingFaceRepo = Repo, Licence = "CC-BY-4.0",
        Assets =
        [
            Asset("checkpoints/mrt3_base.safetensors", "transformer",
                "7cf961f6b16a21e51ed10832051a9a7f7147e0d869d54d16d040edb411ab1b96"),
            Asset("resources/spectrostream/decoder.safetensors", "decoder",
                "0ac6f100a24945fb434783fde6acd7902ceaa8bca492ca317edfc75dd51c42dd"),
            Asset("resources/musiccoca/spm.model", "tokenizer",
                "ff325a99b61ba5726cf6437cde6eefbb633dbaa363a684f7a97ed99b55202cca"),
            Asset("resources/musiccoca/text_encoder.tflite", "text encoder",
                "e1222e3418cbe8cc2623939571bae8e9ab6f0d511404b0d83da69f4e6e11b272"),
            Asset("resources/musiccoca/mapper.tflite", "text mapper",
                "2f9743cc8f121a588b69c7f4d79a2a4111ce81864cbde8830054cd5e97f3d717"),
            Asset("resources/musiccoca/pretrained_vector_quantizer.tflite", "style quantizer",
                "7a8a19e2119ad405818eae84a331a970f1a582b3389d4bfd27814f75b455a444"),
        ],
    };

    private static ModelAsset Asset(string repoPath, string role, string sha256) => new()
    {
        Repo = Repo, RepoPath = repoPath, Revision = Revision, Role = role, Sha256 = sha256,
        TargetSubdir = $"{Folder}/{Path.GetDirectoryName(repoPath)!.Replace('\\', '/')}",
    };
}
