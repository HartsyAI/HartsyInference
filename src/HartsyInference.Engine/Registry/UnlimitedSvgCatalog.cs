namespace HartsyInference.Engine.Registry;

/// <summary>The <c>unlimited-svg</c> catalog row: Baidu's Unlimited-SVG (MIT), a DeepSeek-OCR-family model that reads an image and writes SVG text.
/// One single-file BF16 checkpoint plus its JSON; hashes were checked against the pinned revision on 2026-12-15.</summary>
internal static class UnlimitedSvgCatalog
{
    /// <summary>Catalog id of the model.</summary>
    internal const string Id = "unlimited-svg";

    private const string Folder = "LLM/" + Id;
    private const string Repo = "baidu/Unlimited-SVG";
    private const string Revision = "cc45db73d62f570bc36e40fbee094ef09b132a2f";

    /// <summary>Builds the entry.</summary>
    internal static CatalogEntry Build() => new()
    {
        Id = Id, Modality = Modality.Text, DisplayName = "Unlimited-SVG (3B, image to SVG)",
        Architecture = "DeepEncoder (SAM ViT-B with windowed relative-position attention, then CLIP-L on its tokens, 16x downsampling, linear projector) "
            + "feeding a 12-layer DeepSeek-V2 decoder (plain multi-head attention, dense layer 0, then 64 routed + 2 shared experts, top 6)",
        Status = ModelStatus.ValidationPending, CliDrivable = true, LoadsFromFolder = true, HuggingFaceRepo = Repo,
        Assets =
        [
            new() { Repo = Repo, RepoPath = "model-00001-of-000001.safetensors", TargetSubdir = Folder, Role = "transformer",
                Sha256 = "d37b9687838eebfd01cb672ef35257e4aa8cddb3b43418545e4f3499b82f8282" },
            new() { Repo = Repo, RepoPath = "config.json", TargetSubdir = Folder, Role = "config",
                Sha256 = "3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f" },
            new() { Repo = Repo, RepoPath = "tokenizer.json", TargetSubdir = Folder, Role = "tokenizer",
                Sha256 = "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad" },
            new() { Repo = Repo, RepoPath = "model.safetensors.index.json", TargetSubdir = Folder, Role = "config",
                Sha256 = "7176cc8c588a0f1e0bd4736f6dc0f507520adf197f0380d13a2aea3e4fcd2695" },
        ],
        Variants =
        [
            new CatalogVariant
            {
                Id = "bf16", DisplayName = "Official BF16 safetensors", Flavor = null,
                Components = CatalogComponents.Backbone | CatalogComponents.Vision,
                Source = new CatalogShardSet
                {
                    Repo = Repo, Revision = Revision, TargetSubdir = Folder,
                    FileCount = 1, TotalBytes = 6_672_547_088, Files = ["model-00001-of-000001.safetensors"],
                    SupportFiles = ["config.json", "model.safetensors.index.json", "processor_config.json", "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "LICENSE"],
                    Sha256ByFile = new Dictionary<string, string>
                    {
                        ["model-00001-of-000001.safetensors"] = "d37b9687838eebfd01cb672ef35257e4aa8cddb3b43418545e4f3499b82f8282",
                        ["model.safetensors.index.json"] = "7176cc8c588a0f1e0bd4736f6dc0f507520adf197f0380d13a2aea3e4fcd2695",
                        ["config.json"] = "3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f",
                        ["processor_config.json"] = "0fe7ba9aa6b967a90e4af40d43c8030cbdd3dbcfbb387b8907625d5e54f0dbbe",
                        ["special_tokens_map.json"] = "ab4bd57ce17d62e39e0a39e739de1e407484f090f0b2c7e391312bca7a5b061a",
                        ["tokenizer.json"] = "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad",
                        ["tokenizer_config.json"] = "6c0effa3f079bc97fb363e3813c0d272adde38d6c8645a06e0e1d554fef87f94",
                        ["LICENSE"] = "574897fbc28338fab9e68c92e2ee17b5a011e0e7dca3dab94974a1db80863c56",
                    },
                },
                Notes = "MIT. Needs about 6.7 GB of device memory for the weights plus the cache of a long reply; the whole page is read at 2048 x 2048 "
                    + "(1,057 image tokens) and the reply is greedy. The reply is SVG text; the text service hands back the first well-formed "
                    + "<svg> document in it, parsed as XML with DTDs refused and nothing fetched or run. Pass an image (CLI: --image) and "
                    + "optionally --max-tokens; the model card allows up to 30,000.",
            },
        ],
    };
}
