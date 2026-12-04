using System.Text;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Variants;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>Every row of the Ming-Image package table, each contradiction, the refusals, and the upstream config rules. Most tests
/// use synthetic facts (CPU lane: no weight is read or hashed); the real-file checks are gated and tagged Integration.</summary>
public sealed class MingImagePackageResolverTests
{
    private const string LocalDesign02Int8 = @"E:\Models\Ming-Image\diffusion_models\ming_image_0.2_design_int8_convrot.safetensors";

    private static MingImageFact Dit(MingImageFile file, bool pads) =>
        new(@"C:\models\" + file.FileName, file.Bytes, file.Sha256, CapPad: pads, XPad: pads);

    private static MingImageFact Plain(MingImageFile file) => new(@"C:\models\" + file.FileName, file.Bytes, file.Sha256);

    private static MingImageFact Unknown(string name, long bytes) => new(@"C:\models\" + name, bytes, null);

    private static MingImageEvidence Single(MingImageFact transformer, ModelVariant? variant = null, MingImageFact? te = null,
        MingImageFact? vae = null) =>
        new(transformer.Path, IsDirectory: false, Configs: null, transformer, variant, te, vae);

    private static bool IsLayer(MingImageFile file) => file.Capability == MingImageCapability.DesignLayer;

    public static TheoryData<MingImageFile> DitRows()
    {
        TheoryData<MingImageFile> rows = new();
        foreach (MingImageFile file in MingImageManifest.All.Where(file => file.Kind == MingImageComponentKind.Transformer))
        {
            rows.Add(file);
        }
        return rows;
    }

    [Theory]
    [MemberData(nameof(DitRows))]
    public void EveryManifestTransformerResolvesToItsOwnCapabilityAndRelease(MingImageFile file)
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(Dit(file, IsLayer(file))));

        Assert.Equal(file.Capability, package.Capability);
        Assert.Equal(file.Release, package.Release);
        Assert.True(package.Transformer.Identified);
        Assert.Empty(package.Warnings);
    }

    [Fact]
    public void Design02Int8IsIdentifiedByHashAndFileNamesNoOtherBuild()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(Dit(MingImageManifest.Dit02DesignInt8ConvRot, pads: false)));

        Assert.Equal(MingImageCapability.Design, package.Capability);
        Assert.Equal(MingImageRelease.V0_2, package.Release);
        Assert.Contains("ming_image_0.2_design_int8_convrot", package.Evidence);
    }

    [Fact]
    public void Zero1And02DesignHaveTheSameShapeButTheirOwnHashes()
    {
        MingImageFile zero1 = MingImageManifest.Dit01DesignInt8ConvRot;
        MingImageFile zero2 = MingImageManifest.Dit02DesignInt8ConvRot;

        Assert.Equal(MingImageRelease.V0_1, MingImagePackageResolver.Decide(Single(Dit(zero1, false))).Release);
        Assert.Equal(MingImageRelease.V0_2, MingImagePackageResolver.Decide(Single(Dit(zero2, false))).Release);
        Assert.Equal(zero1.FileName, MingImageManifest.FindBySha256(zero2.Bytes, zero1.Sha256)!.FileName);
        Assert.Equal(zero2.FileName, MingImageManifest.FindBySha256(zero2.Bytes, zero2.Sha256)!.FileName);
    }

    [Fact]
    public void ManifestMatchesOnlyWhenTheSizeAlsoMatches()
    {
        Assert.Null(MingImageManifest.FindBySha256(MingImageManifest.Dit02DesignInt8ConvRot.Bytes + 1,
            MingImageManifest.Dit02DesignInt8ConvRot.Sha256));
        Assert.NotNull(MingImageManifest.FindBySha256(MingImageManifest.Dit02DesignInt8ConvRot.Bytes,
            MingImageManifest.Dit02DesignInt8ConvRot.Sha256.ToUpperInvariant()));
    }

    [Fact]
    public void ManifestCarriesNineteenFilesWithDistinctHashes()
    {
        Assert.Equal(19, MingImageManifest.All.Count);
        Assert.Equal(19, MingImageManifest.All.Select(file => file.Sha256).Distinct(StringComparer.OrdinalIgnoreCase).Count());
    }

    [Fact]
    public void DirectoryWithConfigsIsUnidentifiedButCapabilityComesFromTheConfigs()
    {
        MingImageEvidence evidence = new(@"C:\models\pkg", IsDirectory: true,
            Configs: new MingImageConfigProfile(MingImageCapability.Design, "transformer/config.json and vae/config.json", VaeValidated: true),
            Transformer: new MingImageFact(@"C:\models\pkg\transformer", Bytes: -1), Variant: null, TextEncoder: null, Vae: null);

        MingImagePackage package = MingImagePackageResolver.Decide(evidence);

        Assert.Equal(MingImageCapability.Design, package.Capability);
        Assert.Equal(MingImageRelease.Unidentified, package.Release);
        Assert.False(package.Transformer.Identified);
        Assert.True(package.Vae!.Identified, "a VAE validated by its config is not a pairing warning");
        Assert.Empty(package.Warnings);
    }

    [Fact]
    public void KnownLayerTransformerContradictingItsConfigsIsRefused()
    {
        MingImageEvidence evidence = new(@"C:\models\pkg", IsDirectory: true,
            Configs: new MingImageConfigProfile(MingImageCapability.Design, "transformer/config.json"),
            Transformer: Dit(MingImageManifest.Dit02DesignLayerInt8ConvRot, pads: true), Variant: null, TextEncoder: null, Vae: null);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(evidence));
        Assert.Contains("declares Design", error.Message);
        Assert.Contains("ming_image_0.2_design_layer_int8_convrot", error.Message);
    }

    [Fact]
    public void PadTokensInADesignPackageAreRefusedByName()
    {
        MingImageFact fact = new(@"C:\models\unknown.safetensors", 123, null, CapPad: true, XPad: true);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() =>
            MingImagePackageResolver.Decide(Single(fact, MingImageVariants.Design02)));
        Assert.Contains("cap_pad_token", error.Message);
        Assert.Contains("Design (zero_masked)", error.Message);
    }

    [Fact]
    public void MissingPadTokensInADesignLayerPackageAreRefusedByName()
    {
        MingImageFact fact = new(@"C:\models\unknown.safetensors", 123, null, CapPad: false, XPad: false);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() =>
            MingImagePackageResolver.Decide(Single(fact, MingImageVariants.DesignLayer02)));
        Assert.Contains("learned padding", error.Message);
    }

    [Fact]
    public void KnownTextEncoderOfAnotherReleaseIsRefused()
    {
        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignInt8ConvRot, pads: false), te: Plain(MingImageManifest.TextEncoder01W4A8))));
        Assert.Contains("known mismatch", error.Message);
        Assert.Contains("ming_image_0.1_ling_mini_2.0_w4a8", error.Message);
    }

    [Fact]
    public void LayerTextEncoderWithADesignTransformerIsRefused()
    {
        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignInt8ConvRot, pads: false), te: Plain(MingImageManifest.TextEncoder02LayerInt8ConvRot))));
        Assert.Contains("pairs only with Design-Layer", error.Message);
    }

    [Fact]
    public void PlainTextEncoderPairsWithDesignLayer()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignLayerInt8ConvRot, pads: true), te: Plain(MingImageManifest.TextEncoder02W4A8)));

        Assert.Empty(package.Warnings);
        Assert.True(package.TextEncoder!.Identified);
    }

    [Fact]
    public void LayerTextEncoderPairsWithDesignLayer()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignLayerInt8ConvRot, pads: true), te: Plain(MingImageManifest.TextEncoder02LayerW4A8)));

        Assert.Empty(package.Warnings);
    }

    [Fact]
    public void UnidentifiedTextEncoderLoadsWithAPairingNotVerifiedWarning()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignInt8ConvRot, pads: false), te: Unknown("my_encoder.safetensors", 77)));

        Assert.False(package.TextEncoder!.Identified);
        Assert.Single(package.Warnings);
        Assert.Contains("pairing not verified", package.Warnings[0]);
    }

    [Fact]
    public void UnidentifiedVaeLoadsWithAPairingNotVerifiedWarning()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignInt8ConvRot, pads: false), vae: Unknown("my_vae.safetensors", 88)));

        Assert.False(package.Vae!.Identified);
        Assert.Contains("pairing not verified", package.Warnings.Single());
    }

    [Fact]
    public void KnownVaeIsSharedByBothReleases()
    {
        MingImageFact vae = Plain(MingImageManifest.Vae);

        Assert.True(MingImagePackageResolver.Decide(Single(Dit(MingImageManifest.Dit01DesignInt8ConvRot, false), MingImageVariants.Design01,
            vae: vae)).Vae!.Identified);
        Assert.True(MingImagePackageResolver.Decide(Single(Dit(MingImageManifest.Dit02DesignInt8ConvRot, false), vae: vae)).Vae!.Identified);
    }

    [Fact]
    public void UnknownSingleFileWithoutAVariantIsRefusedAndNamesTheVariants()
    {
        MingImageEvidence evidence = Single(Unknown("ming_image_0.2_design_int8_convrot_copy.safetensors", 1234));

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(evidence));
        Assert.Contains("0.2-design", error.Message);
        Assert.Contains("the file name never decides it", error.Message);
    }

    [Fact]
    public void UnknownSingleFileWithAVariantTakesTheCallersBuildAsUnidentified()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(Unknown("copy.safetensors", 1234), MingImageVariants.Design02));

        Assert.Equal(MingImageRelease.V0_2, package.Release);
        Assert.Equal(MingImageCapability.Design, package.Capability);
        Assert.False(package.Transformer.Identified);
    }

    [Fact]
    public void VariantContradictingAKnownFileIsRefused()
    {
        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit01DesignInt8ConvRot, pads: false), MingImageVariants.Design02)));
        Assert.Contains("the manifest says 0.1", error.Message);
    }

    [Fact]
    public void VariantOfTheOtherCapabilityIsRefusedForAKnownFile()
    {
        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignInt8ConvRot, pads: false), MingImageVariants.DesignLayer02)));
        Assert.Contains("is Design-Layer", error.Message);
    }

    [Fact]
    public void KnownTransformerSlotHoldingAVaeIsRefused()
    {
        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(Single(
            Plain(MingImageManifest.Vae))));
        Assert.Contains("is a VAE, not a transformer", error.Message);
    }

    [Theory]
    [InlineData(MingImageTask.Edit)]
    [InlineData(MingImageTask.LayerDecomposition)]
    public void EditAndLayerDecompositionAreRefusedByName(MingImageTask task)
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(Dit(MingImageManifest.Dit02DesignInt8ConvRot, false)));

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => MingImagePackageResolver.RequireSupported(package, task));
        Assert.Contains("not implemented yet", error.Message);
    }

    [Fact]
    public void DesignLayerGenerationIsRefusedByName()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(Dit(MingImageManifest.Dit02DesignLayerInt8ConvRot, true)));

        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            MingImagePackageResolver.RequireSupported(package, MingImageTask.TextToImage));
        Assert.Contains("Design-Layer generation", error.Message);
    }

    [Fact]
    public void ZeroOneGenerationIsRefusedByName()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(Dit(MingImageManifest.Dit01DesignInt8ConvRot, false)));

        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            MingImagePackageResolver.RequireSupported(package, MingImageTask.TextToImage));
        Assert.Contains("0.1 generation", error.Message);
    }

    [Fact]
    public void UnidentifiedDirectoryIsRefusedForGeneration()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(new MingImageEvidence(@"C:\models\pkg", true,
            new MingImageConfigProfile(MingImageCapability.Design, "transformer/config.json"),
            new MingImageFact(@"C:\models\pkg\transformer", -1), null, null, null));

        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            MingImagePackageResolver.RequireSupported(package, MingImageTask.TextToImage));
        Assert.Contains("not identified", error.Message);
    }

    [Fact]
    public void Design02ManifestFileGeneratesAfterTheGate()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(Single(Dit(MingImageManifest.Dit02DesignInt8ConvRot, false)));

        Assert.Null(Record.Exception(() => MingImagePackageResolver.RequireSupported(package, MingImageTask.TextToImage)));
    }

    [Fact]
    public void VariantNamesMatchCaseInsensitivelyAndExposeTheirReleaseAndCapability()
    {
        Assert.Equal(MingImageVariants.Design02, MingImageVariants.Catalog.Find("0.2-DESIGN"));
        Assert.Equal((MingImageRelease.V0_2, MingImageCapability.DesignLayer), MingImageVariants.Describe(MingImageVariants.DesignLayer02));
        Assert.Equal(MingImageVariants.Design02, MingImageVariants.Catalog.Default);
    }

    [Fact]
    public async Task UnknownFileOnDiskIsRefusedUntilAVariantIsNamed()
    {
        using TempDirectory temp = new();
        string file = temp.WriteSafetensors("copy.safetensors", "noise_refiner.0.x", "context_refiner.0.x", "t_embedder.mlp.0.weight");

        await Assert.ThrowsAsync<MingImagePackageException>(() => MingImagePackageResolver.ResolveAsync(new MingImageRequest(file)));

        MingImagePackage package = await MingImagePackageResolver.ResolveAsync(new MingImageRequest(file, Variant: "0.2-design"));
        Assert.Equal(MingImageCapability.Design, package.Capability);
        Assert.False(package.Transformer.Identified);
    }

    [Fact]
    public async Task UnknownVariantNameIsAnArgumentError()
    {
        using TempDirectory temp = new();
        string file = temp.WriteSafetensors("copy.safetensors", "noise_refiner.0.x");

        await Assert.ThrowsAsync<ArgumentException>(() => MingImagePackageResolver.ResolveAsync(new MingImageRequest(file, Variant: "9.9")));
    }

    [Fact]
    public async Task MissingPackagePathIsFileNotFound()
    {
        await Assert.ThrowsAsync<FileNotFoundException>(() => MingImagePackageResolver.ResolveAsync(
            new MingImageRequest(Path.Combine(Path.GetTempPath(), "no-such-ming-" + Guid.NewGuid().ToString("N")))));
    }

    [PresentFileFact(LocalDesign02Int8)]
    [Trait("Category", "Integration")]
    public async Task LocalDesign02Int8IsIdentifiedByHashingTheRealFile()
    {
        // The real file is hashed (once; the hash is cached on disk), so the manifest match is the one a user would get.
        MingImagePackage package = await MingImagePackageResolver.ResolveAsync(new MingImageRequest(LocalDesign02Int8));

        Assert.Equal(MingImageCapability.Design, package.Capability);
        Assert.Equal(MingImageRelease.V0_2, package.Release);
        Assert.True(package.Transformer.Identified);
        Assert.Equal(MingImageManifest.Dit02DesignInt8ConvRot.Sha256, package.Transformer.Sha256);
    }

    [PresentFileFact(LocalDesign02Int8)]
    [Trait("Category", "Integration")]
    public void LocalDesign02Int8HeaderHasNoPadTokens()
    {
        CheckpointProbe header = CheckpointProbe.Read(LocalDesign02Int8);

        Assert.DoesNotContain(header.Keys, key => key.EndsWith("pad_token", StringComparison.Ordinal));
    }

    [Fact]
    public async Task ResolveAsyncRefusesAFileWhoseHeaderCannotBeRead()
    {
        using TempDirectory temp = new();
        string file = temp.Write("broken.safetensors", "not a safetensors header");

        await Assert.ThrowsAsync<MingImagePackageException>(() => MingImagePackageResolver.ResolveAsync(new MingImageRequest(file, Variant: "0.2-design")));
    }

    [Fact]
    public void NewDesignConfigsDeriveDesignAndTheVaeIsValidated()
    {
        using TempDirectory package = new();
        package.Write("transformer/config.json", Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "false")));
        package.Write("vae/config.json", Json(("_class_name", "\"AutoencoderKLQwenImage\""), ("input_channels", "4")));

        MingImageConfigProfile profile = MingImageConfigs.ReadDirectory(package.Path);

        Assert.Equal(MingImageCapability.Design, profile.Capability);
    }

    [Fact]
    public void NewLayerConfigsDeriveDesignLayer()
    {
        using TempDirectory package = new();
        package.Write("transformer/config.json", Json(("alignment_padding_mode", "\"learned\""), ("multi_frame_output", "true")));
        package.Write("vae/config.json", Json(("_class_name", "\"AutoencoderKLQwenImage\""), ("in_channels", "4")));

        Assert.Equal(MingImageCapability.DesignLayer, MingImageConfigs.ReadDirectory(package.Path).Capability);
    }

    [Theory]
    [InlineData("{\"alignment_padding_mode\":\"zero_masked\"}")]
    [InlineData("{\"multi_frame_output\":false}")]
    public void PartialCapabilityPairIsRefused(string transformer)
    {
        using TempDirectory package = Package(transformer);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("must be declared together", error.Message);
    }

    [Fact]
    public void UnsupportedCapabilityPairIsRefused()
    {
        using TempDirectory package = Package(Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "true")));

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("unsupported capability pair", error.Message);
    }

    [Theory]
    [InlineData("\"learned\"", "false")]
    [InlineData("\"zero_masked\"", "true")]
    [InlineData("\"bogus\"", "false")]
    [InlineData("\"bogus\"", "true")]
    public void EveryOtherCapabilityPairIsRefused(string padding, string multiFrame)
    {
        using TempDirectory package = Package(Json(("alignment_padding_mode", padding), ("multi_frame_output", multiFrame)));

        Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
    }

    [Fact]
    public void IntegerInPlaceOfBooleanIsRefused()
    {
        using TempDirectory package = Package(Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "0")));

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("must be a boolean", error.Message);
    }

    [Theory]
    [InlineData("{\"_class_name\":\"AutoencoderKLQwenImage\",\"input_channels\":3}")]
    [InlineData("{\"_class_name\":\"AutoencoderKLQwenImage\",\"input_channels\":4,\"in_channels\":3}")]
    [InlineData("{\"_class_name\":\"AutoencoderKL\",\"input_channels\":4}")]
    [InlineData("{\"_class_name\":\"AutoencoderKLQwenImage\"}")]
    public void InvalidVaeConfigIsRefused(string vae)
    {
        using TempDirectory package = new();
        package.Write("transformer/config.json", Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "false")));
        package.Write("vae/config.json", vae);

        Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
    }

    [Fact]
    public void LegacyProfileDerivesItsCapability()
    {
        using TempDirectory design = Package(null, LegacyProfile("generation_edit", "\"zero_masked\"", "false"));
        using TempDirectory layer = Package(null, LegacyProfile("layer_decompose", "\"learned\"", "true"));

        Assert.Equal(MingImageCapability.Design, MingImageConfigs.ReadDirectory(design.Path).Capability);
        Assert.Equal(MingImageCapability.DesignLayer, MingImageConfigs.ReadDirectory(layer.Path).Capability);
    }

    [Fact]
    public void LegacyProfileWithUnknownFieldIsRefused()
    {
        string legacy = LegacyProfile("generation_edit", "\"zero_masked\"", "false").Replace("}", ",\"extra\":1}");
        using TempDirectory package = Package(null, legacy);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("unsupported fields: extra", error.Message);
    }

    [Fact]
    public void LegacyProfileWithMissingFieldIsRefused()
    {
        string legacy = "{\"schema_version\":1,\"inference_profile\":\"generation_edit\"}";
        using TempDirectory package = Package(null, legacy);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("missing required fields", error.Message);
    }

    [Fact]
    public void LegacyProfileSchemaVersionMustBeAnIntegerOne()
    {
        string legacy = LegacyProfile("generation_edit", "\"zero_masked\"", "false").Replace("\"schema_version\":1", "\"schema_version\":1.0");
        using TempDirectory package = Package(null, legacy);

        Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
    }

    [Fact]
    public void LegacyProfileInconsistentWithItsOwnNameIsRefused()
    {
        using TempDirectory package = Package(null, LegacyProfile("layer_decompose", "\"zero_masked\"", "false"));

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("inconsistent", error.Message);
    }

    [Fact]
    public void LegacyProfileThatDisagreesWithComponentConfigsIsRefused()
    {
        using TempDirectory package = Package(
            Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "false")),
            LegacyProfile("layer_decompose", "\"learned\"", "true"));
        package.Write("vae/config.json", Json(("_class_name", "\"AutoencoderKLQwenImage\""), ("input_channels", "4")));

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("disagrees with transformer/config.json", error.Message);
    }

    [Fact]
    public void LegacyProfileThatAgreesWithComponentConfigsIsAccepted()
    {
        using TempDirectory package = Package(
            Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "false")),
            LegacyProfile("generation_edit", "\"zero_masked\"", "false"));
        package.Write("vae/config.json", Json(("_class_name", "\"AutoencoderKLQwenImage\""), ("input_channels", "4")));

        Assert.Equal(MingImageCapability.Design, MingImageConfigs.ReadDirectory(package.Path).Capability);
    }

    [Fact]
    public void DirectoryWithNeitherConfigIsRefused()
    {
        using TempDirectory package = new();

        Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void SinglePadTokenInADesignPackageIsRefused(bool capPad, bool xPad)
    {
        MingImageFact fact = new(@"C:\models\unknown.safetensors", 123, null, CapPad: capPad, XPad: xPad);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() =>
            MingImagePackageResolver.Decide(Single(fact, MingImageVariants.Design02)));
        Assert.Contains("cap_pad_token or x_pad_token", error.Message);
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void SinglePadTokenInADesignLayerPackageIsRefused(bool capPad, bool xPad)
    {
        MingImageFact fact = new(@"C:\models\unknown.safetensors", 123, null, CapPad: capPad, XPad: xPad);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() =>
            MingImagePackageResolver.Decide(Single(fact, MingImageVariants.DesignLayer02)));
        Assert.Contains("as a pair", error.Message);
    }

    [Fact]
    public void TextEncoderSlotHoldingAVaeIsRefused()
    {
        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignInt8ConvRot, pads: false), te: Plain(MingImageManifest.Vae))));
        Assert.Contains("is a VAE, not a text encoder", error.Message);
    }

    [Fact]
    public void VaeSlotHoldingATextEncoderIsRefused()
    {
        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(Single(
            Dit(MingImageManifest.Dit02DesignInt8ConvRot, pads: false), vae: Plain(MingImageManifest.TextEncoder02W4A8))));
        Assert.Contains("is a text encoder, not a VAE", error.Message);
    }

    [Fact]
    public void KnownEncoderWithAnUnidentifiedReleaseWarnsThatPairingIsNotVerified()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(new MingImageEvidence(@"C:\models\pkg", true,
            new MingImageConfigProfile(MingImageCapability.Design, "transformer/config.json", VaeValidated: true),
            new MingImageFact(@"C:\models\pkg\transformer", -1), null, Plain(MingImageManifest.TextEncoder02W4A8), null));

        Assert.Equal(MingImageRelease.Unidentified, package.Release);
        Assert.Contains(package.Warnings, warning => warning.Contains("pairing not verified", StringComparison.Ordinal));
    }

    [Fact]
    public void DirectoryVariantDeclaresTheReleaseWithoutIdentifyingIt()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(new MingImageEvidence(@"C:\models\pkg", true,
            new MingImageConfigProfile(MingImageCapability.Design, "transformer/config.json", VaeValidated: true),
            new MingImageFact(@"C:\models\pkg\transformer", -1), MingImageVariants.Design01, null, null));

        Assert.Equal(MingImageRelease.V0_1, package.Release);
        Assert.False(package.Transformer.Identified);
        Assert.Contains("not hashed", package.Evidence, StringComparison.Ordinal);
        Assert.Throws<NotSupportedException>(() => MingImagePackageResolver.RequireSupported(package, MingImageTask.TextToImage));
    }

    [Fact]
    public void DirectoryVariantOfTheOtherCapabilityIsRefused()
    {
        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImagePackageResolver.Decide(new MingImageEvidence(
            @"C:\models\pkg", true, new MingImageConfigProfile(MingImageCapability.Design, "transformer/config.json", VaeValidated: true),
            new MingImageFact(@"C:\models\pkg\transformer", -1), MingImageVariants.DesignLayer02, null, null)));
        Assert.Contains("is Design-Layer", error.Message);
    }

    [Fact]
    public void LegacyDirectoryVaeIsNotReportedAsValidated()
    {
        MingImagePackage package = MingImagePackageResolver.Decide(new MingImageEvidence(@"C:\models\pkg", true,
            new MingImageConfigProfile(MingImageCapability.Design, "inference_profile.json"),
            new MingImageFact(@"C:\models\pkg\transformer", -1), null, null, null));

        Assert.False(package.Vae!.Identified);
        Assert.Contains("not read", package.Vae.Evidence, StringComparison.Ordinal);
        Assert.Contains(package.Warnings, warning => warning.Contains("was not validated", StringComparison.Ordinal));
    }

    [Fact]
    public async Task DirectoryOnDiskResolvesItsConfigsAndPadTokensWithoutHashing()
    {
        using TempDirectory package = new();
        package.Write("transformer/config.json", Json(("alignment_padding_mode", "\"learned\""), ("multi_frame_output", "true")));
        package.Write("vae/config.json", Json(("_class_name", "\"AutoencoderKLQwenImage\""), ("input_channels", "4")));
        package.WriteHeader("transformer/model.safetensors", ["noise_refiner.0.x", "cap_pad_token", "x_pad_token"], null);

        MingImagePackage resolved = await MingImagePackageResolver.ResolveAsync(new MingImageRequest(package.Path));

        Assert.Equal(MingImageCapability.DesignLayer, resolved.Capability);
        Assert.Equal(MingImageRelease.Unidentified, resolved.Release);
        Assert.False(resolved.Transformer.Identified);
        Assert.True(resolved.Vae!.Identified);
    }

    [Fact]
    public async Task DirectoryOnDiskWithPadTokensButDesignConfigsIsRefused()
    {
        using TempDirectory package = new();
        package.Write("transformer/config.json", Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "false")));
        package.Write("vae/config.json", Json(("_class_name", "\"AutoencoderKLQwenImage\""), ("input_channels", "4")));
        package.WriteHeader("transformer/model.safetensors", ["noise_refiner.0.x", "cap_pad_token", "x_pad_token"], null);

        MingImagePackageException error = await Assert.ThrowsAsync<MingImagePackageException>(() =>
            MingImagePackageResolver.ResolveAsync(new MingImageRequest(package.Path)));
        Assert.Contains("cap_pad_token", error.Message);
    }

    [Fact]
    public async Task ShardedTransformerIsUnidentifiedAndNeverHashed()
    {
        using TempDirectory package = new();
        package.Write("transformer/config.json", Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "false")));
        package.Write("vae/config.json", Json(("_class_name", "\"AutoencoderKLQwenImage\""), ("input_channels", "4")));
        package.WriteSafetensors("transformer/shard-1.safetensors", "noise_refiner.0.x");
        package.WriteSafetensors("transformer/shard-2.safetensors", "context_refiner.0.x");

        MingImagePackage resolved = await MingImagePackageResolver.ResolveAsync(new MingImageRequest(package.Path));

        Assert.Equal(MingImageRelease.Unidentified, resolved.Release);
        Assert.False(resolved.Transformer.Identified);
        Assert.Null(resolved.Transformer.Sha256);
    }

    [Fact]
    public void IsMingImagePathReadsTheMingMetadataAndRejectsZImage()
    {
        using TempDirectory temp = new();
        string[] layout = ["noise_refiner.0.attention.qkv.weight", "context_refiner.0.attention.qkv.weight", "t_embedder.mlp.0.weight"];
        string ming = temp.WriteHeader("ming.safetensors", layout.Append("layers.0.attention.comfy_attention.config"),
            "{\"transformer\": {\"image_model\": \"ming_image\"}}");
        string zImage = temp.WriteHeader("zimage.safetensors", layout.Append("cap_pad_token"), null);

        Assert.True(MingImagePackageResolver.IsMingImagePath(ming));
        Assert.False(MingImagePackageResolver.IsMingImagePath(zImage));
    }

    [Theory]
    [InlineData("\"schema_version\":true")]
    [InlineData("\"schema_version\":\"1\"")]
    public void LegacySchemaVersionOfTheWrongKindIsRefusedByName(string field)
    {
        string legacy = LegacyProfile("generation_edit", "\"zero_masked\"", "false").Replace("\"schema_version\":1", field);
        using TempDirectory package = Package(null, legacy);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("schema_version must be an integer", error.Message);
    }

    [Fact]
    public void LegacyVaeChannelOfTheWrongKindIsRefusedByName()
    {
        string legacy = LegacyProfile("generation_edit", "\"zero_masked\"", "false").Replace("\"vae_input_channels\":4", "\"vae_input_channels\":\"4\"");
        using TempDirectory package = Package(null, legacy);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains("vae_input_channels must be an integer", error.Message);
    }

    [Theory]
    [InlineData("{\"_class_name\":\"AutoencoderKLQwenImage\",\"in_channels\":\"4\"}", "in_channels")]
    [InlineData("{\"_class_name\":\"AutoencoderKLQwenImage\",\"input_channels\":true}", "input_channels")]
    public void VaeChannelOfTheWrongKindIsRefusedByName(string vae, string field)
    {
        using TempDirectory package = new();
        package.Write("transformer/config.json", Json(("alignment_padding_mode", "\"zero_masked\""), ("multi_frame_output", "false")));
        package.Write("vae/config.json", vae);

        MingImagePackageException error = Assert.Throws<MingImagePackageException>(() => MingImageConfigs.ReadDirectory(package.Path));
        Assert.Contains($"{field} must be an integer", error.Message);
    }

    private static string Json(params (string Key, string Value)[] fields) =>
        "{" + string.Join(",", fields.Select(field => $"\"{field.Key}\":{field.Value}")) + "}";

    private static string LegacyProfile(string profile, string padding, string multiFrame) =>
        "{\"schema_version\":1,\"inference_profile\":\"" + profile + "\",\"alignment_padding_mode\":" + padding
        + ",\"multi_frame_output\":" + multiFrame + ",\"vae_input_channels\":4,\"vae_sample_mode\":\"argmax\"}";

    private static TempDirectory Package(string? transformer = null, string? legacy = null)
    {
        TempDirectory package = new();
        if (transformer is not null)
        {
            package.Write("transformer/config.json", transformer);
            package.Write("vae/config.json", Json(("_class_name", "\"AutoencoderKLQwenImage\""), ("input_channels", "4")));
        }
        if (legacy is not null)
        {
            package.Write("inference_profile.json", legacy);
        }
        return package;
    }

    /// <summary>A scratch directory deleted on dispose.</summary>
    private sealed class TempDirectory : IDisposable
    {
        public TempDirectory()
        {
            Path = System.IO.Path.Combine(System.IO.Path.GetTempPath(), "ming-test-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path);
        }

        public string Path { get; }

        /// <summary>Writes a text file and returns its full path.</summary>
        public string Write(string relative, string contents)
        {
            string full = System.IO.Path.Combine(Path, relative);
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(full)!);
            File.WriteAllText(full, contents);
            return full;
        }

        /// <summary>A header-only safetensors file with the named tensors (no data), so the probe reads real names.</summary>
        public string WriteSafetensors(string name, params string[] tensors) => WriteHeader(name, tensors, null);

        /// <summary>A header-only safetensors file with optional <c>config</c> metadata. Each tensor gets its own 4-byte slot, since the
        /// strict reader rejects overlapping offsets.</summary>
        public string WriteHeader(string relative, IEnumerable<string> tensors, string? configMetadata)
        {
            StringBuilder header = new("{");
            int count = 0;
            foreach (string tensor in tensors)
            {
                header.Append($"\"{tensor}\":{{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[{count * 4},{count * 4 + 4}]}},");
                count++;
            }
            string metadata = configMetadata is null ? "{}" : "{\"config\":" + System.Text.Json.JsonSerializer.Serialize(configMetadata) + "}";
            header.Append("\"__metadata__\":" + metadata + "}");
            byte[] json = Encoding.UTF8.GetBytes(header.ToString());
            string file = System.IO.Path.Combine(Path, relative);
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(file)!);
            using FileStream stream = File.Create(file);
            using BinaryWriter writer = new(stream);
            writer.Write((long)json.Length);
            writer.Write(json);
            writer.Write(new byte[count * 4]);
            return file;
        }

        public void Dispose()
        {
            try
            {
                Directory.Delete(Path, recursive: true);
            }
            catch (IOException)
            {
                // Best effort: a scratch directory the OS still holds is left for the temp cleaner.
            }
        }
    }
}
