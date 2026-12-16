using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Engine.Tests;

/// <summary>The Ming-Image VAE. The pinned file resolves from the models root beside the other VAEs, and a caller's --vae is accepted
/// only when it is the pinned build: same size and SHA-256. Every file here is synthetic; the pinned size and hash are swapped in through
/// the <c>pinned</c> seam of <see cref="MingImageRecipe.PinnedVaeOverride"/>, so the real 253 MB file is never read. The models root is a
/// temp folder, set through the knob store and cleared after each test (the override is process-global).</summary>
[Collection("ModelsRootKnob")]
public sealed class MingImageVaeOverrideTests : IDisposable
{
    private readonly string _root = Path.Combine(Path.GetTempPath(), "hartsy-ming-vae-tests-" + Path.GetRandomFileName());

    public MingImageVaeOverrideTests()
    {
        // Load the settings file first: its first load would overwrite the override set below.
        _ = EngineKnobs.ModelsRoot.Value;
        Directory.CreateDirectory(_root);
        KnobStore.Set(EngineKnobs.ModelsRoot, _root);
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        if (Directory.Exists(_root))
            Directory.Delete(_root, recursive: true);
    }

    private string Write(string relative, byte[] bytes)
    {
        string path = Path.Combine(_root, relative);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        File.WriteAllBytes(path, bytes);
        return path;
    }

    /// <summary>The pinned VAE row with the size and hash of <paramref name="bytes"/>: the synthetic file stands in for the real one.</summary>
    private static MingImageFile PinnedTo(byte[] bytes) => MingImageManifest.Vae with
    {
        Bytes = bytes.Length,
        Sha256 = Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant(),
    };

    [Fact]
    public void PinnedVae_ResolvesFromTheModelsRootBesideTheOtherVaes()
    {
        // The local layout: the file flat in VAE/, the way the other VAEs sit, not in the Ming-Image subfolder of the canonical name.
        string flat = Write(Path.Combine("VAE", MingImageManifest.Vae.FileName), new byte[] { 1, 2, 3 });

        Assert.Equal(flat, ModelDownloader.TargetPath(SideModels.MingImageVae));
    }

    /// <summary>The Linux layout that failed on the GPU box: the store holds VAE/ (the other VAEs) and the Ming VAE flat in vae/. The
    /// case-insensitive lookup keeps VAE/ and never reached vae/. Runs only where folders can differ in case.</summary>
    [CaseSensitiveFact]
    public void PinnedVae_FindsTheFlatFileInALowercaseFolderBesideAnUppercaseOne()
    {
        Write(Path.Combine("VAE", "QwenImage", "qwen_image_vae.safetensors"), new byte[] { 9 });
        string lower = Write(Path.Combine("vae", MingImageManifest.Vae.FileName), new byte[] { 1, 2, 3 });

        Assert.Equal(Path.GetFullPath(lower), Path.GetFullPath(ModelDownloader.TargetPath(SideModels.MingImageVae)));
    }

    [Fact]
    public void PinnedVae_CanonicalSubfolderWinsWhenBothSpellingsExist()
    {
        string canonical = Write(Path.Combine("VAE", "Ming-Image", MingImageManifest.Vae.FileName), new byte[] { 1 });
        Write(Path.Combine("VAE", MingImageManifest.Vae.FileName), new byte[] { 2 });

        Assert.Equal(Path.GetFullPath(canonical), Path.GetFullPath(ModelDownloader.TargetPath(SideModels.MingImageVae)));
    }

    [Fact]
    public void PinnedVae_AbsentEverywhere_TargetsTheCanonicalFolderForTheDownload()
    {
        string expected = Path.Combine(_root, "VAE", "Ming-Image", MingImageManifest.Vae.FileName);

        Assert.Equal(Path.GetFullPath(expected), Path.GetFullPath(ModelDownloader.TargetPath(SideModels.MingImageVae)));
    }

    [Fact]
    public void Override_AcceptsAFileWithThePinnedSizeAndHash()
    {
        byte[] bytes = "synthetic ming vae"u8.ToArray();
        string path = Write("vae-override.safetensors", bytes);

        Assert.Equal(path, MingImageRecipe.PinnedVaeOverride(path, PinnedTo(bytes), CancellationToken.None));
    }

    [Fact]
    public void Override_AcceptsANameUnderTheVaeFolder()
    {
        byte[] bytes = "synthetic ming vae"u8.ToArray();
        string path = Write(Path.Combine("VAE", "ming_image_vae_bf16.safetensors"), bytes);

        Assert.Equal(path, MingImageRecipe.PinnedVaeOverride("ming_image_vae_bf16.safetensors", PinnedTo(bytes), CancellationToken.None));
    }

    [Fact]
    public void Override_WithTheSameSizeAndAnotherHash_IsRefusedByName()
    {
        byte[] pinnedBytes = "pinned vae 01"u8.ToArray();
        byte[] otherBytes = "other vae  02"u8.ToArray();
        Assert.Equal(pinnedBytes.Length, otherBytes.Length);
        string path = Write("wrong_vae_bf16.safetensors", otherBytes);

        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            MingImageRecipe.PinnedVaeOverride(path, PinnedTo(pinnedBytes), CancellationToken.None));

        Assert.Contains("(Components.Vae)", error.Message);
        Assert.Contains("wrong_vae_bf16.safetensors", error.Message);
        Assert.Contains("SHA-256", error.Message);
    }

    [Fact]
    public void Override_OfAnotherSize_IsRefusedByNameBeforeAnyHashIsRead()
    {
        byte[] pinnedBytes = "pinned vae"u8.ToArray();
        string path = Write("short_vae.safetensors", "short"u8.ToArray());

        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            MingImageRecipe.PinnedVaeOverride(path, PinnedTo(pinnedBytes), CancellationToken.None));

        Assert.Contains("(Components.Vae)", error.Message);
        Assert.Contains("short_vae.safetensors", error.Message);
        Assert.Contains("bytes", error.Message);
    }

    [Fact]
    public void Override_NotFound_IsRefusedByName()
    {
        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            MingImageRecipe.PinnedVaeOverride("missing_vae.safetensors", MingImageManifest.Vae, CancellationToken.None));

        Assert.Contains("(Components.Vae)", error.Message);
        Assert.Contains("missing_vae.safetensors", error.Message);
    }

    [Fact]
    public void Request_WithAMismatchedVae_IsRefusedBeforeAnythingIsFetched()
    {
        string wrong = Write("wrong_vae.safetensors", "not the pinned vae"u8.ToArray());
        ImageRequest request = new() { Prompt = "p", Components = new ComponentOverrides { Vae = wrong } };

        // The pinned file is the real 253 MB build, so this synthetic file is refused on its size alone.
        NotSupportedException error = Assert.Throws<NotSupportedException>(() => MingImageRecipe.RefuseUnsupported(request));

        Assert.Contains("(Components.Vae)", error.Message);
        Assert.Contains("wrong_vae.safetensors", error.Message);
    }

    [Fact]
    public void Request_WithThePinnedVae_ReturnsItsPathSoThePipelineDoesNotCheckItAgain()
    {
        byte[] bytes = "synthetic ming vae in a request"u8.ToArray();
        string path = Write("request_vae.safetensors", bytes);
        ImageRequest request = new() { Prompt = "p", Components = new ComponentOverrides { Vae = path } };

        Assert.Equal(path, MingImageRecipe.RefuseUnsupported(request, PinnedTo(bytes)));
        Assert.Null(MingImageRecipe.RefuseUnsupported(new ImageRequest { Prompt = "p" }));
    }

    [Fact]
    public void Request_VaeHash_HonoursTheCallersCancellation()
    {
        byte[] bytes = "synthetic ming vae, cancelled"u8.ToArray();
        string path = Write("cancelled_vae.safetensors", bytes);
        ImageRequest request = new() { Prompt = "p", Components = new ComponentOverrides { Vae = path } };

        Assert.ThrowsAny<OperationCanceledException>(() =>
            MingImageRecipe.RefuseUnsupported(request, PinnedTo(bytes), new CancellationToken(canceled: true)));
        Assert.Equal(0, VideoCheckpointHashCache.ComputeCountFor(path));
    }

    [Fact]
    public void Pipeline_RefusesAMismatchedVaeBeforeTheTextEncoderIsFetched()
    {
        const string missingDit = @"Z:\does-not-exist\ming_image_0.2_design_int8_convrot.safetensors";
        string wrong = Write("wrong_vae_pipeline.safetensors", "not the pinned vae"u8.ToArray());
        using IDisposable knobs = KnobProfile.Create("ming-vae-order").With(EngineKnobs.SideModelAutofetch, false).Push();
        using IBackend cpu = new CpuBackend();
        using MingImageRecipePipeline pipeline = new(missingDit, null, textEncoderOverride: null, cpu, cpu, [cpu], wrong);
        ImageRequest request = new() { Prompt = "a red apple" };
        ImageEffectiveSettings settings = new() { Width = 2048, Height = 2048, Steps = 12, CfgScale = 1.0f };

        // The wrong VAE comes only through the constructor, so the request's own refusals pass. The models root is empty and downloads are
        // off, so a VAE check that came after the Ling fetch would fail on the missing encoder instead.
        NotSupportedException error = Assert.Throws<NotSupportedException>(() =>
            pipeline.Generate(request, settings, progress: null, CancellationToken.None));

        Assert.Contains("(Components.Vae)", error.Message);
    }
}
