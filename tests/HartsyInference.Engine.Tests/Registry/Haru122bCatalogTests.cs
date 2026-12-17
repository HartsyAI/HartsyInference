using HartsyInference.Audio.Cache;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Audio;
using HartsyInference.Engine.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>Haru-122B's registration: its id, its two pinned releases, the files and hashes the loader and the catalog agree on, and the refusal
/// of a backend that cannot serve packed NVFP4 experts, which names what the model needs.</summary>
public sealed class Haru122bCatalogTests
{
    [Theory]
    [InlineData("haru-122b")]
    [InlineData("HARU-122B")]
    public void TheDescriptorIsRegisteredUnderItsId(string id) => Assert.Same(Haru122bModel.Descriptor, TtsCatalog.Resolve(id));

    [Fact]
    public void ItIsAFullDuplexModel_AndTheFourBillionModelKeepsItsOwnDescriptor()
    {
        Assert.True(Haru122bModel.Descriptor.IsDuplex);
        Assert.NotSame(HaruModel.Descriptor, Haru122bModel.Descriptor);
    }

    [Theory]
    [InlineData("", 160, "")]
    [InlineData("haru-122b", 160, "")]
    [InlineData("160e", 160, "")]
    [InlineData("192E", 192, "192e")]
    public void TheVariantPicksTheReleaseAndTheCacheTag(string variant, int experts, string tag)
    {
        Assert.Equal(experts, Haru122bModel.Parse(variant).Experts);
        Assert.Equal(tag, Haru122bModel.Descriptor.ResolveCacheTag!(variant));
        Assert.Equal(Haru122bModel.Repo, Haru122bModel.Descriptor.ResolveRepo(variant));
    }

    [Fact]
    public void AnUnknownReleaseIsRefusedByName() =>
        Assert.Contains("q8", Assert.Throws<ArgumentException>(() => Haru122bModel.Parse("q8")).Message);

    [Theory]
    [InlineData("160e")]
    [InlineData("192e")]
    public async Task TheFilesAreHashedAndTheFirstShardComesLast(string variant)
    {
        IReadOnlyList<AudioModelFile> files = await Haru122bModel.Descriptor.ResolveFiles!(variant, CancellationToken.None);
        Assert.Equal(5, files.Count);   // the tokenizer is the GGUF's own
        Assert.All(files, static f => Assert.Equal(64, f.Sha256!.Length));
        Assert.EndsWith($"{variant}-00001-of-00002.gguf", files[^1].Name, StringComparison.Ordinal);
        Assert.Contains(files, f => f.Name == "codec.safetensors");
        Assert.Contains(files, f => f.Name == $"{variant}/Haru-122B-A10B-Preview-NVFP4-audio.safetensors");
    }

    [Fact]
    public async Task TheCatalogEntryCarriesTheSameFilesHashesAndRevisionAsTheLoader()
    {
        CatalogEntry entry = ModelCatalog.All.Single(static e => e.Id == "haru-122b");
        Dictionary<string, string?> catalog = entry.Assets.ToDictionary(static a => a.RepoPath, static a => a.Sha256);
        IReadOnlyList<AudioModelFile> files = await Haru122bModel.Descriptor.ResolveFiles!("160e", CancellationToken.None);
        Assert.Equal(files.Count, catalog.Count);
        foreach (AudioModelFile file in files)
        {
            Assert.Equal(file.Sha256, catalog[file.Name]);
        }
        Assert.All(entry.Assets, static a => Assert.Equal(Haru122bModel.Revision, a.Revision));
    }

    [Fact]
    public void TheRoutedExpertsAreThirtyEightGibOfTheOneSixtyExpertFile()
    {
        long experts = Haru122bModel.ExpertBytes(Haru122bModel.Parse("160e"));
        // 48 layers x 160 experts x 3 projections x (1024 x 3072 values / 64 per block) blocks x 36 bytes.
        Assert.Equal(48L * 160 * 3 * (1024L * 3072 / 64) * 36, experts);
        Assert.InRange(experts / (double)(1L << 30), 37.9, 38.1);
        Assert.True(experts < Haru122bModel.Parse("160e").GgufBytes);
    }

    [Fact]
    public async Task ABackendWithoutPackedNvfp4IsRefusedBeforeAnyDownload_NamingTheMemoryTheModelNeeds()
    {
        using CpuBackend cpu = new();
        TtsLoadContext context = new() { Backend = cpu };

        NotSupportedException error = await Assert.ThrowsAsync<NotSupportedException>(() => Haru122bModel.Descriptor.LoadAsync(context, "", CancellationToken.None));

        Assert.Contains("NVFP4", error.Message, StringComparison.Ordinal);
        Assert.Contains("CUDA", error.Message, StringComparison.Ordinal);
        Assert.Contains("F32", error.Message, StringComparison.Ordinal);
        Assert.Contains("GiB of host memory", error.Message, StringComparison.Ordinal);
        Assert.Contains(cpu.Capabilities.Name, error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("160e")]
    [InlineData("192e")]
    public void ADeviceTooSmallForTheDensePartIsRefusedWithTheRequirement_AndALargeOneIsNot(string variant)
    {
        Haru122bModel.Release release = Haru122bModel.Parse(variant);

        NotSupportedException error = Assert.Throws<NotSupportedException>(() => Haru122bModel.CheckDeviceMemory(release, 12L << 30, "the 3060"));

        Assert.Contains("12 GiB in total", error.Message, StringComparison.Ordinal);
        Assert.Contains("the minimum is", error.Message, StringComparison.Ordinal);
        Assert.Contains("dense weights", error.Message, StringComparison.Ordinal);
        Haru122bModel.CheckDeviceMemory(release, 24L << 30, "the 4090");
        Assert.InRange(Haru122bModel.MinimumDeviceBytes(release) / (double)(1L << 30), 12.0, 24.0);
    }
}
