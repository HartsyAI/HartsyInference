using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Planning;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Duo;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>The Duo recipe reading a <c>DuoRepack quantize</c> output in <c>realization/merged</c> on the CPU with the synthetic release (ConvRot
/// group 4, which the tiny widths take): it runs on the AdaLN tables, stays near the BF16 merge it was made from, and is refused when it is not
/// this release's LoRA, not int8 or has no tables. The codecs are fakes and nothing here uses released weights.</summary>
public sealed class DuoQuantizedRepackTests(ITestOutputHelper output) : IDisposable
{
    private const int Group = 4;
    private readonly DuoReleaseFixture _release = new();
    private readonly CpuBackend _backend = new();

    private string Bf16Merge => Path.Combine(_release.Root, "merged-bf16");

    public void Dispose()
    {
        _release.Dispose();
        _backend.Dispose();
    }

    /// <summary>Bounds written before the first run: the soundtrack (the fake codec's window means) within 5e-2 of the BF16 merge's and frames
    /// within 8 levels, and not identical to it, which would mean the int8 rows never reached the forward.</summary>
    [Fact]
    public async Task AQuantizedRepackRunsOnTheTablesAndStaysNearTheBf16MergeItWasMadeFrom()
    {
        VideoRequest request = Request();
        VideoEffectiveSettings settings = (await Plan(request)).EffectiveSettings;
        _release.WriteMerged(dropAdaln: true);
        _release.WriteTables(new DuoRecipe().StageTimes);
        VideoGenerationResult expected;
        using (DuoRecipePipeline merged = Build())
        {
            expected = merged.Generate(request, settings, null, default);
        }

        Quantize();
        Assert.True(DuoAssets.Resolve(_release.Release, null).Quantized);
        using DuoRecipePipeline pipeline = Build();
        VideoGenerationResult result = pipeline.Generate(request, settings, null, default);

        // A backend without an int8 path holds the block linears widened to BF16; every other weight is as the merge stored it.
        Assert.All(pipeline.Transformer.EnumerateWeights().Where(w => w.Shape.Rank == 2), w => Assert.NotEqual(DType.I8, w.DType));
        float audio = expected.Audio!.Channels.Zip(result.Audio!.Channels, (a, b) => a.Zip(b, (x, y) => MathF.Abs(x - y)).Max()).Max();
        int pixels = expected.Frames.SelectMany(f => f.Rgb).Zip(result.Frames.SelectMany(f => f.Rgb), (a, b) => Math.Abs(a - b)).Max();
        output.WriteLine($"int8 ConvRot (group {Group}) against the BF16 merge, tiny config: soundtrack max |diff| {audio:E3}, frame max byte diff {pixels}.");
        Assert.Equal(expected.Frames.Count, result.Frames.Count);
        Assert.InRange(audio, 1e-7f, 5e-2f);
        Assert.InRange(pixels, 0, 8);
    }

    [Fact]
    public void AQuantizedRepackOfAnotherLoraOrFormatIsRefusedAndOneWithoutTablesCannotLoad()
    {
        _release.WriteMerged(dropAdaln: true);
        Quantize();
        string manifestPath = Path.Combine(_release.Merged, DuoRepackManifest.FileName);
        string manifest = File.ReadAllText(manifestPath);
        Assert.Contains("DuoRepack tables --stage causal", Assert.Throws<NotSupportedException>(() => Build()).Message, StringComparison.Ordinal);

        string Refusal() => Assert.Throws<NotSupportedException>(() => DuoAssets.Resolve(_release.Release, null)).Message;
        void Edited(string from, string to) => File.WriteAllText(manifestPath, manifest.Replace(from, to, StringComparison.Ordinal));
        Edited(DuoRepackManifest.LoraDataSha256(_release.Dcp), new string('0', 64));
        Assert.Contains("Merge this release's own LoRA", Refusal(), StringComparison.Ordinal);
        Edited("\"int8_tensorwise\"", "\"nvfp4\"");
        Assert.Contains("this recipe reads int8_tensorwise", Refusal(), StringComparison.Ordinal);
        Edited("\"models.student.\"", "\"models.generator.\"");
        Assert.Contains("Merge again without --alpha", Refusal(), StringComparison.Ordinal);
        Edited("DuoRepack quantize", "DuoRepack lora");
        Assert.Contains("not 'DuoRepack merge' or 'DuoRepack quantize'", Refusal(), StringComparison.Ordinal);
        File.WriteAllText(manifestPath, manifest);
        Assert.True(DuoAssets.Resolve(_release.Release, null).Quantized);
    }

    /// <summary>A BF16 merge whose manifest is edited to claim the quantize tool loads as BF16 weights, which the recipe refuses by name.</summary>
    [Fact]
    public void AManifestThatClaimsInt8OverBf16ShardsIsRefusedAtLoad()
    {
        _release.WriteMerged(dropAdaln: true);
        _release.WriteTables(new DuoRecipe().StageTimes);
        string manifestPath = Path.Combine(_release.Merged, DuoRepackManifest.FileName);
        File.WriteAllText(manifestPath, File.ReadAllText(manifestPath).Replace("\"tool\": \"DuoRepack merge\"",
            "\"quant\": \"int8_tensorwise\", \"tool\": \"DuoRepack quantize\"", StringComparison.Ordinal));

        InvalidDataException error = Assert.Throws<InvalidDataException>(() => Build());
        Assert.Contains("int8_tensorwise row scale", error.Message, StringComparison.Ordinal);
    }

    /// <summary>An int8 repack whose manifest is edited to claim a BF16 merge passes the folder checks and is refused when its int8 weights load.</summary>
    [Fact]
    public void AManifestThatClaimsABf16MergeOverInt8ShardsIsRefusedAtLoad()
    {
        _release.WriteMerged(dropAdaln: true);
        _release.WriteTables(new DuoRecipe().StageTimes);
        Quantize();
        string manifestPath = Path.Combine(_release.Merged, DuoRepackManifest.FileName);
        File.WriteAllText(manifestPath, File.ReadAllText(manifestPath).Replace("DuoRepack quantize", "DuoRepack merge", StringComparison.Ordinal));
        Assert.False(DuoAssets.Resolve(_release.Release, null).Quantized);

        InvalidDataException error = Assert.Throws<InvalidDataException>(() => Build());
        Assert.Contains("does not name 'DuoRepack quantize'", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Moves the BF16 merge out of the release and writes its int8 repack to <c>realization/merged</c>, as <c>DuoRepack quantize</c> does.</summary>
    private void Quantize()
    {
        Directory.Move(_release.Merged, Bf16Merge);
        DuoQuantizeOptions options = new() { GroupSize = Group };
        IReadOnlyList<string> written = DuoQuantizer.QuantizeMerged(Bf16Merge, _release.Merged, options);
        DuoRepackManifest.WriteQuantized(_release.Merged, written, Bf16Merge, options, new Dictionary<string, string>());
    }

    private DuoRecipePipeline Build() => new DuoRecipe().Build(
        new RecipeContext { CheckpointPath = _release.Release, Backend = _backend }, (_, _) => DuoReleaseFixture.Codecs());

    private VideoRequest Request() => new()
    {
        Prompt = "", Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size, Frames = DuoReleaseFixture.Frames,
        Steps = DuoReleaseFixture.Steps, Seed = 1, Extra = new Dictionary<string, object> { [DuoRecipePipeline.RunFolderKey] = _release.RunFolder },
    };

    private static Task<VideoPlan> Plan(VideoRequest request)
    {
        DuoRecipe recipe = new();
        ModelSpec spec = new() { Requested = "duo-v1-causal", Modality = Modality.Video };
        return VideoProfileResolver.ResolveAsync(spec, request, VideoRecipeDeclaration.For(recipe, "duo-v1-causal", null, recipe.Supports), default);
    }
}
