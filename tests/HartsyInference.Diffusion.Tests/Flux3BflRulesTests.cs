using System.Security.Cryptography;
using System.Text.Json;
using HartsyInference.Diffusion.Schedulers;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Image;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The rules around the FLUX.3 transformer against what Black Forest Labs' own code does with them: the schedule,
/// reference-image sizing and pixels, and box tables. <c>flux3_bfl_rules.json</c> is written by
/// <c>tests/python-reference/dump_flux3_bfl_reference.py</c> from <c>black-forest-labs/flux-3-image-klein</c>.</summary>
public sealed class Flux3BflRulesTests
{
    private static readonly JsonElement Rules = JsonDocument.Parse(File.ReadAllText(
        Path.Combine(AppContext.BaseDirectory, "Fixtures", "Flux3", "flux3_bfl_rules.json"))).RootElement;

    [Fact]
    public void Schedule_MatchesBothPublishedShifts()
    {
        foreach (JsonElement schedule in Rules.GetProperty("schedules").EnumerateArray())
        {
            FlowMatchEulerDiscreteScheduler scheduler = new FlowMatchEulerDiscreteScheduler(schedule.GetProperty("alpha").GetSingle());
            scheduler.SetTimesteps(schedule.GetProperty("steps").GetInt32());
            float[] expected = [.. schedule.GetProperty("sigmas").EnumerateArray().Select(sigma => sigma.GetSingle())];
            float[] actual = [.. scheduler.Sigmas()];
            Assert.Equal(expected.Length, actual.Length);
            for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], actual[i], 1e-6f);
        }
    }

    [Fact]
    public void Canvas_MatchesReferenceCanvas()
    {
        foreach (JsonElement row in Rules.GetProperty("canvases").EnumerateArray())
        {
            (int width, int height) = Size(row, "size");
            Assert.Equal((Size(row, "fit"), Size(row, "canvas")), Flux3References.Canvas(width, height));
        }
    }

    [Fact]
    public void PreparedReferences_AreByteEqualToBfl()
    {
        foreach (JsonElement row in Rules.GetProperty("pixels").EnumerateArray())
        {
            (int width, int height) = Size(row, "size");
            ImageData source = Synthetic(width, height);
            bool single = row.GetProperty("kind").GetString() == "single";
            Flux3References.Prepared prepared = Flux3References.Prepare(single ? [source] : [source, source]);
            ImageData image = prepared.Images[0];
            Assert.Equal(Size(row, "prepared"), (image.Width, image.Height));
            Assert.Equal(row.GetProperty("sha256").GetString(), Convert.ToHexStringLower(SHA256.HashData(image.Rgb)));
            JsonElement inset = row.GetProperty("inset");
            (int X, int Y, int Width, int Height)? expected = inset.ValueKind == JsonValueKind.Null ? null
                : (inset[0].GetInt32(), inset[1].GetInt32(), inset[2].GetInt32() - inset[0].GetInt32(), inset[3].GetInt32() - inset[1].GetInt32());
            Assert.Equal(expected, prepared.Inset);
        }
    }

    [Fact]
    public void WrittenTable_IsFoundExactlyWhereBflFindsOne()
    {
        foreach (JsonElement row in Rules.GetProperty("tables").EnumerateArray())
        {
            string prompt = row.GetProperty("prompt").GetString()!;
            string? expected = row.GetProperty("caption").GetString();
            Assert.Equal(expected is not null, LayoutPromptBuilder.TrySplitWrittenTable(prompt, out string caption, out string table));
            Assert.Equal(expected ?? prompt, caption);
            // The model reads the table as typed, so the prompt that reaches the encoder is the one given.
            Assert.Equal(prompt, LayoutPromptBuilder.Build(prompt));
            if (expected is not null) Assert.Equal(prompt[(expected.Length + 1)..], table);
        }
    }

    [Fact]
    public void WrittenTable_AcceptsBflsOwnRows_AndRefusesRegionTagsBesideIt()
    {
        string rows = Rules.GetProperty("boxes").GetProperty("rows").GetString()!;
        (string prompt, string? table) = LayoutPromptBuilder.Split($"move the dog {rows}");
        Assert.Equal("move the dog", prompt);
        Assert.Equal(rows, table);
        Assert.Throws<ArgumentException>(() => LayoutPromptBuilder.Split($"a cat <region:0.1,0.2,0.3,0.4> a ball {rows}"));
    }

    /// <summary>Through <see cref="IArchitectureRecipe.OutputSizeFrom"/> and the canvas rule: what the caller gets back, and the
    /// size the model runs at.</summary>
    [Fact]
    public void EditOutput_TakesTheFirstReferencesSize_UntilTheRequestNamesOne()
    {
        ImageData photo = Synthetic(1000, 700);
        ImageRequest one = new ImageRequest { Prompt = "make it blue", ReferenceImages = [photo] };
        ImageRequest two = one with { ReferenceImages = [photo, photo] };
        ImageRequest denoised = one with { Img2Img = new Img2Img { InitImage = photo, Mode = Img2ImgMode.Denoise } };
        ImageRequest reference = one with { Img2Img = new Img2Img { InitImage = photo, Mode = Img2ImgMode.Reference } };
        IArchitectureRecipe recipe = new Flux3Recipe();

        Assert.Equal((1000, 700), recipe.OutputSizeFrom(one));
        Assert.Equal((992, 688), recipe.OutputSizeFrom(two));
        Assert.Equal((992, 688), recipe.OutputSizeFrom(reference));
        Assert.Null(recipe.OutputSizeFrom(denoised));
        Assert.Null(recipe.OutputSizeFrom(new ImageRequest { Prompt = "a cat" }));

        // The service fills each unnamed side from that size, then from the family's.
        Assert.Equal((1000, 700), Filled(one));
        Assert.Equal((640, 700), Filled(one with { Width = 640 }));
        Assert.Equal((640, 480), Filled(one with { Width = 640, Height = 480 }));
        Assert.Equal((1024, 1024), Filled(denoised));

        Assert.Equal((1008, 704, (4, 2, 1000, 700)), CanvasOf(one, 1000, 700));
        Assert.Equal((640, 480, null), CanvasOf(one, 640, 490));
        Assert.Equal((992, 688, null), CanvasOf(two, 992, 688));
        Assert.Equal((992, 688, null), CanvasOf(denoised, 1000, 700));

        (int?, int?) Filled(ImageRequest request)
        {
            ImageRequest resolved = recipe.Defaults.Apply(request, recipe.OutputSizeFrom(request));
            return (resolved.Width, resolved.Height);
        }

        static (int, int, (int, int, int, int)?) CanvasOf(ImageRequest request, int width, int height) =>
            Flux3References.Prepare(Flux3References.Collect(request)).Canvas(request, width, height);
    }

    private static (int Width, int Height) Size(JsonElement row, string name)
    {
        JsonElement size = row.GetProperty(name);
        return (size[0].GetInt32(), size[1].GetInt32());
    }

    private static ImageData Synthetic(int width, int height)
    {
        byte[] rgb = new byte[width * height * 3];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int i = (y * width + x) * 3;
                rgb[i] = unchecked((byte)(7 * x + 13 * y));
                rgb[i + 1] = unchecked((byte)(x * y));
                rgb[i + 2] = unchecked((byte)(x ^ y));
            }
        }
        return new ImageData { Rgb = rgb, Width = width, Height = height };
    }
}
