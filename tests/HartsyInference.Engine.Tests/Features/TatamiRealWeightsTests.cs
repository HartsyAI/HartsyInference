using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Tests;

public sealed class TatamiRealWeightsFactAttribute : FactAttribute
{
    public TatamiRealWeightsFactAttribute()
    {
        if (!File.Exists(Environment.GetEnvironmentVariable("TATAMI_INPUT")) || string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("TATAMI_OUT")))
            Skip = "Set TATAMI_INPUT and TATAMI_OUT for the CUDA material test.";
    }
}

public sealed class TatamiRealWeightsTests
{
    [TatamiRealWeightsFact]
    [Trait("Category", "GpuIntegration")]
    public async Task SelectedMapsFromOneTexture()
    {
        ImageData image = ImageDataCodec.Decode(await File.ReadAllBytesAsync(Environment.GetEnvironmentVariable("TATAMI_INPUT")!));
        string folder = Directory.CreateDirectory(Environment.GetEnvironmentVariable("TATAMI_OUT")!).FullName;
        MaterialRequest request = new() { Texture = image };
        if (Environment.GetEnvironmentVariable("TATAMI_MAPS") is { Length: > 0 } selection)
            request = request with { Maps = selection.Split(',') };
        using InferenceEngine engine = new("cuda");
        IReadOnlyList<MaterialMap> maps = await engine.Images.GenerateMaterialAsync(request);
        Assert.Equal(request.Maps, maps.Select(map => map.Name));
        foreach (MaterialMap map in maps)
        {
            Assert.Equal(map.Name == "height" ? 16 : 8, map.BitsPerChannel);
            Assert.Equal(map.BitsPerChannel, map.Png[24]);
            await File.WriteAllBytesAsync(Path.Combine(folder, map.Name + ".png"), map.Png);
        }
    }
}
