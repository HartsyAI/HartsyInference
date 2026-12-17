using System.Text.Json;
using HartsyInference.API.Endpoints;
using Xunit;

namespace HartsyInference.API.Tests;

/// <summary>The stage bundle travels as base64 under one name in both directions: out in the complete event, back in the request's <c>resumeFrom</c>.</summary>
public sealed class MusicStageBundleDtoTests
{
    [Fact]
    public void TheCompleteEventCarriesTheBundleAsBase64UnderStageBundle()
    {
        NativeMusicCompleteEvent complete = new() { Data = [1], Format = "wav", StageBundle = [1, 2, 3, 250] };

        string json = JsonSerializer.Serialize(complete, new JsonSerializerOptions(JsonSerializerDefaults.Web));

        using JsonDocument document = JsonDocument.Parse(json);
        Assert.Equal(Convert.ToBase64String([1, 2, 3, 250]), document.RootElement.GetProperty("stageBundle").GetString());
    }
}
