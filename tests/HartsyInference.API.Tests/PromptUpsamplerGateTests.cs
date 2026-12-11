using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Features;
using HartsyInference.Engine.Requests;
using Microsoft.AspNetCore.Http;

namespace HartsyInference.API.Tests;

/// <summary>The prompt upsampler folder of an image request over HTTP: the family's own by name, or a folder under the models root.</summary>
[Collection("ModelsRootKnob")]
public sealed class PromptUpsamplerGateTests : IDisposable
{
    private readonly string _base = Path.Combine(Path.GetTempPath(), $"upsampler-gate-{Guid.NewGuid():N}");

    public PromptUpsamplerGateTests()
    {
        Directory.CreateDirectory(Path.Combine(_base, "models", "LLM", "pup"));
        Directory.CreateDirectory(Path.Combine(_base, "outside"));
        KnobStore.Set(EngineKnobs.ModelsRoot, Path.Combine(_base, "models"));
    }

    public void Dispose()
    {
        KnobStore.Clear(EngineKnobs.ModelsRoot);
        Directory.Delete(_base, recursive: true);
    }

    [Fact]
    public void AFolderUnderTheModelsRoot_BecomesItsFullPath_AndTheRestOfTheRequestStays()
    {
        NativeImageRequest request = Request("LLM/pup");
        Assert.Null(PromptUpsamplerGate.Confine(request));
        Assert.Equal(Path.GetFullPath(Path.Combine(_base, "models", "LLM", "pup")), request.Request.Extra[RequestExtras.PromptUpsampler]);
        Assert.Equal("kept", request.Request.Extra["other"]);
        Assert.Equal("a cat", request.Request.Prompt);
    }

    [Theory]
    [InlineData("default")]
    [InlineData(" Default ")]
    [InlineData("")]
    public void TheFamilysOwn_OrNone_PassesUnchanged(string value)
    {
        NativeImageRequest request = Request(value);
        Assert.Null(PromptUpsamplerGate.Confine(request));
        Assert.Equal(value, request.Request.Extra[RequestExtras.PromptUpsampler]);
        Assert.Null(PromptUpsamplerGate.Confine(new NativeImageRequest { Model = "flux3", Request = new ImageRequest { Prompt = "a cat" } }));
    }

    [Fact]
    public void AFolderOutsideTheModelsRoot_IsRefused_AndSoIsAMissingOne()
    {
        Assert.Equal(StatusCodes.Status400BadRequest, Status(Path.Combine(_base, "outside")));
        Assert.Equal(StatusCodes.Status400BadRequest, Status("../outside"));
        Assert.Equal(StatusCodes.Status400BadRequest, Status(7));
        Assert.Equal(StatusCodes.Status404NotFound, Status("LLM/none"));
    }

    /// <summary>The value arrives as a <see cref="JsonElement"/> when the body was deserialized.</summary>
    [Fact]
    public void AJsonString_IsReadAsAFolder()
    {
        NativeImageRequest request = Request(JsonSerializer.SerializeToElement("LLM/pup"));
        Assert.Null(PromptUpsamplerGate.Confine(request));
        Assert.IsType<string>(request.Request.Extra[RequestExtras.PromptUpsampler]);
        Assert.Equal(StatusCodes.Status400BadRequest, Status(JsonSerializer.SerializeToElement("../outside")));
    }

    private static int? Status(object value) => Assert.IsAssignableFrom<IStatusCodeHttpResult>(PromptUpsamplerGate.Confine(Request(value))).StatusCode;

    private static NativeImageRequest Request(object value) => new()
    {
        Model = "flux3",
        Request = new ImageRequest { Prompt = "a cat", Extra = new Dictionary<string, object> { [RequestExtras.PromptUpsampler] = value, ["other"] = "kept" } },
    };
}
