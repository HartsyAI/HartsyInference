using System.Net;
using System.Net.Http.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>A <c>modelPath</c> that does not exist is the client's mistake: a 400 that names the path from the routes that resolve the model before their
/// own error mapping, and from video planning its typed 422, which never repeats a host path.</summary>
public sealed class MissingModelPathRouteTests : IAsyncLifetime
{
    private const string Missing = "/no/such/folder/model-that-is-not-here.safetensors";

    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync

    public async Task InitializeAsync()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromMinutes(2) };
    }

    public async Task DisposeAsync()
    {
        _http?.Dispose();
        if (_app is not null) await _app.DisposeAsync();
    }

    [Theory]
    [InlineData("/v1/native/images", "ideogram4", HttpStatusCode.BadRequest, "model-that-is-not-here.safetensors")]
    [InlineData("/v1/native/images/stream", "ideogram4", HttpStatusCode.BadRequest, "model-that-is-not-here.safetensors")]
    [InlineData("/v1/native/speech", "piper", HttpStatusCode.BadRequest, "model-that-is-not-here.safetensors")]
    [InlineData("/v1/native/video/plan", "wan", HttpStatusCode.UnprocessableEntity, "video.plan.model_unresolvable")]
    public async Task TheAnswerIsAClientError(string route, string model, HttpStatusCode status, string says)
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync(route, new { model, modelPath = Missing, request = new { prompt = "a fox", text = "a fox" } });

        string body = await response.Content.ReadAsStringAsync();
        Assert.True(status == response.StatusCode, $"{route}: {(int)response.StatusCode} {body}");
        Assert.Contains(says, body);
    }
}
