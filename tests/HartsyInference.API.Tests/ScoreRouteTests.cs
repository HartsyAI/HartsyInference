using System.Net;
using System.Net.Http.Json;
using System.Text.Json;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>The score tool routes: a bad score is data for validate and a 400 with its line for a transform, and a size over the limit is refused.</summary>
public sealed class ScoreRouteTests : IAsyncLifetime
{
    private const string Good = "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=88\nV: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n"
        + "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\nK:C\n% verse\nV: Vocal\n\"C\"C32|\nV: Ins\nZ|\n";

    private WebApplication? _app;
    private HttpClient _http = null!;

    public async Task InitializeAsync()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference();
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address) };
    }

    public async Task DisposeAsync()
    {
        _http?.Dispose();
        if (_app is not null) await _app.DisposeAsync();
    }

    [Fact]
    public async Task Validate_AnswersAnInvalidScoreWith200AndItsProblems()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/music/score/validate", new { text = Good.Replace("C32", "C16") });
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        JsonElement body = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement;
        Assert.False(body.GetProperty("valid").GetBoolean());
        Assert.Equal(11, body.GetProperty("errors")[0].GetProperty("line").GetInt32());
    }

    [Fact]
    public async Task Validate_AnswersAValidScoreWithItsFacts()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/music/score/validate", new { text = Good });
        JsonElement body = JsonDocument.Parse(await response.Content.ReadAsStringAsync()).RootElement;
        Assert.True(body.GetProperty("valid").GetBoolean());
        Assert.Equal(88, body.GetProperty("facts").GetProperty("bpm").GetInt32());
    }

    [Fact]
    public async Task Transform_OfAnInvalidScore_Is400_WithTheLineNumber()
    {
        HttpResponseMessage response = await _http.PostAsJsonAsync("/v1/native/music/score/transform",
            new { text = Good.Replace("C32", "C16"), operation = "stripChords" });
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("Line 11", await response.Content.ReadAsStringAsync());
    }

    [Fact]
    public async Task Transform_StripsChords_AndConvertsToInstrumental()
    {
        HttpResponseMessage strip = await _http.PostAsJsonAsync("/v1/native/music/score/transform", new { text = Good, operation = "stripChords" });
        Assert.Equal(Good.Replace("\"C\"", ""), JsonDocument.Parse(await strip.Content.ReadAsStringAsync()).RootElement.GetProperty("text").GetString());
        HttpResponseMessage instrumental = await _http.PostAsJsonAsync("/v1/native/music/score/transform", new { text = Good, operation = "instrumental" });
        JsonElement body = JsonDocument.Parse(await instrumental.Content.ReadAsStringAsync()).RootElement;
        Assert.Equal(1, body.GetProperty("instrumental").GetProperty("vocalNotes").GetInt32());
    }

    [Theory]
    [InlineData("instrumental", "keepVoice", "\"vocal\"")]
    [InlineData("stripChords", "overlap", "\"vocal\"")]
    [InlineData("stripChords", "dropChords", "true")]
    public async Task Transform_RefusesAnOptionTheOperationDoesNotUse_NamingIt(string operation, string option, string value)
    {
        string body = "{\"text\":" + JsonSerializer.Serialize(Good) + ",\"operation\":\"" + operation + "\",\"" + option + "\":" + value + "}";
        HttpResponseMessage response = await _http.PostAsync("/v1/native/music/score/transform",
            new StringContent(body, System.Text.Encoding.UTF8, "application/json"));
        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains(option, await response.Content.ReadAsStringAsync());
    }

    [Theory]
    [InlineData("1")]
    [InlineData("vocal,ins")]
    [InlineData("0")]
    public async Task Transform_ReadsOptionNamesStrictly(string name)
    {
        HttpResponseMessage voice = await _http.PostAsJsonAsync("/v1/native/music/score/transform",
            new { text = Good, operation = "stripChords", keepVoice = name });
        HttpResponseMessage overlap = await _http.PostAsJsonAsync("/v1/native/music/score/transform",
            new { text = Good, operation = "instrumental", overlap = name });
        Assert.Equal(HttpStatusCode.BadRequest, voice.StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, overlap.StatusCode);
    }

    [Fact]
    public async Task Transform_RefusesAnUnknownOperation_AnOverlapError_AndATextOverTheLimit()
    {
        Assert.Equal(HttpStatusCode.BadRequest,
            (await _http.PostAsJsonAsync("/v1/native/music/score/transform", new { text = Good, operation = "shred" })).StatusCode);
        string overlap = Good.Replace("Z|", "E32|");
        Assert.Equal(HttpStatusCode.BadRequest,
            (await _http.PostAsJsonAsync("/v1/native/music/score/transform", new { text = overlap, operation = "instrumental", overlap = "error" })).StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest,
            (await _http.PostAsJsonAsync("/v1/native/music/score/validate", new { text = new string('x', 1_000_001) })).StatusCode);
    }
}
