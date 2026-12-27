using System.Net;
using System.Net.Http.Json;
using System.Reflection;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>Both speech request formats and the preview endpoint against a recording service with no model access.</summary>
[Collection("NativeMemoryAdmission")]
public sealed class SpeechMemoryEndpointTests : IAsyncLifetime
{
    private WebApplication _app = null!;
    private HttpClient _http = null!;
    private Probe _speech = null!;
    private Probe _planner = null!;

    public async Task InitializeAsync()
    {
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        IInferenceEngine engine = DispatchProxy.Create<IInferenceEngine, Probe>();
        Probe services = (Probe)(object)engine;
        services.Speech = DispatchProxy.Create<ISpeechService, Probe>();
        services.Planner = DispatchProxy.Create<IMemoryEstimationService, Probe>();
        _speech = (Probe)(object)services.Speech;
        _planner = (Probe)(object)services.Planner;
        builder.Services.AddSingleton(engine);
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address) };
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        await _app.DisposeAsync();
    }

    [Fact]
    public async Task NativeCompatibleAndPreviewCarryTheSameVoiceAndPolicy()
    {
        const string model = "pockettts", voice = "alba";
        object memory = new { devices = new[] { "cuda:2" }, multiGpu = "off", ramLimit = "4GiB", retention = "unload" };
        using HttpResponseMessage native = await _http.PostAsJsonAsync("/v1/native/speech",
            new { model, save = false, request = new { text = "hello", voice, memory } });
        Assert.Equal(HttpStatusCode.OK, native.StatusCode);
        SpeechRequest first = Assert.IsType<SpeechRequest>(_speech.Request);
        using HttpResponseMessage compat = await _http.PostAsJsonAsync("/v1/audio/speech",
            new { model, input = "hello", voice, speed = 1.25, hartsy = new { memory } });
        Assert.Equal(HttpStatusCode.OK, compat.StatusCode);
        Assert.Equal("audio/wav", compat.Content.Headers.ContentType!.MediaType);
        Assert.Equal(new byte[] { 1, 2, 3 }, await compat.Content.ReadAsByteArrayAsync());
        SpeechRequest second = Assert.IsType<SpeechRequest>(_speech.Request);
        Assert.NotSame(first, second);
        Assert.Equal(1.25, second.Speed);
        using HttpResponseMessage plan = await _http.PostAsJsonAsync("/v1/native/memory/plan",
            new { model, modality = "speech", voice, memory });
        Assert.Equal(HttpStatusCode.OK, plan.StatusCode);
        MemoryEstimateRequest forecast = Assert.IsType<MemoryEstimateRequest>(_planner.Request);
        Assert.Equal(voice, first.Voice);
        Assert.Equal(voice, second.Voice);
        Assert.Equal(voice, forecast.Voice);
        Assert.Null(forecast.SpeechText);
        foreach (MemoryPolicy? policy in new[] { first.Memory, second.Memory, forecast.Memory })
        {
            Assert.NotNull(policy);
            Assert.Equal("cuda:2", Assert.Single(policy.Devices!));
            Assert.Equal("off", policy.MultiGpu);
            Assert.Equal("unload", policy.Retention);
            Assert.Equal("4GiB", policy.RamLimit);
        }
    }

    [Fact]
    public async Task SpeechPreviewForwardsTheUtteranceOnlyForSpeechAndNeverEchoesIt()
    {
        const string path = "/v1/native/memory/plan", speechText = "Ready.  Testing.";
        using HttpResponseMessage other = await _http.PostAsJsonAsync(path,
            new { model = "whisper:tiny", modality = "transcribe", speechText });
        Assert.Equal(HttpStatusCode.BadRequest, other.StatusCode);
        Assert.DoesNotContain(speechText, await other.Content.ReadAsStringAsync());
        Assert.Null(_planner.Request);
        using HttpResponseMessage preview = await _http.PostAsJsonAsync(path,
            new { model = "kyutaitts", modality = "speech", speechText, voice = "voice-donations/0a67_enhanced.wav" });
        Assert.Equal(HttpStatusCode.OK, preview.StatusCode);
        Assert.DoesNotContain(speechText, await preview.Content.ReadAsStringAsync());
        MemoryEstimateRequest estimate = Assert.IsType<MemoryEstimateRequest>(_planner.Request);
        Assert.Equal(speechText, estimate.SpeechText);
        Assert.Equal("voice-donations/0a67_enhanced.wav", estimate.Voice);
        Assert.Null(estimate.Text);
        Assert.Null(_speech.Request);
    }

    [Fact]
    public async Task RejectsUnrelatedOptionsBeforeDispatchAndLeavesDefaultSpeechUnrestricted()
    {
        const string model = "pockettts";
        using HttpResponseMessage chat = await _http.PostAsJsonAsync("/v1/audio/speech",
            new { model, input = "hello", hartsy = new { cacheWeightCasts = false } });
        using HttpResponseMessage voice = await _http.PostAsJsonAsync("/v1/native/memory/plan",
            new { model = "whisper:tiny", modality = "transcribe", voice = "alba" });
        using HttpResponseMessage path = await _http.PostAsJsonAsync("/v1/native/memory/plan",
            new { model, modality = "speech", modelPath = "unavailable.onnx" });
        Assert.Equal(HttpStatusCode.BadRequest, chat.StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, voice.StatusCode);
        Assert.Equal(HttpStatusCode.BadRequest, path.StatusCode);
        Assert.Null(_planner.Request);
        Assert.Null(_speech.Request);
        using HttpResponseMessage plain = await _http.PostAsJsonAsync("/v1/audio/speech", new { model, input = "hello" });
        Assert.Equal(HttpStatusCode.OK, plain.StatusCode);
        Assert.Null(Assert.IsType<SpeechRequest>(_speech.Request).Memory);
    }

    public class Probe : DispatchProxy
    {
        internal ISpeechService? Speech;
        internal IMemoryEstimationService? Planner;
        internal object? Request;

        protected override object? Invoke(MethodInfo? method, object?[]? args)
        {
            switch (method?.Name)
            {
                case "get_Speech": return Speech;
                case "get_MemoryEstimation": return Planner;
                case "get_BackendSelector" or "get_BackendDescription": return "cpu";
                case "Dispose": return null;
                case nameof(ISpeechService.SynthesizeAsync):
                    Request = args![1];
                    return Task.FromResult(new AudioResult { Data = [1, 2, 3] });
                case nameof(IMemoryEstimationService.AssessAsync):
                    Request = args![1];
                    return Task.FromResult(new MemoryFit { Verdict = MemoryFitVerdict.Unknown, Reason = "fixture", EffectiveTier = VramTier.Auto });
                default: throw new NotSupportedException(method?.Name);
            }
        }
    }
}
