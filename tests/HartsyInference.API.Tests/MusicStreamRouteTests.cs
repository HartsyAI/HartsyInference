using System.Net;
using System.Reflection;
using System.Text;
using System.Text.Json;
using HartsyInference.Engine;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.AspNetCore.Hosting.Server;
using Microsoft.AspNetCore.Hosting.Server.Features;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>The music routes with a fake music service: the stream's events, its refusals, its error text, a client that leaves, and which queue each route takes.</summary>
public sealed class MusicStreamRouteTests : IAsyncLifetime
{
    private readonly string _folder = Directory.CreateTempSubdirectory("music-stream").FullName;
    private readonly FakeMusic _music = new();
    private WebApplication? _app;
    private HttpClient _http = null!;   // set in InitializeAsync
    private string _model = null!;      // set in InitializeAsync

    public async Task InitializeAsync()
    {
        _model = Path.Combine(_folder, "not-a-model.safetensors");
        await File.WriteAllTextAsync(_model, "not a model");
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddHartsyInference(options => options.Backend = "cpu");
        builder.Services.AddSingleton(MusicEngine.Create(_music));
        _app = builder.Build();
        _app.MapHartsyInferenceEndpoints();
        await _app.StartAsync();
        string address = _app.Services.GetRequiredService<IServer>().Features.Get<IServerAddressesFeature>()!.Addresses.First();
        _http = new HttpClient { BaseAddress = new Uri(address), Timeout = TimeSpan.FromSeconds(30) };
    }

    public async Task DisposeAsync()
    {
        _http.Dispose();
        if (_app is not null) await _app.DisposeAsync();
        Directory.Delete(_folder, recursive: true);
    }

    private StringContent Body() => new(
        JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["model"] = "yue2",
            ["modelPath"] = _model,
            ["save"] = false,
            ["request"] = new Dictionary<string, object> { ["prompt"] = "la" },
        }),
        Encoding.UTF8, "application/json");

    private static string[] EventNames(string body) =>
        [.. body.Split('\n').Where(l => l.StartsWith("event: ", StringComparison.Ordinal)).Select(l => l[7..])];

    [Fact]
    public async Task AGoodRequestStreamsProgressThenComplete()
    {
        _music.Generate = (_, progress, _) =>
        {
            progress!.Report(new StepPreview { Stage = "semantic", StageIndex = 1, StageCount = 2, Step = 5, TotalSteps = 10, OverallFraction = 0.25f });
            progress.Report(new StepPreview { Stage = "decode", StageIndex = 2, StageCount = 2, Step = 1, TotalSteps = 1, OverallFraction = 1f });
            return Task.FromResult(new AudioResult { Data = [1, 2, 3], DurationSeconds = 1.5, SampleRate = 8000 });
        };

        HttpResponseMessage response = await _http.PostAsync("/v1/native/music/stream", Body());
        string body = await response.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal("text/event-stream", response.Content.Headers.ContentType?.MediaType);
        Assert.Equal(["progress", "progress", "complete"], EventNames(body));
        Assert.Contains("\"stage\":\"semantic\"", body);
        Assert.Contains("\"overallFraction\":0.25", body);
        string complete = body[body.LastIndexOf("data: ", StringComparison.Ordinal)..].Split('\n')[0]["data: ".Length..];
        using JsonDocument json = JsonDocument.Parse(complete);
        Assert.Equal("AQID", json.RootElement.GetProperty("data").GetString());
        Assert.Equal("wav", json.RootElement.GetProperty("format").GetString());
        Assert.Equal(8000, json.RootElement.GetProperty("sampleRate").GetInt32());
        Assert.Equal(JsonValueKind.Null, json.RootElement.GetProperty("savedPath").ValueKind);
    }

    [Fact]
    public async Task TheCompleteEventHasTheShapeOfThePlainRoute()
    {
        _music.Generate = (_, _, _) => Task.FromResult(new AudioResult { Data = [1], Meta = new Dictionary<string, string> { ["seed"] = "3" } });

        string plain = await (await _http.PostAsync("/v1/native/music", Body())).Content.ReadAsStringAsync();
        string streamed = await (await _http.PostAsync("/v1/native/music/stream", Body())).Content.ReadAsStringAsync();

        string complete = streamed[streamed.LastIndexOf("data: ", StringComparison.Ordinal)..].Split('\n')[0]["data: ".Length..];
        Assert.Equal(plain, complete);
    }

    [Fact]
    public async Task ARefusalBeforeTheFirstEventIsAnOrdinaryStatusWithoutThePath()
    {
        string secret = Path.Combine(_folder, "secret-weights.bin");
        _music.Generate = (_, _, _) => throw new ArgumentException($"cannot read {secret}");

        HttpResponseMessage response = await _http.PostAsync("/v1/native/music/stream", Body());
        string body = await response.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Equal("application/json", response.Content.Headers.ContentType?.MediaType);
        Assert.DoesNotContain("secret-weights", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AFailureAfterProgressIsAnErrorEventWithoutThePath()
    {
        string secret = Path.Combine(_folder, "secret-weights.bin");
        _music.Generate = (_, progress, _) =>
        {
            progress!.Report(new StepPreview { Stage = "semantic", Step = 1, TotalSteps = 2 });
            throw new InvalidOperationException($"cannot read {secret}");
        };

        HttpResponseMessage response = await _http.PostAsync("/v1/native/music/stream", Body());
        string body = await response.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal(["progress", "error"], EventNames(body));
        Assert.DoesNotContain("secret-weights", body, StringComparison.Ordinal);
    }

    [Fact]
    public async Task AClientThatLeavesCancelsTheRun()
    {
        TaskCompletionSource cancelled = new(TaskCreationOptions.RunContinuationsAsynchronously);
        _music.Generate = async (_, progress, ct) =>
        {
            progress!.Report(new StepPreview { Stage = "semantic", Step = 1, TotalSteps = 2 });
            try
            {
                await Task.Delay(Timeout.Infinite, ct);
            }
            catch (OperationCanceledException)
            {
                cancelled.SetResult();
                throw;
            }
            return null!;
        };

        using HttpRequestMessage request = new(HttpMethod.Post, "/v1/native/music/stream") { Content = Body() };
        HttpResponseMessage response = await _http.SendAsync(request, HttpCompletionOption.ResponseHeadersRead);
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        response.Dispose();

        Assert.Same(cancelled.Task, await Task.WhenAny(cancelled.Task, Task.Delay(TimeSpan.FromSeconds(15))));
    }

    [Fact]
    public async Task ALocalFileWithoutLorasOpensTheStreamWithoutAnyCheckpointCheck()
    {
        // The check is for LoRA requests only: a family that never reads its local file must not be refused here, even when the file is no checkpoint.
        int checks = 0;
        _music.Check = (_, _) => { checks++; throw new HartsyInference.Core.Exceptions.UnsupportedModelException("not a checkpoint"); };
        _music.Generate = (_, _, _) => Task.FromResult(new AudioResult { Data = [1, 2, 3], DurationSeconds = 1, SampleRate = 8000 });

        HttpResponseMessage response = await _http.PostAsync("/v1/native/music/stream", Body());
        string body = await response.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
        Assert.Equal(["complete"], EventNames(body));
        Assert.Equal(0, checks);
    }

    [Fact]
    public async Task ALoraRequestWhoseFileIsNoCheckpointIsRefusedBeforeAnyStreamOpens()
    {
        _music.Check = (_, _) => throw new HartsyInference.Core.Exceptions.UnsupportedModelException("Checkpoint is neither safetensors nor GGUF");
        using StringContent lora = new(JsonSerializer.Serialize(new Dictionary<string, object>
        {
            ["model"] = "yue2",
            ["modelPath"] = _model,
            ["save"] = false,
            ["request"] = new Dictionary<string, object> { ["prompt"] = "la", ["loras"] = new Dictionary<string, object> { ["entries"] = new[] { new Dictionary<string, object> { ["model"] = "x", ["weight"] = 1 } } } },
        }), Encoding.UTF8, "application/json");

        HttpResponseMessage response = await _http.PostAsync("/v1/native/music/stream", lora);
        string text = await response.Content.ReadAsStringAsync();

        Assert.Equal(HttpStatusCode.BadRequest, response.StatusCode);
        Assert.Contains("neither safetensors nor GGUF", text);
        Assert.DoesNotContain("event: ", text);
    }

    [Theory]
    [InlineData("/v1/native/music")]
    [InlineData("/v1/native/music/stream")]
    [InlineData("/v1/native/music/score")]
    [InlineData("/v1/native/music/budget")]
    public async Task EveryMusicRouteHoldsALongRunningSlotAndNotAFastOne(string route)
    {
        TaskCompletionSource entered = new(TaskCreationOptions.RunContinuationsAsynchronously);
        TaskCompletionSource release = new(TaskCreationOptions.RunContinuationsAsynchronously);
        _music.Generate = async (_, _, _) =>
        {
            entered.SetResult();
            await release.Task;
            return new AudioResult { Data = [1] };
        };
        _music.Plan = async () =>
        {
            entered.SetResult();
            await release.Task;
            return new ScorePlanResult { Abc = "X:1" };
        };
        InferenceQueue fast = _app!.Services.GetRequiredService<InferenceQueue>();
        InferenceQueue longRunning = _app.Services.GetRequiredKeyedService<InferenceQueue>(QueueKeys.LongRunning);

        Task<HttpResponseMessage> call = _http.PostAsync(route, Body());
        await entered.Task.WaitAsync(TimeSpan.FromSeconds(15));
        (int fastPending, int longPending) = (fast.PendingCount, longRunning.PendingCount);
        release.SetResult();
        HttpResponseMessage response = await call;

        Assert.Equal((0, 1), (fastPending, longPending));
        Assert.Equal(HttpStatusCode.OK, response.StatusCode);
    }

    private sealed class FakeMusic : IMusicService
    {
        public Func<MusicRequest, IProgress<StepPreview>?, CancellationToken, Task<AudioResult>> Generate { get; set; } = null!;

        public Func<Task<ScorePlanResult>> Plan { get; set; } = null!;

        public Action<ModelSpec, MusicRequest> Check { get; set; } = (_, _) => { };

        public void CheckCheckpoint(ModelSpec spec, MusicRequest request) => Check(spec, request);

        public Task<AudioResult> GenerateAsync(ModelSpec spec, MusicRequest request, IProgress<StepPreview>? progress = null, CancellationToken cancel = default)
            => Generate(request, progress, cancel);

        public Task<ScorePlanResult> PlanScoreAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default,
            IProgress<StepPreview>? progress = null) => Plan();

        public void Validate(ModelSpec spec, MusicRequest request, bool scoreOnly = false)
        {
        }

        public Task<ScorePlanResult> BudgetAsync(ModelSpec spec, MusicRequest request, CancellationToken cancel = default) => Plan();
    }

    /// <summary>An engine that serves only <see cref="IMusicService"/>.</summary>
    public class MusicEngine : DispatchProxy
    {
        private IMusicService? _music;

        internal static IInferenceEngine Create(IMusicService music)
        {
            IInferenceEngine engine = Create<IInferenceEngine, MusicEngine>();
            ((MusicEngine)(object)engine)._music = music;
            return engine;
        }

        protected override object? Invoke(MethodInfo? method, object?[]? args) => method?.Name switch
        {
            "get_Music" => _music,
            "Dispose" => null,
            "get_BackendSelector" or "get_BackendDescription" => "fake",
            _ => throw new NotSupportedException($"The fake engine does not serve {method?.Name}."),
        };
    }
}
