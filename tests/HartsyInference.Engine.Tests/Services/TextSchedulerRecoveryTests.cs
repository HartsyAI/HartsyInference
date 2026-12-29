using System.Net;
using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Generation;
using HartsyInference.Tests;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Hosting;
using Microsoft.Extensions.DependencyInjection;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>Exercises a deployed Qwen2.5-0.5B-Instruct Q4_K_M GGUF on CPU, including the HTTP readiness probe.</summary>
[Trait("Category", "Integration")]
public sealed class TextSchedulerRecoveryTests(ITestOutputHelper output)
{
    private const string ModelVariable = "HARTSY_SCHEDULER_GGUF";

    [RealWeightsFact(ModelVariable)]
    public async Task FailedWorkerLosesReadinessAndRecoversTheSameTokensOnRetryAndRedeploy()
    {
        using IDisposable knobs = KnobProfile.Create("scheduler-recovery").With(EngineKnobs.ContinuousBatching, true)
            .With(EngineKnobs.AllowDownloads, false).Push();
        using InferenceEngine engine = new("cpu", new EngineOptions { KvPageSize = 16, KvPoolBytesBudget = 32 * 1024 * 1024 });
        WebApplicationBuilder builder = WebApplication.CreateBuilder();
        builder.WebHost.UseUrls("http://127.0.0.1:0");
        builder.Services.AddSingleton<IInferenceEngine>(engine);
        await using WebApplication app = builder.Build();
        app.MapHealthEndpoints();
        await app.StartAsync();
        using HttpClient http = new() { BaseAddress = new Uri(app.Urls.Single()) };
        using CancellationTokenSource deadline = new(TimeSpan.FromMinutes(5));
        CancellationToken cancel = deadline.Token;
        TextService service = (TextService)engine.Text;
        ModelSpec spec = new() { Requested = "Qwen2.5-0.5B-Instruct", LocalPath = Environment.GetEnvironmentVariable(ModelVariable)!, Modality = Modality.Text };
        DeploymentRequest deployment = new() { DeploymentId = "worker", Model = spec, Device = "cpu" };
        TextRequest request = new()
        {
            Messages = [new TextMessage { Role = TextRole.User, Content = "Name the capital of France and answer in a full sentence." }],
            Seed = 42, Temperature = 0, Greedy = true, MaxTokens = 18, Device = "cpu",
        };
        Assert.Equal(DeploymentState.Ready, (await service.DeployAsync(deployment, cancel)).State);
        TextDeviceSlot slot = service.SlotFor("cpu")!;
        await CheckReadiness(HttpStatusCode.OK, "ready");
        TextResult baseline = await GenerateAndCheckScores();
        foreach (bool redeploy in new[] { false, true })
        {
            DynamicBatchScheduler worker = Assert.IsType<DynamicBatchScheduler>(slot.Scheduler);
            worker.BeforeRemoveHeadForTests = () => throw new InvalidOperationException("injected admission loop failure");
            await Assert.ThrowsAsync<SchedulerStoppedException>(() => service.GenerateAsync(spec, request, cancel).WaitAsync(cancel));
            await CheckReadiness(HttpStatusCode.ServiceUnavailable, "degraded");
            Assert.Equal(new DeploymentCapacity(DeploymentState.Degraded, 0, 0, 0, null, null), service.Capacity("worker"));

            if (redeploy)
                Assert.Equal(DeploymentState.Ready, (await service.DeployAsync(deployment, cancel)).State);
            TextResult recovered = await GenerateAndCheckScores();
            Assert.Equal(baseline.Text, recovered.Text);
            Assert.Equal(baseline.TokenScores, recovered.TokenScores);
            Assert.NotSame(worker, slot.Scheduler);
            await CheckReadiness(HttpStatusCode.OK, "ready");
        }
        Assert.Equal(DeploymentUnloadOutcome.Unloaded, service.UnloadDeployment("worker"));

        async Task CheckReadiness(HttpStatusCode status, string state)
        {
            using HttpResponseMessage response = await http.GetAsync("/ready?model=worker", cancel);
            using JsonDocument body = JsonDocument.Parse(await response.Content.ReadAsStringAsync(cancel));
            Assert.Equal(status, response.StatusCode);
            Assert.Equal(state, body.RootElement.GetProperty("state").GetString());
        }

        async Task<TextResult> GenerateAndCheckScores()
        {
            TextResult scheduled = await service.GenerateAsync(spec, request, cancel).WaitAsync(cancel);
            Assert.Contains("Paris", scheduled.Text);
            GenerationRequest raw = TextService.BuildRequest(request, false, slot.Model!.Tokenizer, architecture: slot.Model.Architecture);
            GenerationResult tokens = await slot.Scheduler!.SubmitAsync(raw, null, cancel).WaitAsync(cancel);
            // Scores use the pipeline. Compare its output with the worker's own greedy token IDs.
            TextResult scored = await service.GenerateAsync(spec, request with { ReturnTokenScores = true }, cancel).WaitAsync(cancel);
            Assert.Equal(scheduled.Text, tokens.Text);
            Assert.Equal(scheduled.Text, scored.Text);
            Assert.NotNull(scored.TokenScores);
            Assert.Equal(tokens.TokenIds, scored.TokenScores.Select(score => score.TokenId));
            output.WriteLine($"{scheduled.Text} {JsonSerializer.Serialize(scored.TokenScores)}");
            return scored;
        }
    }
}
