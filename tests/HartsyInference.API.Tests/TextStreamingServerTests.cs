using System.Text.Json;
using HartsyInference.API.Endpoints;
using HartsyInference.Engine;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;

namespace HartsyInference.API.Tests;

/// <summary>CPU text streaming is an operator decision captured before the engine is first resolved.</summary>
public sealed class TextStreamingServerTests
{
    [Fact]
    public void OmittedBudgetPreservesAllThreeLoaderDefaults()
    {
        ServiceCollection services = new();
        services.AddHartsyInference(options => options.Backend = "cpu");
        using ServiceProvider provider = services.BuildServiceProvider();
        provider.GetRequiredService<HartsyInferenceServerOptions>().TextStreamingBudget = "24GiB";
        InferenceEngine engine = Assert.IsType<InferenceEngine>(provider.GetRequiredService<IInferenceEngine>());
        Assert.Null(engine.Options.Ling33FlashStreamingBudgetBytes);
        Assert.Null(engine.Options.Hy4FlashStreamingBudgetBytes);
        Assert.Null(engine.Options.Glm54StreamingBudgetBytes);
    }

    [Fact]
    public void ConfiguredBudgetIsSharedWithoutRelaxingTheServerPolicy()
    {
        IConfigurationRoot config = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
        {
            ["HartsyInference:Backend"] = "cpu",
            ["HartsyInference:TextStreamingBudget"] = "24GiB",
            ["HartsyInference:Memory:RamLimit"] = "16GiB",
            ["HartsyInference:Memory:StorageOffload"] = "off",
        }).Build();
        ServiceCollection services = new();
        services.AddHartsyInference(options => options.BindConfiguration(config.GetSection("HartsyInference")));
        using ServiceProvider provider = services.BuildServiceProvider();
        HartsyInferenceServerOptions server = provider.GetRequiredService<HartsyInferenceServerOptions>();
        Assert.Equal("24GiB", server.TextStreamingBudget);
        server.TextStreamingBudget = null;
        server.Memory = null;

        InferenceEngine engine = Assert.IsType<InferenceEngine>(provider.GetRequiredService<IInferenceEngine>());
        const long bytes = 24L << 30;
        Assert.Equal(bytes, engine.Options.Ling33FlashStreamingBudgetBytes);
        Assert.Equal(bytes, engine.Options.Hy4FlashStreamingBudgetBytes);
        Assert.Equal(bytes, engine.Options.Glm54StreamingBudgetBytes);
        Assert.Same(provider.GetRequiredService<MemoryPolicy>(), engine.Options.Memory);
        MemoryPolicy limited = MemoryPolicy.Resolve(engine.MemoryPolicy, new MemoryPolicy { RamLimit = "48GiB" });
        Assert.Equal(16L << 30, limited.RamLimitBytes);
        Assert.Throws<ArgumentException>(() => MemoryPolicy.Resolve(engine.MemoryPolicy, new MemoryPolicy { StorageOffload = "on" }));
    }

    [Theory]
    [InlineData("")]
    [InlineData("auto")]
    [InlineData("0GiB")]
    [InlineData("-1MiB")]
    [InlineData("24GB")]
    public void InvalidBudgetFailsDuringRegistrationBeforeResolvingTheEngine(string value)
    {
        ServiceCollection services = new();
        Assert.Throws<ArgumentException>(() => services.AddHartsyInference(options => options.TextStreamingBudget = value));
    }

    [Theory]
    [InlineData("HartsyInference:TextStreamingBudget:0")]
    [InlineData("HartsyInference:Memory:TextStreamingBudget")]
    public void BudgetMustBeAScalarOutsideTheRequestPolicy(string key)
    {
        IConfigurationRoot config = new ConfigurationBuilder().AddInMemoryCollection(new Dictionary<string, string?>
        {
            [key] = "24GiB",
        }).Build();
        ServiceCollection services = new();
        Assert.Throws<InvalidOperationException>(() =>
            services.AddHartsyInference(options => options.BindConfiguration(config.GetSection("HartsyInference"))));
    }

    [Fact]
    public void RequestMemoryPoliciesCannotEnableStreaming()
    {
        JsonSerializerOptions web = new(JsonSerializerDefaults.Web);
        const string native = """{"messages":[],"memory":{"textStreamingBudget":"24GiB"}}""";
        const string chat = """{"model":"a","messages":[],"hartsy":{"memory":{"textStreamingBudget":"24GiB"}}}""";
        const string plan = """{"model":"a","memory":{"textStreamingBudget":"24GiB"}}""";
        Assert.Throws<JsonException>(() => JsonSerializer.Deserialize<TextRequest>(native, web));
        Assert.Throws<JsonException>(() => JsonSerializer.Deserialize<ChatCompletionRequest>(chat, web));
        Assert.Throws<JsonException>(() => JsonSerializer.Deserialize<MemoryPlanRequest>(plan, web));
        Assert.Throws<JsonException>(() => JsonSerializer.Deserialize<DeployRequest>(plan, web));
    }
}
