using HartsyInference.LLM.Generation;

namespace HartsyInference.LLM.Tests;

/// <summary>Compares the streamed model's abbreviated last step to the complete retained-prefix loop.</summary>
internal static class StreamedDecodeChecks
{
    internal static void CheckCapacity(IHostReferenceTextModel model)
    {
        HostReplayGenerationModel replay = Assert.IsAssignableFrom<HostReplayGenerationModel>(model.Generation);
        TextGenerationPipeline pipeline = new(replay, model.Tokenizer, model.Template);
        GenerationRequest request = new()
        {
            RawTokenIds = [.. Enumerable.Repeat(1, replay.MaxTokens - 1)],
            ForcedTokenIds = [5],
            PrefixCacheMaxBytes = 1L << 30,
        };
        using RetainedSequence retained = new();
        GenerationResult expected = pipeline.Generate(request, retained);
        Assert.Equal(replay.MaxTokens, retained.Cache!.Length);
        Assert.Equal([5], expected.TokenIds);
        Assert.Equal(expected.TokenScores, pipeline.Generate(request).TokenScores);
        GenerationRequest greedy = request with { ForcedTokenIds = null, MaxTokens = 1, Sampling = new() { Greedy = true } };
        Assert.Equal(replay.MaxTokens - 1, pipeline.Generate(greedy).PromptTokens);
        Assert.Throws<ArgumentOutOfRangeException>(() => pipeline.Generate(greedy with { MaxTokens = 2 }));
        Assert.Throws<ArgumentOutOfRangeException>(() => pipeline.Generate(request with { ForcedTokenIds = [5, 4] }));
    }

    internal static void CheckUnretainedAndRetainedGeneration(IHostReferenceTextModel model)
    {
        CheckCapacity(model);
        Assert.True(model.Generation.Capabilities.CanSkipFinalForward);
        Assert.False(model.Generation.OutputBackend.Device.IsGpu);
        TextGenerationPipeline pipeline = new(model.Generation, model.Tokenizer, model.Template);
        GenerationRequest request = new()
        {
            RawTokenIds = [2, 1, 3],
            ForcedTokenIds = [5, 4],
            PrefixCacheMaxBytes = 1L << 30,
            PrefixCacheCapacityHint = 8,
            PrefixCacheHeadroomTokens = 8,
        };
        using RetainedSequence retained = new();
        GenerationResult expected = pipeline.Generate(request, retained);
        List<int> emitted = [];
        GenerationResult result = pipeline.Generate(request, emitted.Add);
        Assert.Equal([2, 1, 3, 5, 4], retained.TokenIds);
        Assert.Equal(5, retained.Cache!.Length);
        Assert.Equal([5, 4], emitted);
        Assert.Equal(expected.TokenIds, result.TokenIds);
        Assert.Equal(expected.Text, result.Text);
        Assert.Equal(expected.TokenScores, result.TokenScores);
        Assert.Equal(2, result.TokenScores!.Count);
    }
}
