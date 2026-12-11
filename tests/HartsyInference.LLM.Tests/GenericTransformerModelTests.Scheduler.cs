using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Transformer;
using Xunit;

namespace HartsyInference.LLM.Tests;

// Apart from the unsafe part, which cannot await.
public sealed partial class GenericTransformerModelTests
{
    [Fact]
    public async Task TheScheduler_EndsAHaltedReplyWithItsResult_EvenWhenItsCallerAlsoCancelled()
    {
        using Fixture f = new(0xA5A5u);
        int[] prompt = Prompt(3, 0xA5A5u, f.Cfg.VocabSize);
        StubTokenizer tokenizer = new();
        GenerationResult full = new TextGenerationPipeline(f.Adapter, tokenizer).Generate(Req(prompt, 16));
        using PagedKvPool pool = new(f.Cfg.NumLayers, f.Cfg.NumKvHeads, f.Cfg.HeadDim, pageSize: 4, maxPages: 64);
        using DynamicBatchScheduler scheduler = new(f.Adapter, tokenizer, pool);
        using CancellationTokenSource cancel = new();
        int seen = 0;

        // A stop string's match cancels the request's token as well, so routes that do not read Halted still end there.
        GenerationResult halted = await scheduler.SubmitAsync(Req(prompt, 16) with { Halted = () => seen >= 3 },
            _ => { if (++seen >= 3) cancel.Cancel(); }, cancel.Token);

        Assert.Equal(full.TokenIds.Take(3), halted.TokenIds);
        Assert.True(halted.StoppedOnStopToken);
        Assert.True(halted.PrefillMilliseconds > 0);
    }
}
