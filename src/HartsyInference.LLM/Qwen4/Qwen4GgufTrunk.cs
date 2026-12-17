using HartsyInference.Core.Backends;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;

namespace HartsyInference.LLM.Qwen4;

/// <summary>The Qwen4 trunk of a GGUF alone: the same reading and placement checks as <see cref="Qwen4SsmModel"/>, without the chat state and the conversation
/// bookkeeping a decision model never uses (it runs one-off passes over a record, <see cref="Qwen4Model.Hidden(int[], CancellationToken)"/>).</summary>
internal static class Qwen4GgufTrunk
{
    /// <summary>Loads the trunk of the <c>qwen4exp</c> or <c>clef2</c> GGUF at <paramref name="path"/> onto <paramref name="backend"/>; the config is read from the file's header
    /// and its vocabulary size from the embedded tokenizer's token count.</summary>
    /// <exception cref="InvalidDataException">The file has no embedded tokenizer, or a key or tensor the reader needs is missing.</exception>
    /// <exception cref="NotSupportedException">The weights exceed the device's budget under <paramref name="options"/>; nothing is left on the device.</exception>
    public static Qwen4Model Load(string path, IBackend backend, Qwen4LoadOptions options)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(options);
        Qwen4Config cfg;
        GgufMetadata metadata;
        using (GgufModelLoader.LoadedGgufModel probe = GgufModelLoader.Load(path))
        {
            metadata = probe.Metadata;
            int vocab = metadata.GetStringArray("tokenizer.ggml.tokens")?.Length
                ?? throw new InvalidDataException("The GGUF has no embedded tokenizer (tokenizer.ggml.tokens).");
            cfg = Qwen4GgufConfig.Read(metadata, vocab, Qwen4GgufWeights.PleTableWidth(probe.Weights));
        }
        LlmPlacement placement = LlmPlacement.Single(backend, cfg.NumLayers);
        Qwen4Model.RequirePlacement(placement, options, cfg.NumLayers);
        Qwen4Weights loaded = Qwen4GgufWeights.Load(path, cfg);
        try
        {
            Qwen4Model model = Qwen4Model.FromWeights(placement, loaded, options);
            model.ContextLimit = Qwen4GgufConfig.ContextLength(metadata);
            return model;
        }
        catch
        {
            // LIFO: borrowed tensor views must die before the checkpoint mapping they view.
            for (int i = loaded.Owned.Count - 1; i >= 0; i--) loaded.Owned[i].Dispose();
            throw;
        }
    }
}
