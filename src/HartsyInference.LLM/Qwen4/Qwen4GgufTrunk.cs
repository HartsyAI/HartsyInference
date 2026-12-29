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
        ArgumentNullException.ThrowIfNull(backend);
        return Load(path, layers => LlmPlacement.Single(backend, layers), options, vocabSize: null, out _);
    }

    /// <summary>Loads the trunk across the placement <paramref name="placementFor"/> makes for the file's layer count: the config is read from the header (the vocabulary size
    /// is <paramref name="vocabSize"/>, or the embedded tokenizer's token count) and an unrunnable placement is refused before any weight is read. The file's metadata comes
    /// back in <paramref name="metadata"/> for a caller that keeps reading it (<see cref="Qwen4SsmModel"/>).</summary>
    public static Qwen4Model Load(string path, Func<int, LlmPlacement> placementFor, Qwen4LoadOptions options, int? vocabSize, out GgufMetadata metadata)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentNullException.ThrowIfNull(placementFor);
        ArgumentNullException.ThrowIfNull(options);
        Qwen4Config cfg;
        using (GgufModelLoader.LoadedGgufModel probe = GgufModelLoader.Load(path))
        {
            metadata = probe.Metadata;
            int vocab = vocabSize ?? metadata.GetStringArray("tokenizer.ggml.tokens")?.Length
                ?? throw new InvalidDataException("The GGUF has no embedded tokenizer (tokenizer.ggml.tokens) and no vocabulary size was given.");
            cfg = Qwen4GgufConfig.Read(metadata, vocab, Qwen4GgufWeights.PleTableWidth(probe.Weights));
        }
        LlmPlacement placement = placementFor(cfg.NumLayers);
        Qwen4Model.RequirePlacement(placement, options, cfg.NumLayers);
        Qwen4Weights loaded = Qwen4GgufWeights.Load(path, cfg, options.ReadTablesOnDemand);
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
