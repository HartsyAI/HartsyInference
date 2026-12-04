namespace HartsyInference.LLM.Qwen4;

/// <summary>A Qwen4 checkpoint read to F32: the config, every loaded tensor by key, the PLE layers, and the files that must stay open.</summary>
internal sealed record Qwen4Weights(
    Qwen4Config Config,
    Dictionary<string, float[]> Weights,
    Dictionary<int, Qwen4PleLayer> Ple,
    List<IDisposable> Owned);
