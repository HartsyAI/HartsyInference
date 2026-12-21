using HartsyInference.Audio.Layers;
using HartsyInference.Core.Layers.Attention;

namespace HartsyInference.Audio.Models.QwenTts;

/// <summary>State for one Qwen3-TTS codec stream.</summary>
public sealed class Qwen3TtsVocoderStreamState : IDisposable
{
    private int _disposed;
    private bool _faulted;

    internal Qwen3TtsVocoderStreamState(Qwen3TtsVocoder owner, Qwen3TtsVocoderConfig config)
    {
        Owner = owner;
        int convolutionSlots = 3 + config.ConvNeXtUpsampleRates.Count + config.UpsampleRates.Count * config.ResidualDilations.Count;
        Convolutions = new StreamingConv1dState(convolutionSlots, config.ConvNeXtUpsampleRates.Count + config.UpsampleRates.Count);
        Attention = new RingKvCache(config.TransformerLayers, config.TransformerHeads, config.SlidingWindow + 1, config.TransformerHeadDim);
    }

    internal Qwen3TtsVocoder Owner { get; }
    internal StreamingConv1dState Convolutions { get; }
    internal RingKvCache Attention { get; }

    internal void Validate(Qwen3TtsVocoder owner)
    {
        ObjectDisposedException.ThrowIf(_disposed != 0, this);
        if (_faulted) throw new InvalidOperationException("The codec stream failed and cannot be reused.");
        if (!ReferenceEquals(Owner, owner)) throw new ArgumentException("The stream belongs to a different vocoder.");
    }

    internal void Fail() => _faulted = true;

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        Convolutions.Dispose();
        Attention.Dispose();
    }
}
