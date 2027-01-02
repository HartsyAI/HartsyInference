using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Sequence-local DSpark context indexed by target visits, including the normalized final output.</summary>
internal interface IInkling2Draft : IDisposable
{
    int[] TargetLayers { get; }
    int BlockSize { get; }
    void SavePrefix(Inkling2Sequence.PrefixBackup backup, int count);
    void Append(ReadOnlySpan<Tensor> taps, int startPosition);
    void Truncate(int position);
    int[] Propose(int anchorToken, int maxDraft);
}
