using HartsyInference.Diffusion.Models.Duo;

namespace HartsyInference.Engine.Features.DuoConversation;

/// <summary>The Realization half of a Duo conversation: the DiT with its history and the stream decoders, driven one block per Intent chunk. Blocks
/// come in order from 0. A block cancelled during its denoise steps leaves the history as it was and can run again; any other failure may leave the
/// history changed, so the caller stops using it.</summary>
public interface IDuoRealization : IDisposable
{
    /// <summary>Width of an Intent row the DiT reads (its text dimension).</summary>
    int TextWidth { get; }

    /// <summary>The block the next <see cref="Generate"/> denoises, or -1 before <see cref="Prefill"/>.</summary>
    int NextBlock { get; }

    /// <summary>The device memory a conversation with <paramref name="sharedRows"/> shared Intent rows needs on the Realization's device, against
    /// what it has now; checked before the prefill.</summary>
    DuoDeviceNeed MemoryNeed(int sharedRows);

    /// <summary>Encodes the portrait and commits it with the shared Intent rows (<paramref name="rows"/> rows of <see cref="TextWidth"/>).</summary>
    void Prefill(float[] sharedRows, int rows);

    /// <summary>Generates the next block from its Intent rows and returns what the decoders published after it.</summary>
    /// <exception cref="OperationCanceledException">Cancelled between denoise steps; the block was not committed.</exception>
    /// <remarks>A failure other than cancellation can happen after the eviction or the commit; the history is then not the one before the
    /// call.</remarks>
    DuoStreamOutput Generate(float[] bodyRows, int rows, Action<int>? onStep, CancellationToken cancel);

    /// <summary>Publishes what the decoders still hold. Generates nothing after it.</summary>
    DuoStreamOutput End();
}
