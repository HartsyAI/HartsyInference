using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>Typed interactive-world surface: opens a stateful session that streams frames in response to actions.</summary>
public interface IWorldService
{
    /// <summary>Opens an interactive session seeded by <paramref name="request"/>.</summary>
    IWorldSession Open(ModelSpec spec, WorldRequest request);

    /// <summary>Render a recorded JiT-World camera path in order. The callback receives each complete
    /// 17-frame block. The H3 video decoder uses the next block for temporal overlap when available.</summary>
    Task RenderJitWorldAsync(JitWorldRequest request, Action<JitWorldOutput> publish, CancellationToken cancel = default);
}
