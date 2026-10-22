using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

/// <summary>LOCAL PROBE: logs max |x| of Wan block intermediates per forward.</summary>
public static class WanRangeProbe
{
    public static int Forward;

    public static void Observe(IBackend backend, int block, string point, Tensor t)
    {
        float m = backend.AbsMaxProbe(t);
        Console.Out.WriteLine($"[wanprobe] fwd={Forward} blk={block} pt={point} max={m:R} dtype={t.DType.Name} n={t.ElementCount}");
    }

    public sealed class AttnProbe(IBackend backend, int block, string prefix) : IAttentionProbe
    {
        public void Observe(string point, Tensor value) => WanRangeProbe.Observe(backend, block, prefix + point, value);
    }
}
