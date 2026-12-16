using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Ssm;

public sealed unsafe partial class Qwen35Model
{
    private const string InjectionProjection = "loop.projection.weight", InjectionScale = "loop.scale", InjectionDecay = "loop.decay",
        InjectionUnit = "loop.unit", InjectionSum = "loop.sum";

    private LoopInjection? _injection;

    /// <summary>The learned loop boundary of this model; null when it has none.</summary>
    public LoopInjection? Injection => _injection;

    /// <summary>What the first visit of a pass leaves for the later ones: the write and the write at unit length, <c>[1, seq, DModel]</c> each.</summary>
    private sealed class InjectionPass : IDisposable
    {
        public Tensor? Write { get; set; }

        public Tensor? Direction { get; set; }

        public void Dispose()
        {
            Write?.Dispose();
            Direction?.Dispose();
            Write = Direction = null;
        }
    }

    /// <summary>Adds the boundary's tensors to the weights: the projection as stored, the two per-channel vectors in F32, and the two constant rows its ops read.</summary>
    private static void AddInjectionWeights(Dictionary<string, Tensor> w, LoopInjection injection, List<Tensor> owned)
    {
        int d = injection.Width;
        w[InjectionProjection] = injection.Projection;
        w[InjectionScale] = ToF32(injection.Scale, owned);
        w[InjectionDecay] = ToF32(injection.Decay, owned);
        Tensor unit = new(new TensorShape(d), DType.F32), sum = new(new TensorShape(1, d), DType.F32);
        owned.Add(unit);
        owned.Add(sum);
        unit.AsSpan<float>().Fill(1f / MathF.Sqrt(d));
        sum.AsSpan<float>().Fill(1f);
        w[InjectionUnit] = unit;
        w[InjectionSum] = sum;
    }

    /// <summary>The input of a visit to the looped block, from the hidden state <paramref name="h"/> that reaches it (caller keeps <paramref name="h"/> and owns the result).</summary>
    /// <remarks>The reference subtracts <c>dot(retained, write) / (|write|^2 + eps) * write</c>. With <c>u = write / sqrt(|write|^2 + eps)</c>, which is an RMS norm with
    /// weight <c>1 / sqrt(D)</c> and epsilon <c>eps / D</c>, that is <c>dot(retained, u) * u</c>, so the pass normalizes once and no visit divides.</remarks>
    private Tensor Inject(IBackend backend, Tensor h, int seq, InjectionPass pass)
    {
        LoopInjection injection = _injection!;
        int d = DModel;
        TensorShape shape = new(1, seq, d);
        bool first = pass.Write is null;
        if (first)
        {
            using Tensor projected = new(shape, DType.F32);
            backend.Linear(projected, h, W(InjectionProjection), null);
            pass.Write = new Tensor(shape, DType.F32);
            backend.AffineBroadcastLastDim(pass.Write, projected, W(InjectionScale), null);
            pass.Direction = new Tensor(shape, DType.F32);
            backend.RmsNorm(pass.Direction, pass.Write, W(InjectionUnit), injection.OrthoEpsilon / d);
        }
        using Tensor retained = new(shape, DType.F32);
        if (first)
        {
            using Tensor start = InitialRows(injection, seq);
            backend.AffineBroadcastLastDim(retained, start, W(InjectionDecay), null);
        }
        else
        {
            backend.AffineBroadcastLastDim(retained, h, W(InjectionDecay), null);
        }
        using Tensor products = new(shape, DType.F32);
        backend.Mul(products, retained, pass.Direction!);
        using Tensor along = new(new TensorShape(1, seq, 1), DType.F32);
        backend.Linear(along, products, W(InjectionSum), null);
        using Tensor component = new(shape, DType.F32);
        using (Tensor streams = pass.Direction!.IntoShape(new TensorShape(seq, 1, d)))
        {
            backend.HcPreMix(component, streams, along);
            pass.Direction = streams.IntoShape(shape);
        }
        using Tensor orthogonal = new(shape, DType.F32);
        backend.AffineMix(orthogonal, retained, component, 1f, -1f);
        Tensor input = new(shape, DType.F32);
        backend.Add(input, orthogonal, pass.Write!);
        return input;
    }

    /// <summary>The initial state of the next <paramref name="seq"/> positions, F32 on the host.</summary>
    private Tensor InitialRows(LoopInjection injection, int seq)
    {
        if ((long)_pos + seq > injection.Positions) throw PastTheContext((long)_pos + seq);
        int d = DModel;
        Tensor rows = new(new TensorShape(1, seq, d), DType.F32);
        for (int s = 0; s < seq; s++) CopyEmbeddingRow(injection.InitialState, _pos + s, d, (float*)rows.DataPointer + (long)s * d);
        return rows;
    }
}
