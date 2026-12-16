using HartsyInference.Core.Backends;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Qwen4;

// The n-gram (PLE) layer of a one-token text step on a device stage: the host hashes the ids and reads the table rows (the embedding,
// E values), and the projections, the gate and the dilated conv run on the device, so the stream never leaves it and the whole step is
// one captured segment. The conv's history lives in a device ring while steps run there; the host table catches up before the host
// layer runs again (a prefill, an image step, a multi-row pass).
public sealed partial class Qwen4Model
{
    private const string NgramNormKey = "ngram.norm_key", NgramNormQuery = "ngram.norm_query", NgramNormConv = "ngram.norm_conv",
        NgramTaps = "ngram.taps";

    /// <summary>Runs the n-gram layer of a one-token text step on its device stage (<see cref="IBackend.NgramGateConvStep"/>) where the backend
    /// has it. Off in the exact mode (<c>numerics.sdpaNoTf32</c>, read when the model is built) and with <c>numerics.qwen4DeviceNgram=false</c>;
    /// the step then takes the device rows route (<c>numerics.qwen4DeviceNgramRows</c>) on a device stage, and the host layer only with that
    /// off too (the <c>old-routes</c> profile pins both).</summary>
    internal bool DeviceNgram { get; set; } = !EngineKnobs.SdpaNoTf32.Value && EngineKnobs.Qwen4DeviceNgram.Value;

    /// <summary>Steps whose n-gram layer ran on the device; tests read it.</summary>
    internal long DeviceNgramSteps { get; private set; }

    /// <summary>The running step runs its n-gram layers on the device (set by <see cref="PrepareNgramOnDevice"/> for one step).</summary>
    private bool _ngramDeviceStep;

    /// <summary>The device parameters of every n-gram layer on a device stage, as small trunk tensors (preloaded with the stage).</summary>
    private void AddNgramTensors()
    {
        foreach ((int layer, Qwen4PleLayer ple) in _ple)
        {
            if (_layerBackends[layer].Device.IsCpu) continue;
            string pp = Prefix + $"layers.{layer}.ple.";
            _tensors[pp + NgramNormKey] = HostMath.Tensor(ple.NormKey, _D);
            _tensors[pp + NgramNormQuery] = HostMath.Tensor(ple.NormQuery, _D);
            _tensors[pp + NgramNormConv] = HostMath.Tensor(ple.NormConv, _D);
            _tensors[pp + NgramTaps] = HostMath.Tensor(ple.ConvTaps, ple.ConvKernel, _D);
        }
    }

    /// <summary>True when this one-token text step runs the n-gram layer <paramref name="layer"/> on its device stage.</summary>
    private bool NgramOnDevice(int layer)
    {
        IBackend be = _layerBackends[layer];
        return DeviceNgram && !be.Device.IsCpu && be.SupportsNgramGateConvStep && DevicePosFor(be) != 0
            && _tensors.ContainsKey(Prefix + $"layers.{layer}.ple.{NgramTaps}") && PleDeviceFor(layer, be) is not null;
    }

    /// <summary>For a one-token text step at position <c>st.Length - 1</c> whose device positions are written: true when every n-gram layer
    /// runs on its device stage this step, with each one's host part done (<see cref="PrepareNgramStep"/>).</summary>
    private bool PrepareNgramOnDevice(Qwen4DecodeState st)
    {
        if (_ple.Count == 0) return false;
        foreach (int layer in _ple.Keys)
            if (!NgramOnDevice(layer)) return false;
        foreach (int layer in _ple.Keys) PrepareNgramStep(st, layer);
        return true;
    }

    /// <summary>The host part of a device n-gram step at position <c>st.Length - 1</c> (the id already appended): the ring holds the positions
    /// the conv reads back over, and the step's embedding row is written into its fixed device buffer.</summary>
    private void PrepareNgramStep(Qwen4DecodeState st, int layer)
    {
        IBackend be = _layerBackends[layer];
        Qwen4PleLayer ple = _ple[layer];
        Qwen4LayerState ls = st.Layers[layer];
        int position = st.Length - 1, rows = ple.HistoryRows;
        if (ls.PleRing is null)
        {
            ls.PleRing = new Tensor(new TensorShape(rows, _D), DType.F32);
            be.ResidentAllocateKv(ls.PleRing);
            ls.PleEmbedding = new Tensor(new TensorShape(1, ple.EmbedDim), DType.F32);
            be.ResidentAllocateKv(ls.PleEmbedding);
            ls.PleRingThrough = 0;
        }
        Qwen4Rows gated = ls.PleGated!;
        if (ls.PleRingThrough < gated.Count)
        {
            // The host is ahead (a prefill ran there): the ring takes the host's last rows at their slots.
            float[] ring = new float[rows * _D];
            for (int p = Math.Max(gated.First, gated.Count - rows); p < gated.Count; p++) gated.Row(p).CopyTo(ring.AsSpan(p % rows * _D, _D));
            using Tensor host = HostMath.Tensor(ring, rows, _D);
            be.CopyInto(ls.PleRing, host);
            ls.PleRingThrough = gated.Count;
        }
        if (ls.PleRingThrough != position)
            throw new InvalidOperationException($"The n-gram history holds {ls.PleRingThrough} positions; the step is at {position}.");
        using StageProfiler.Scope rowsStage = StageProfiler.Begin(be, StageName, "ple");
        float[] emb = ple.Embeddings(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(st.Ids), position, 1, be);
        using Tensor embHost = HostMath.Tensor(emb, 1, ple.EmbedDim);
        be.CopyInto(ls.PleEmbedding!, embHost);
    }

    /// <summary>The device work of the n-gram layer for one row: the key and value projections of the embedding row, then the gate and the
    /// conv, added to the stream <paramref name="x"/> (<c>[1, n, d]</c>) in place. Captured with the step.</summary>
    private void NgramStepOnDevice(Qwen4DecodeState st, int layer, Tensor x)
    {
        IBackend be = _layerBackends[layer];
        Qwen4PleLayer ple = _ple[layer];
        Qwen4LayerState ls = st.Layers[layer];
        string pp = Prefix + $"layers.{layer}.ple.";
        using StageProfiler.Scope stage = StageProfiler.Begin(be, StageName, "ple_device");
        using Tensor key = new(new TensorShape(1, _D), DType.F32);
        using Tensor value = new(new TensorShape(1, _d), DType.F32);
        be.Linear(key, ls.PleEmbedding!, _tensors[pp + "key_proj.weight"], null);
        be.Linear(value, ls.PleEmbedding!, _tensors[pp + "value_proj.weight"], null);
        be.NgramGateConvStep(x, key, value, _tensors[pp + NgramNormKey], _tensors[pp + NgramNormQuery], _tensors[pp + NgramNormConv],
            _tensors[pp + NgramTaps], ls.PleRing!, DevicePosFor(be), _n, ple.ConvKernel, ple.Dilation, _cfg.RmsNormEps);
    }

    /// <summary>After a step whose n-gram layers ran on the device: their rings now hold the step's position.</summary>
    private void CommitNgramStep(Qwen4DecodeState st)
    {
        foreach (int layer in _ple.Keys)
        {
            Qwen4LayerState ls = st.Layers[layer];
            if (ls.PleRing is not null && ls.PleRingThrough == st.Length - 1) ls.PleRingThrough = st.Length;
        }
        DeviceNgramSteps++;
    }

    /// <summary>Before the host n-gram layer runs on a sequence whose device steps ran ahead of it: the host table takes the positions the
    /// ring holds and skips the older ones, which the conv no longer reads.</summary>
    private void CatchUpNgramHost(Qwen4DecodeState st, int layer)
    {
        Qwen4LayerState ls = st.Layers[layer];
        Qwen4Rows gated = ls.PleGated!;
        if (ls.PleRing is null || ls.PleRingThrough <= gated.Count) return;
        IBackend be = _layerBackends[layer];
        int rows = (int)ls.PleRing.Shape[0], from = Math.Max(gated.Count, ls.PleRingThrough - rows);
        using Tensor copy = new(ls.PleRing.Shape, DType.F32);
        be.Scale(copy, ls.PleRing, 1f);
        ReadOnlySpan<float> ring = copy.AsReadOnlySpan<float>();
        if (from > gated.Count) gated.Skip(from - gated.Count);
        float[] add = new float[(long)(ls.PleRingThrough - from) * _D];
        for (int p = from; p < ls.PleRingThrough; p++) ring.Slice(p % rows * _D, _D).CopyTo(add.AsSpan((p - from) * _D, _D));
        gated.AddRows(add);
    }
}
