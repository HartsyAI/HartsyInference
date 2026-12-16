using HartsyInference.Core.Backends;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Ssm;

// The trunk as a denoiser runs it: one complete sequence a call, every row seeing every other, nothing carried between calls.
public sealed unsafe partial class Qwen35Model
{
    /// <summary>What every call over one sequence length shares: the rotary rows, the index that reverses the rows and the layers' learned memories. Make one for a length and
    /// reuse it for every denoising step.</summary>
    public sealed class WholeSequence : IDisposable
    {
        internal WholeSequence(int length, int memoryStart, Tensor cos, Tensor sin, Tensor reversed, IReadOnlyDictionary<int, (Tensor Key, Tensor Value, float Scale)> memories,
            IReadOnlyDictionary<int, Tensor> unread)
        {
            Length = length;
            MemoryStart = memoryStart;
            Cos = cos;
            Sin = sin;
            Reversed = reversed;
            Memories = memories;
            Unread = unread;
        }

        /// <summary>Rows of the sequence.</summary>
        public int Length { get; }

        internal int MemoryStart { get; }

        internal Tensor Cos { get; }

        internal Tensor Sin { get; }

        internal Tensor Reversed { get; }

        internal IReadOnlyDictionary<int, (Tensor Key, Tensor Value, float Scale)> Memories { get; }

        /// <summary>Zeros for the rows that read no memory, <c>[1, MemoryStart, width]</c> by width.</summary>
        internal IReadOnlyDictionary<int, Tensor> Unread { get; }

        public void Dispose()
        {
            Cos.Dispose();
            Sin.Dispose();
            Reversed.Dispose();
            foreach ((Tensor key, Tensor value, _) in Memories.Values)
            {
                key.Dispose();
                value.Dispose();
            }
            foreach (Tensor zeros in Unread.Values) zeros.Dispose();
        }
    }

    /// <summary>Prepares calls of <see cref="ForwardWholeSequence"/> over <paramref name="length"/> rows.</summary>
    /// <param name="memories">Learned rows by layer index, or null.</param>
    /// <param name="memoryStart">The first row that reads a layer's memory; the rows before it do not.</param>
    public WholeSequence PrepareWholeSequence(int length, IReadOnlyDictionary<int, LayerMemory>? memories = null, int memoryStart = 0)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        ArgumentOutOfRangeException.ThrowIfNegative(memoryStart);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(memoryStart, length);
        Dictionary<int, (Tensor, Tensor, float)> heads = [];
        Dictionary<int, Tensor> unread = [];
        if (memories is not null)
        {
            foreach ((int layer, LayerMemory memory) in memories)
            {
                int count = _isLinear[layer] ? NumKHeads : NumHeads, width = _isLinear[layer] ? HeadKDim : AttnHeadDim;
                if (memoryStart > 0 && !unread.ContainsKey(count * width))
                {
                    Tensor zeros = new(new TensorShape(1, memoryStart, count * width), DType.F32);
                    zeros.AsSpan<float>().Clear();
                    unread[count * width] = zeros;
                }
                heads[layer] = (HeadMajor(memory.Key, count, width), HeadMajor(memory.Value, count, width), memory.Scale);
            }
        }
        Tensor cos = new(new TensorShape(1, length, AttnHeadDim), DType.F32), sin = new(new TensorShape(1, length, AttnHeadDim), DType.F32);
        cos.AsSpan<float>().Clear();
        sin.AsSpan<float>().Clear();
        BuildRope(cos, sin, length, 0, AttnHeadDim, RotaryDim, RopeTheta);
        int[] reversed = new int[length];
        for (int i = 0; i < length; i++) reversed[i] = length - 1 - i;
        return new WholeSequence(length, memoryStart, cos, sin, IndexTensor.Rows(reversed), heads, unread);
    }

    /// <summary>Runs <paramref name="rows"/> (<c>[1, length, DModel]</c>, taken over) through every layer as one complete sequence and returns the final-norm hidden state
    /// <c>[1, length, DModel]</c> (caller owns), left on the backend. The attention layers are not causal, the Gated DeltaNet layers scan forwards on even layer indices and
    /// backwards on odd ones, and every one starts from a zero state. The model's carried state is neither read nor changed.</summary>
    public Tensor ForwardWholeSequence(IBackend backend, Tensor rows, WholeSequence sequence)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(rows);
        ArgumentNullException.ThrowIfNull(sequence);
        if (_loop is not null || _injection is not null || _isMoe) throw new NotSupportedException("A looped or mixture-of-experts model has no whole-sequence pass.");
        int seq = sequence.Length;
        if (rows.Shape.Rank != 3 || rows.Shape[0] != 1 || rows.Shape[1] != seq || rows.Shape[2] != DModel)
        {
            throw new ArgumentException($"The rows are {rows.Shape}; this pass takes [1, {seq}, {DModel}].", nameof(rows));
        }
        TensorShape flat = new(1, seq, DModel);
        Tensor h = rows;
        for (int i = 0; i < NumLayers; i++)
        {
            bool remembers = sequence.Memories.TryGetValue(i, out (Tensor Key, Tensor Value, float Scale) memory);
            using WholeSequenceTap tap = new(remembers);
            Tensor mixed = _isLinear[i] ? ScanWhole(backend, h, i, sequence, tap) : FullAttnCore(backend, h, i, seq, sequence.Cos, sequence.Sin, tap);
            if (remembers)
            {
                Tensor read = ReadMemory(backend, tap.Query!, memory.Key, memory.Value, sequence);
                Tensor sum = new(flat, DType.F32);
                backend.AffineMix(sum, mixed, read, 1f, memory.Scale);
                mixed.Dispose(); read.Dispose();
                mixed = sum;
            }
            Tensor afterMixer = new(flat, DType.F32);
            backend.Add(afterMixer, h, mixed);
            h.Dispose(); mixed.Dispose();
            Tensor feedForward;
            using (Tensor normed = new(flat, DType.F32))
            {
                backend.RmsNorm(normed, afterMixer, W($"blk.{i}.post_attention_norm.weight"), Eps);
                feedForward = Ffn(backend, normed, $"blk.{i}", i, seq);
            }
            h = new Tensor(flat, DType.F32);
            backend.Add(h, afterMixer, feedForward);
            afterMixer.Dispose(); feedForward.Dispose();
        }
        Tensor output = new(flat, DType.F32);
        backend.RmsNorm(output, h, W("output_norm.weight"), Eps);
        h.Dispose();
        return output;
    }

    /// <summary>One Gated DeltaNet sublayer over the whole sequence from a zero state, backwards on an odd layer.</summary>
    private Tensor ScanWhole(IBackend backend, Tensor h, int i, WholeSequence sequence, WholeSequenceTap tap)
    {
        bool backwards = i % 2 != 0;
        TensorShape flat = h.Shape;
        using Tensor history = new(new TensorShape((ConvKernel - 1) * ConvDim), DType.F32), state = new(new TensorShape(NumVHeads * HeadVDim * HeadVDim), DType.F32);
        history.AsSpan<float>().Clear();
        state.AsSpan<float>().Clear();
        if (!backwards) return LinearAttnCore(backend, h, i, sequence.Length, history, state, tap);
        using Tensor turned = new(flat, DType.F32);
        backend.GatherRows(turned, h, sequence.Reversed);
        using Tensor scanned = LinearAttnCore(backend, turned, i, sequence.Length, history, state, tap);
        Tensor output = new(flat, DType.F32);
        backend.GatherRows(output, scanned, sequence.Reversed);
        tap.Reverse(backend, sequence.Reversed);
        return output;
    }

    /// <summary>Attends every row's query to a layer's learned rows; the rows before <see cref="WholeSequence.MemoryStart"/> get zeros.</summary>
    private static Tensor ReadMemory(IBackend backend, Tensor query, Tensor key, Tensor value, WholeSequence sequence)
    {
        int first = sequence.MemoryStart, seq = (int)query.Shape[1], heads = (int)key.Shape[1], width = (int)key.Shape[3], flat = heads * width, count = seq - first;
        using Tensor reading = new(new TensorShape(count, flat), DType.F32);
        backend.SliceRows(reading, query, first);
        using Tensor q = reading.IntoShape(new TensorShape(1, count, heads, width));
        Tensor headMajor = new(new TensorShape(1, heads, count, width), DType.F32);
        backend.Permute0213(headMajor, q, count, heads, width);
        // The learned rows stay for the next step; only the query goes.
        using Tensor attended = AttentionLayer.Shared(heads, width, computeDType: DType.F32).AttendHeadMajorOperands(backend, headMajor, key, value, default, OperandOwnership.Query);
        Tensor read = new(new TensorShape(1, count, flat), DType.F32);
        backend.Permute0213(read, attended, heads, count, width);
        if (first == 0) return read;
        Tensor all = new(new TensorShape(1, seq, flat), DType.F32);
        backend.Concat(all, [sequence.Unread[flat], read], 1);
        read.Dispose();
        return all;
    }

    private static Tensor HeadMajor(Tensor rows, int heads, int width)
    {
        if (rows.Shape.Rank != 2 || rows.Shape[1] != (long)heads * width) throw new ArgumentException($"A layer's learned rows are {rows.Shape}; its query is {heads} heads of {width}.");
        int count = (int)rows.Shape[0];
        using Tensor plain = rows.CastTo(DType.F32);
        Tensor output = new(new TensorShape(1, heads, count, width), DType.F32);
        ReadOnlySpan<float> source = plain.AsReadOnlySpan<float>();
        Span<float> target = output.AsSpan<float>();
        for (int h = 0; h < heads; h++)
        {
            for (int r = 0; r < count; r++) source.Slice((r * heads + h) * width, width).CopyTo(target[((h * count + r) * width)..]);
        }
        return output;
    }

    /// <summary>Keeps the query of one mixer, <c>[1, seq, heads * width]</c>, when its layer has learned rows to read with it.</summary>
    private sealed class WholeSequenceTap(bool wanted) : IDisposable
    {
        public Tensor? Query { get; private set; }

        /// <summary>The normed and rotated query of an attention layer.</summary>
        public void TakeQuery(IBackend backend, Tensor query, int seq, int heads, int width)
        {
            if (!wanted) return;
            Query = new Tensor(new TensorShape(1, seq, heads * width), DType.F32);
            backend.SliceRows(Query, query, 0);
        }

        /// <summary>The query of a Gated DeltaNet layer after its causal convolution and SiLU, before the L2 norm that the recurrence applies.</summary>
        public void TakeLinearQuery(IBackend backend, Tensor mixed, Tensor taps, int seq, int heads, int width, int kernel)
        {
            if (!wanted) return;
            int flat = heads * width;
            using Tensor query = new(new TensorShape(1, seq, flat), DType.F32), channels = new(new TensorShape(1, flat, seq), DType.F32),
                filtered = new(new TensorShape(1, flat, seq), DType.F32), active = new(new TensorShape(1, flat, seq), DType.F32),
                weight = new(new TensorShape(flat, 1, kernel), DType.F32);
            taps.AsReadOnlySpan<float>()[..(flat * kernel)].CopyTo(weight.AsSpan<float>());
            backend.SliceLastDim(query, mixed, 0);
            backend.Transpose2D(channels, query, seq, flat);
            backend.Conv1d(filtered, channels, weight, null, 1, kernel - 1, 0, 1, flat);
            backend.Silu(active, filtered);
            Query = new Tensor(new TensorShape(1, seq, flat), DType.F32);
            backend.Transpose2D(Query, active, flat, seq);
        }

        /// <summary>Puts the query of a backwards scan in the sequence's order.</summary>
        public void Reverse(IBackend backend, Tensor reversed)
        {
            if (Query is null) return;
            Tensor forwards = new(Query.Shape, DType.F32);
            backend.GatherRows(forwards, Query, reversed);
            Query.Dispose();
            Query = forwards;
        }

        public void Dispose() => Query?.Dispose();
    }
}
