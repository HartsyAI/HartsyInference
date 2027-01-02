using System.Numerics;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.Generation.Speculation;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Inkling2;

/// <summary>Each virtual layer has private K/V pages and four causal histories. Local layers reuse old pages.</summary>
internal sealed class Inkling2Sequence : ISequenceState, ISpeculativeDraftProvider
{
    internal const int DraftLimit = 8;
    private readonly Visit[] _visits;
    private bool _disposed;

    private readonly int _chunkSize;

    internal Inkling2Sequence(Inkling2Config config, int capacity, int loops, int chunkSize)
    {
        if (capacity < 1) throw new ArgumentOutOfRangeException(nameof(capacity));
        Config = config;
        Capacity = Math.Min(capacity, config.MaxContext);
        Loops = loops;
        _chunkSize = chunkSize;
        _visits = new Visit[config.Visits(loops)];
        for (int slot = 0; slot < _visits.Length; slot++)
        {
            int layer = slot < config.Sliding.Length ? slot : config.CoreStart + (slot - config.Sliding.Length) % (config.CoreEnd - config.CoreStart);
            _visits[slot] = new Visit(config, config.Sliding[layer], Capacity, chunkSize);
        }
    }

    internal Inkling2Config Config { get; }
    internal int Loops { get; }
    internal IInkling2Draft? Draft { get; set; }
    public string Name => "Inkling 2 DSpark";

    public int[] Propose(int[] promptIds, IReadOnlyList<int> generated, int maxDraftLen) =>
        Draft!.Propose(generated[^1], Math.Min(maxDraftLen, Draft.BlockSize - 1));
    internal Visit this[int slot] => _visits[slot];
    public int Length { get; private set; }
    public int Capacity { get; }
    public int MaxRollback { get; private set; }

    internal void Check(int start, int count)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (start != Length || count <= 0 || count > Capacity - start)
            throw new ArgumentException($"Inkling 2 cannot append {count} tokens at {start} to a sequence of length {Length}, capacity {Capacity}.");
    }

    internal void Commit(int count)
    {
        Length += count;
        MaxRollback = Math.Min(MaxRollback + count, DraftLimit);
    }

    /// <summary>Continued prefill spanning multiple chunks can wrap local K/V and advance both convolution buffers.
    /// Save the parts of the old prefix it could overwrite. Initial prefill and single-chunk decode need no copies.</summary>
    internal IDisposable? ProtectPrefix(int count)
    {
        if (Length == 0 || count <= _chunkSize) return null;
        PrefixBackup backup = new(this, Length);
        try
        {
            foreach (Visit visit in _visits) visit.Save(backup, Length, count);
            Draft?.SavePrefix(backup, count);
            return backup;
        }
        catch
        {
            backup.Dispose();
            throw;
        }
    }

    public void Truncate(int newLength)
    {
        if (newLength == 0)
        {
            Reset();
            return;
        }
        if (newLength < Length - MaxRollback || newLength > Length) throw new ArgumentOutOfRangeException(nameof(newLength));
        int removed = Length - newLength;
        if (removed == 0) return;
        Draft?.Truncate(newLength);
        foreach (Visit visit in _visits) visit.Rewind(removed);
        Length = newLength;
        MaxRollback -= removed;
    }

    public void Reset()
    {
        Draft?.Truncate(0);
        Length = MaxRollback = 0;
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        Draft?.Dispose();
        Draft = null;
        foreach (Visit visit in _visits) visit.Dispose();
    }

    internal sealed class PrefixBackup(Inkling2Sequence sequence, int originalLength) : IDisposable
    {
        private readonly List<(Tensor Saved, Tensor Destination)> _copies = [];
        private Action? _rollback;

        internal void OnRollback(Action restore) => _rollback += restore;

        internal void Save(Tensor source, Tensor destination)
        {
            Tensor saved = new(source.Shape, DType.F32);
            _copies.Add((saved, destination));
            source.AsReadOnlySpan<float>().CopyTo(saved.AsSpan<float>());
        }

        public void Dispose()
        {
            bool restore = sequence.Length == originalLength;
            foreach ((Tensor saved, Tensor destination) in _copies)
            {
                if (restore) saved.AsReadOnlySpan<float>().CopyTo(destination.AsSpan<float>());
                saved.Dispose();
            }
            if (restore) _rollback?.Invoke();
        }
    }

    /// <summary>K/V pages are allocated on demand. A second convolution buffer keeps committed history intact until the chunk succeeds.</summary>
    internal sealed class Visit : IDisposable
    {
        private const int Page = 64;
        private readonly int _width;
        private readonly int _limit;
        private readonly int _kv;
        private readonly int _hidden;
        private readonly int _history;
        private readonly List<Tensor> _pages = [];
        private Tensor _past;
        private Tensor _next;

        internal Visit(Inkling2Config config, bool sliding, int capacity, int chunkSize = Inkling2Transformer.HostChunkSize)
        {
            _width = checked(2 * config.KvWidth);
            _limit = sliding ? Math.Min(capacity, checked(config.Window + chunkSize + DraftLimit)) : capacity;
            _kv = config.KvWidth;
            _hidden = config.HiddenSize;
            _history = config.ConvSize - 1 + DraftLimit;
            TensorShape shape = new(_history, _width + 2 * config.HiddenSize);
            _past = new Tensor(shape, DType.F32);
            _next = new Tensor(shape, DType.F32);
        }

        internal void Advance() => (_past, _next) = (_next, _past);

        internal void Save(PrefixBackup backup, int start, int count)
        {
            // A failed call may leave either convolution buffer active.
            backup.Save(_past, _past);
            backup.Save(_past, _next);
            SavePages(backup, start, count);
        }

        internal void SavePages(PrefixBackup backup, int start, int count)
        {
            if (start + count <= _limit) return;
            foreach (Tensor page in _pages) backup.Save(page, page);
        }

        internal void Rewind(int count)
        {
            Shift(0, _kv);
            Shift(_kv, _kv);
            Shift(_width, _hidden);
            Shift(_width + _hidden, _hidden);

            void Shift(int offset, int channels)
            {
                Span<float> part = _past.AsSpan<float>().Slice(offset * _history, _history * channels);
                part[..^(count * channels)].CopyTo(part[(count * channels)..]);
            }
        }

        internal Span<float> Append(int position)
        {
            int offset = position % _limit;
            if (offset / Page == _pages.Count)
                _pages.Add(new Tensor(new TensorShape(Math.Min(Page, _limit - offset), _width), DType.F32));
            return _pages[offset / Page].AsSpan<float>().Slice(offset % Page * _width, _width);
        }

        internal ReadOnlySpan<float> Read(int position, int channel, int width)
        {
            int offset = position % _limit;
            return _pages[offset / Page].AsReadOnlySpan<float>().Slice(offset % Page * _width + channel, width);
        }

        /// <summary>Contiguous K/V rows from a position up to the physical page edge or ring wrap.</summary>
        internal ReadOnlySpan<float> ReadPage(int position, out int rows)
        {
            int offset = position % _limit, skip = offset % Page;
            Tensor page = _pages[offset / Page];
            rows = (int)page.Shape[0] - skip;
            return page.AsReadOnlySpan<float>()[(skip * _width)..];
        }

        /// <summary>Stage the chronological key and value rows, including partial pages and local ring wraps.</summary>
        internal void CopyHistory(int first, int count, Span<float> target, CancellationToken cancel)
        {
            for (int row = 0; row < count;)
            {
                cancel.ThrowIfCancellationRequested();
                ReadOnlySpan<float> page = ReadPage(first + row, out int available);
                int take = Math.Min(available, count - row);
                page[..(take * _width)].CopyTo(target[(row * _width)..]);
                row += take;
            }
        }

        /// <summary>GGUF stores static taps oldest first. The projected per-head taps are in lag order, starting at the current token.</summary>
        internal void Convolve(Tensor input, Tensor kernel, Tensor? taps, int start, int channelOffset, int headDim)
        {
            int channels = (int)input.Shape[1], rows = (int)input.Shape[0], size = (int)kernel.Shape[1];
            int history = _history, group = taps is null ? channels : headDim, heads = channels / group;
            int offset = channelOffset * history;
            ReadOnlySpan<float> weights = kernel.AsReadOnlySpan<float>();
            ReadOnlySpan<float> dynamicTaps = taps is null ? default : taps.AsReadOnlySpan<float>();
            Span<float> data = input.AsSpan<float>();
            ReadOnlySpan<float> past = _past.AsReadOnlySpan<float>().Slice(offset, history * channels);
            Span<float> next = _next.AsSpan<float>().Slice(offset, history * channels);
            int kept = Math.Max(0, history - rows);
            if (kept > 0) past[(rows * channels)..].CopyTo(next);
            data[^((history - kept) * channels)..].CopyTo(next[(kept * channels)..]);
            float scale = 1f / MathF.Sqrt((taps is null ? 1 : 2) * size + 1);
            // Transpose once per prefill so a vector covers adjacent channels at the same lag.
            int width = Vector<float>.Count;
            using Tensor? packed = Vector.IsHardwareAccelerated && rows >= 8 && group >= width
                ? new Tensor(new TensorShape(size, channels), DType.F32) : null;
            Span<float> byLag = packed is null ? default : packed.AsSpan<float>();
            if (packed is not null)
            {
                for (int lag = 0; lag < size; lag++)
                    for (int i = 0; i < channels; i++)
                        byLag[lag * channels + i] = weights[i * size + size - 1 - lag];
            }
            // Reverse traversal keeps all earlier inputs raw until their last use.
            for (int row = rows - 1; row >= 0; row--)
            {
                int lags = Math.Min(size, start + row + 1);
                for (int head = 0; head < heads; head++)
                {
                    int dynamicOffset = (row * heads + head) * size;
                    int i = head * group, end = i + group;
                    if (packed is not null)
                    {
                        for (; i <= end - width; i += width)
                        {
                            Span<float> target = data[(row * channels + i)..];
                            Vector<float> sum = new(target);
                            for (int lag = 0; lag < lags; lag++)
                            {
                                int index = row - lag;
                                ReadOnlySpan<float> source = index >= 0 ? data[(index * channels + i)..]
                                    : past[((history + index) * channels + i)..];
                                Vector<float> tap = new(byLag[(lag * channels + i)..]);
                                if (taps is not null) tap += new Vector<float>(dynamicTaps[dynamicOffset + lag]);
                                sum += new Vector<float>(source) * tap;
                            }
                            (sum * scale).CopyTo(target);
                        }
                    }
                    // Short chunks and each head's tail retain the channel-major scalar path.
                    for (; i < end; i++)
                    {
                        float sum = data[row * channels + i];
                        for (int lag = 0; lag < lags; lag++)
                        {
                            int index = row - lag;
                            float x = index >= 0 ? data[index * channels + i] : past[(history + index) * channels + i];
                            float tap = weights[i * size + size - 1 - lag];
                            if (taps is not null) tap += dynamicTaps[dynamicOffset + lag];
                            sum += x * tap;
                        }
                        data[row * channels + i] = sum * scale;
                    }
                }
            }
        }

        public void Dispose()
        {
            foreach (Tensor page in _pages) page.Dispose();
            _past.Dispose();
            _next.Dispose();
        }
    }
}
