using HartsyInference.Core.IO;
using HartsyInference.Core.Tensors;

namespace HartsyInference.ModelAssets.SafeTensors;

/// <summary>Retain consecutive packed rows from interleaved tensor streams inside a fixed host budget.</summary>
internal sealed class TensorReadWindows : IDisposable
{
    private readonly Window[] _windows;
    private long _clock;
    private bool _disposed;

    internal TensorReadWindows(int bytes)
    {
        int count = bytes / ShardedSafeTensorSet.ReadChunkBytes;
        ArgumentOutOfRangeException.ThrowIfLessThan(count, 1);
        _windows = new Window[count];
    }

    /// <summary>Copy from a bounded forward read, without letting a caller borrow a replaceable window.</summary>
    internal void Read(TensorLocation tensor, IWeightByteSource source, long at, Span<byte> target, Action<long, int>? observe)
    {
        lock (_windows)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int oldest = 0;
            for (int i = 0; i < _windows.Length; i++)
            {
                ref Window item = ref _windows[i];
                long offset = at - item.Start;
                if (ReferenceEquals(item.Tensor, tensor) && offset >= 0 && offset <= item.Length - target.Length)
                {
                    item.Used = ++_clock;
                    item.Buffer!.AsReadOnlySpan<byte>().Slice((int)offset, target.Length).CopyTo(target);
                    return;
                }
                if (item.Used < _windows[oldest].Used)
                    oldest = i;
            }
            ref Window slot = ref _windows[oldest];
            slot.Buffer ??= new Tensor(new TensorShape(ShardedSafeTensorSet.ReadChunkBytes), DType.I8);
            int length = (int)Math.Min(ShardedSafeTensorSet.ReadChunkBytes, tensor.ByteLength - (at - tensor.FileOffset));
            Span<byte> data = slot.Buffer.AsSpan<byte>()[..length];
            slot.Tensor = null;
            observe?.Invoke(at, length);
            source.ReadAt(at, data);
            slot.Tensor = tensor;
            slot.Start = at;
            slot.Length = length;
            slot.Used = ++_clock;
            data[..target.Length].CopyTo(target);
        }
    }

    public void Dispose()
    {
        lock (_windows)
        {
            if (_disposed)
                return;
            _disposed = true;
            foreach (Window window in _windows)
                window.Buffer?.Dispose();
        }
    }

    private struct Window
    {
        internal Tensor? Buffer;
        internal TensorLocation? Tensor;
        internal long Start;
        internal int Length;
        internal long Used;
    }
}
