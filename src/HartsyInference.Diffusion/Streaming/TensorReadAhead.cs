using System.Runtime.ExceptionServices;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Streaming;

/// <summary>One host read in flight. A single consumer issues requests, takes ownership of results and disposes the worker.</summary>
internal sealed class TensorReadAhead<TKey> : IDisposable where TKey : struct, IEquatable<TKey>
{
    private readonly Func<TKey, Tensor> _read;
    private readonly AutoResetEvent _requested = new(false);
    private readonly AutoResetEvent _completed = new(false);
    private readonly Thread _worker;
    private TKey _key;
    private Tensor? _result;
    private ExceptionDispatchInfo? _failure;
    private int _disposed;

    internal TensorReadAhead(Func<TKey, Tensor> read)
    {
        ArgumentNullException.ThrowIfNull(read);
        _read = read;
        _worker = new Thread(Run) { IsBackground = true, Name = "Hartsy weight read-ahead" };
        _worker.Start();
    }

    /// <summary>True from submission until the consumer takes the result.</summary>
    internal bool Pending { get; private set; }

    /// <summary>Begin one read. The source must stay alive until the worker is disposed.</summary>
    internal void Start(TKey key)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (Pending)
            throw new InvalidOperationException("Take the outstanding weight before starting another read.");
        _key = key;
        Pending = true;
        _requested.Set();
    }

    /// <summary>Return the owned result or propagate the original read error on the consumer thread.</summary>
    internal Tensor Take(TKey key)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!Pending || !key.Equals(_key))
            throw new InvalidOperationException("The pending weight does not match the requested projection.");
        _completed.WaitOne();
        Pending = false;
        _key = default;
        ExceptionDispatchInfo? failure = _failure;
        _failure = null;
        failure?.Throw();
        Tensor tensor = _result ?? throw new InvalidOperationException("Weight reader returned no tensor.");
        _result = null;
        return tensor;
    }

    private void Run()
    {
        while (true)
        {
            _requested.WaitOne();
            if (Volatile.Read(ref _disposed) != 0)
                return;
            try
            {
                _result = _read(_key);
            }
            catch (Exception error)
            {
                _failure = ExceptionDispatchInfo.Capture(error);
            }
            _completed.Set();
        }
    }

    /// <summary>Join the reader before releasing the source and discard any unclaimed tensor.</summary>
    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        _requested.Set();
        _worker.Join();
        _result?.Dispose();
        _result = null;
        _requested.Dispose();
        _completed.Dispose();
    }
}
