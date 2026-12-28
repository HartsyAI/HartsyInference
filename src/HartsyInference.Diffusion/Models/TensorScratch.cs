using System.Runtime.ExceptionServices;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models;

/// <summary>Tracks owned intermediates until their last read, releasing any still held on an early exit or failure.</summary>
internal class TensorScratch(int capacity = 0) : IDisposable
{
    private readonly List<Tensor> _tensors = new(capacity);

    /// <summary>A new tracked F32 tensor.</summary>
    public Tensor New(params long[] dims) => Track(new Tensor(new TensorShape(dims), DType.F32));

    /// <summary>A new tracked F32 tensor of <paramref name="shape"/>.</summary>
    public Tensor New(TensorShape shape) => Track(new Tensor(shape, DType.F32));

    /// <summary>A new tracked tensor of <paramref name="shape"/> and <paramref name="dtype"/>.</summary>
    public Tensor New(TensorShape shape, DType dtype) => Track(new Tensor(shape, dtype));

    /// <summary>Tracks <paramref name="tensor"/>, which this scope now owns.</summary>
    public Tensor Track(Tensor tensor)
    {
        _tensors.Add(tensor);
        return tensor;
    }

    /// <summary>Disposes a tracked tensor now.</summary>
    public void Release(Tensor tensor)
    {
        int index = _tensors.LastIndexOf(tensor);
        if (index < 0)
            throw new InvalidOperationException("Released a tensor this scope does not own.");
        _tensors.RemoveAt(index);
        tensor.Dispose();
    }

    /// <summary>Hands a tracked tensor to the caller, who disposes it.</summary>
    public Tensor Detach(Tensor tensor)
    {
        int index = _tensors.LastIndexOf(tensor);
        if (index < 0)
            throw new InvalidOperationException("Detached a tensor this scope does not own.");
        _tensors.RemoveAt(index);
        return tensor;
    }

    /// <inheritdoc />
    public void Dispose()
    {
        Exception? first = null;
        foreach (Tensor tensor in _tensors)
        {
            try { tensor.Dispose(); }
            catch (Exception error) { first ??= error; }
        }
        _tensors.Clear();
        if (first is not null) ExceptionDispatchInfo.Throw(first);
    }
}
