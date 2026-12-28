using System.Runtime.CompilerServices;
using HartsyInference.Core.Backends;

namespace HartsyInference.Engine.Services;

/// <summary>A backend owns a single capture stream even when different devices or model slots
/// may run concurrently. Take this after the pipeline lock and before checking free memory.</summary>
internal sealed class MeshDeviceLease : IDisposable
{
    private static readonly ConditionalWeakTable<IBackend, SemaphoreSlim> Streams = new();
    private readonly SemaphoreSlim _stream;
    private IDisposable? _device;

    private MeshDeviceLease(SemaphoreSlim stream, IDisposable device)
    {
        _stream = stream;
        _device = device;
    }

    public static IDisposable Acquire(IBackend backend, CancellationToken cancel)
    {
        cancel.ThrowIfCancellationRequested();
        if (!backend.Device.IsGpu || !backend.StepGraphSupported) return DeviceGate.Acquire(backend, cancel);
        // The same-GPU concurrency opt-in permits independent backends, never two captures
        // on the same stream. The ordinal gate stays innermost, as on other generation paths.
        SemaphoreSlim stream = Streams.GetValue(backend, static _ => new SemaphoreSlim(1, 1));
        stream.Wait(cancel);
        try
        {
            return new MeshDeviceLease(stream, DeviceGate.Acquire(backend, cancel));
        }
        catch
        {
            stream.Release();
            throw;
        }
    }

    public void Dispose()
    {
        IDisposable? device = Interlocked.Exchange(ref _device, null);
        if (device is null) return;
        try { device.Dispose(); }
        finally { _stream.Release(); }
    }
}
