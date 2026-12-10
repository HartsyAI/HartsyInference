using System.Diagnostics;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Memory.Vram.Streaming;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Pipelines;

/// <summary>One denoiser's place on the device across a pipeline's runs: every block resident when they fit beside the run's activations,
/// otherwise a resident prefix and a streamed remainder. A fully resident denoiser is kept for the next run when the VRAM profile keeps
/// models resident; a streamed or failed one is freed whole.</summary>
/// <remarks><see cref="Open"/> a <see cref="BlockStreamingScope"/> for each denoise loop and end it with <see cref="Close"/>. When
/// <see cref="Open"/> itself throws, call <see cref="Abandon"/>.</remarks>
public sealed class DenoiserPlacement
{
    /// <summary>The host memory below which a streamed run is warned about: with less available the copies page.</summary>
    private const long LowHostMemoryBytes = 2L << 30;

    private readonly IBackend _backend;
    private readonly IStreamableDenoiser _denoiser;
    private readonly Func<IEnumerable<Tensor>> _weights;
    private readonly string _family;
    private ResidentPrefixPin _pin = new();

    /// <summary>Places <paramref name="denoiser"/>, whose every device weight is in <paramref name="weights"/>, on <paramref name="backend"/>.</summary>
    public DenoiserPlacement(IBackend backend, IStreamableDenoiser denoiser, Func<IEnumerable<Tensor>> weights, string family)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(denoiser);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentException.ThrowIfNullOrEmpty(family);
        _backend = backend;
        _denoiser = denoiser;
        _weights = weights;
        _family = family;
    }

    /// <summary>Pins the placement instead of the backend's resolved policy: <see cref="LowVramMode.ForceOn"/> streams every block,
    /// <see cref="LowVramMode.ForceOff"/> keeps them all resident. Null (the default) follows the policy.</summary>
    public LowVramMode? Mode { get; set; }

    /// <summary>The blocks the last denoise loop streamed; 0 when it ran fully resident.</summary>
    public int LastStreamedBlocks { get; private set; }

    /// <summary>The backend the placement is planned and freed on; the pipeline's own unless a test substitutes one that reports a
    /// streaming cache and a free-memory figure, which the CPU backend has neither of.</summary>
    internal IBackend? PlanningBackendOverride { get; set; }

    /// <summary>The backend the placement is planned and freed on.</summary>
    internal IBackend PlanningBackend => PlanningBackendOverride ?? _backend;

    /// <summary>Places the denoiser for one denoise loop. <paramref name="headroom"/> is the forward's activations; the streaming window is
    /// kept free only when a block streams, so a denoiser that fits beside its activations stays resident.</summary>
    public BlockStreamingScope Open(long headroom, long tokenLoad)
    {
        BlockStreamingScope scope = BlockStreamingScope.Open(new BlockStreamingOptions
        {
            Backend = PlanningBackend,
            Denoiser = _denoiser,
            ModelName = _family,
            HeadroomBytes = headroom,
            StreamingWindowBytes = StreamingWindow.Bytes(_denoiser, BlockStreamingOptions.DefaultPrefetchAhead),
            Mode = ScopeMode(headroom),
            Pin = _pin,
            TokenLoad = tokenLoad,
        });
        LastStreamedBlocks = scope.StreamedBlocks;
        if (scope.Streaming)
            LogStreamedHostMemory(scope.StreamedBlocks);
        return scope;
    }

    /// <summary>Ends a denoise loop's placement. A fully resident denoiser stays on the device when the VRAM profile keeps models resident. A
    /// streamed one is freed whole, and so is any denoiser after a failure: the prefix was sized to leave only the loop's headroom, which the
    /// decode, the next run's VAE encode and a retry all need. The free runs even when ending the placement throws.</summary>
    public void Close(BlockStreamingScope scope, bool failed)
    {
        ArgumentNullException.ThrowIfNull(scope);
        bool freeWhole = scope.Streaming || failed;
        bool keep = false;
        try
        {
            scope.Dispose();
            if (!freeWhole)
                keep = VramLevers.KeepResident(_backend);
        }
        finally
        {
            if (keep)
            {
                _pin.Resident = true;
            }
            else
            {
                try
                {
                    // The loop's device work reads the blocks, so it finishes before they are freed, also when ending the placement threw.
                    _backend.Sync();
                }
                finally
                {
                    Free();
                    if (freeWhole)
                        PlanningBackend.TrimMemoryPool();
                }
            }
        }
    }

    /// <summary>Cleans up after <see cref="Open"/> threw: there is no scope to close, but the shared weights, part of the prefix or the first
    /// streamed blocks may already be on the device.</summary>
    public void Abandon()
    {
        _denoiser.BeforeBlockForward = null;
        try
        {
            _backend.Sync();
        }
        finally
        {
            Free();
            PlanningBackend.TrimMemoryPool();
        }
    }

    /// <summary>Frees a denoiser kept from an earlier run when <paramref name="bytes"/> more do not fit beside it. Call it before uploading
    /// anything ahead of <see cref="Open"/>, which places the denoiser again.</summary>
    public void MakeRoom(long bytes)
    {
        if (!_pin.Resident)
            return;
        PlanningBackend.TrimMemoryPool();
        if (PlanningBackend.FreeMemoryBytes() < bytes)
            Free();
    }

    /// <summary>Frees every denoiser weight on the device and forgets the placement that put them there.</summary>
    public void Free()
    {
        PlanningBackend.FreeWeights(_weights());
        _pin = new ResidentPrefixPin();
    }

    /// <summary>The mode the scope is opened with: <see cref="Mode"/>, except for a denoiser left on the device by a run the scope did not
    /// size (no streaming cache, or a policy that forbids streaming). Its pin has no sized token load, so the scope would free every block
    /// and upload them again; when this run's activations fit beside it and nothing forces a stream, it stays where it is.</summary>
    private LowVramMode? ScopeMode(long headroom)
    {
        if (!_pin.Resident || _pin.PinnedBlocks >= 0)
            return Mode;
        IBackend backend = PlanningBackend;
        LowVramMode resolved = Mode ?? new VramPlanner(backend.StreamingCache, _family, backend).Mode;
        if (resolved != LowVramMode.Auto)
            return Mode;
        backend.TrimMemoryPool();
        return backend.FreeMemoryBytes() >= headroom ? LowVramMode.ForceOff : Mode;
    }

    /// <summary>One line on host memory when blocks stream. A streamed denoiser is not smaller on the host: every block stays in host RAM for
    /// the whole loop and is copied to the device each forward, so a host short of RAM pages and every step slows. The engine's host
    /// check refuses a run whose copies cannot fit before it loads; this line says what this run holds and what the machine has left.</summary>
    private void LogStreamedHostMemory(int streamedBlocks)
    {
        try
        {
            long denoiserBytes = 0;
            foreach (Tensor weight in _weights())
                denoiserBytes += weight.DType.ComputeByteCount(weight.ElementCount);
            using Process self = Process.GetCurrentProcess();
            long? available = HostMemoryInfo.AvailableBytes();
            string line = $"[VRAM] {_family}: {streamedBlocks} blocks stream from host memory. Host RAM: the DiT keeps {ByteFormat.Mb(denoiserBytes)} for the " +
                $"whole run, this process has {ByteFormat.Mb(self.PrivateMemorySize64)} committed, and " +
                $"{(available is long free ? ByteFormat.Mb(free) : "an unknown amount")} is available on the machine.";
            if (available is long left && left < LowHostMemoryBytes)
                Logs.Warning(line + " That is too little: the streamed copies will page and every step will be slow.");
            else
                Logs.Info(line);
        }
        catch (Exception probe)
        {
            // A diagnostic line must not fail the run it describes.
            Logs.Debug($"{_family}: host memory could not be read: {probe.Message}");
        }
    }
}
