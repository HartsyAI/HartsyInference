using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Models.Vae;

/// <summary>Per-conv temporal cache for streaming Wan2.2 VAE decode (the <c>feat_cache</c> / <c>feat_idx</c> machine from <c>vae2_2.py</c>). The decode driver processes one latent frame per call; each <c>CausalConv3d</c> stashes the last <c>CACHE_T=2</c> frames of its input here so the next frame's causal convolution sees real left-context instead of zero padding — giving temporal continuity across the per-frame chunks without ever materializing the whole clip.
///
/// <para>Slots are addressed by forward-traversal order (auto-sized on the first frame): call <see cref="NewFrame"/> before each latent frame, then <see cref="StepConv"/> / <see cref="StepTimeConv"/> in the exact same order every frame. A slot holds <c>null</c> (unused), the <see cref="_repMarker"/> sentinel (Resample temporal first-chunk), or a Tensor (the cached frames).</para></summary>
public sealed unsafe class Wan22StreamCache : IDisposable
{
    private const int CacheT = 2;
    /// <summary>Sentinel marking a Resample temporal slot that has been initialized but not yet cached (the upstream "Rep" string).</summary>
    private static readonly object _repMarker = new();

    private readonly List<object?> _slots = new();
    private int _idx;
    private int _disposed;
    private bool _last;

    internal bool OffloadHistory { get; init; }

    internal void NewFrame(bool last)
    {
        _last = last;
        _idx = 0;
    }

    /// <summary>Resets the slot index — call once before decoding each latent frame.</summary>
    public void NewFrame() => NewFrame(false);

    private int Next()
    {
        int idx = _idx++;
        while (_slots.Count <= idx) _slots.Add(null);
        return idx;
    }

    /// <summary>Standard residual/decoder/head <c>CausalConv3d</c>: returns the previous frame's cache (to feed <c>conv.Forward(x, cache)</c>, then dispose it) and stashes this frame's last frames. Returns null on the first frame (zero-pad).</summary>
    public Tensor? StepConv(IBackend backend, Tensor convInput)
    {
        int idx = Next();
        return Update(backend, convInput, idx);
    }

    /// <summary>Downsample3d temporal <c>time_conv</c> (the ENCODE direction). Returns <c>skip:true</c> on the first
    /// chunk, where the reference stores the chunk and returns it untouched rather than convolving it; afterwards
    /// returns the previous chunk's LAST frame, which the caller concatenates in front of this chunk before the
    /// stride-2 conv. That concatenation — not a left pad — is what keeps the stride grid phased on the reference's
    /// windows.</summary>
    public (bool Skip, Tensor? PrevLast) StepDownTimeConv(IBackend backend, Tensor convInput)
    {
        int idx = Next();
        Tensor? prev = _slots[idx] as Tensor;
        Tensor last = Vae3dLayout.SliceFrames(backend, convInput, FramesOf(convInput) - 1, 1);
        _slots[idx] = last;
        if (prev is null) return (true, null);
        return (false, prev);   // caller disposes
    }

    /// <summary>Resample temporal <c>time_conv</c>: on the first frame, marks the slot "Rep" and returns <c>(skip:true)</c> so the caller skips the temporal conv entirely (image / first chunk). Afterwards returns the cache (or null when transitioning from "Rep") to feed <c>time_conv.Forward(x, cache)</c>.</summary>
    public (bool Skip, Tensor? Cache) StepTimeConv(IBackend backend, Tensor convInput)
    {
        int idx = Next();
        object? slot = _slots[idx];
        if (slot is null)
        {
            _slots[idx] = _repMarker;
            return (true, null);
        }

        return (false, Update(backend, convInput, idx));
    }

    private Tensor? Update(IBackend backend, Tensor input, int idx)
    {
        Tensor? previous = _slots[idx] as Tensor;
        if (_last)
        {
            _slots[idx] = null;
            return previous;
        }

        int avail = Math.Min(CacheT, FramesOf(input));
        Tensor history = Vae3dLayout.SliceFrames(backend, input, FramesOf(input) - avail, avail);
        try
        {
            if (avail < CacheT && _slots[idx] is not null)
            {
                Tensor merged = previous is null
                    ? Vae3dLayout.PrependZeroFrame(backend, history)
                    : Vae3dLayout.PrependLastFrameOf(backend, previous, history);
                history.Dispose();
                history = merged;
            }
            if (OffloadHistory)
                backend.OffloadActivation(history);
            _slots[idx] = history;
            return previous;
        }
        catch
        {
            history.Dispose();
            throw;
        }
    }

    private static int FramesOf(Tensor t) => (int)t.Shape[2];

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        foreach (object? s in _slots) (s as Tensor)?.Dispose();
        _slots.Clear();
        GC.SuppressFinalize(this);
    }
}
