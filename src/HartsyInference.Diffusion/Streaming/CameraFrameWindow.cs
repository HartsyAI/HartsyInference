using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers.DiTBlocks;

namespace HartsyInference.Diffusion.Streaming;

/// <summary>What a frame-by-frame world model remembers: the self-attention keys and values and the camera of up to <see cref="MaxFrames"/>
/// frames, the stream's first <see cref="SinkFrames"/> for good and the newest after them. A frame's position in the attention is its slot here,
/// which changes as the window slides, so the keys and values are kept before any rotation or camera transform.</summary>
/// <remarks>The oldest frame leaves when a new one arrives (<see cref="Admit"/>), before that frame's pass. A forward that fails may leave the new
/// frame half written: start a new stream then.</remarks>
public sealed class CameraFrameWindow : IDisposable
{
    private readonly FrameCamera?[] _cameras;

    /// <summary>An empty window over <paramref name="layers"/> layers that holds its keys and values in <paramref name="storage"/> (null: as written).</summary>
    public CameraFrameWindow(IBackend backend, int layers, int maxFrames, int sinkFrames, DType? storage = null)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(sinkFrames);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(sinkFrames, maxFrames);
        SinkFrames = sinkFrames;
        Keys = new FrameKvCache(backend, layers, maxFrames, storage: storage);
        _cameras = new FrameCamera?[maxFrames];
    }

    /// <summary>Frames the window can hold.</summary>
    public int MaxFrames => _cameras.Length;

    /// <summary>The stream's first frames that never leave.</summary>
    public int SinkFrames { get; }

    /// <summary>Frames the window holds.</summary>
    public int Length { get; private set; }

    /// <summary>Frames of the stream the window has seen: the index of the next new one.</summary>
    public int End { get; private set; }

    /// <summary>The keys and values, by layer and slot.</summary>
    internal FrameKvCache Keys { get; }

    /// <summary>The camera in <paramref name="slot"/>.</summary>
    internal FrameCamera Camera(int slot) => _cameras[slot] ?? throw new InvalidOperationException($"Slot {slot} holds no camera.");

    /// <summary>Makes room for the frames <paramref name="firstFrame"/> onwards, one per camera, and returns the slot of the first. They are the newest
    /// frames of the stream, some or all of which the window may already hold from an earlier pass; those keep their slots.</summary>
    /// <exception cref="ArgumentException">The frames are not the stream's newest, or too many for the window to take at once.</exception>
    public int Admit(int firstFrame, IReadOnlyList<FrameCamera> cameras)
    {
        ArgumentNullException.ThrowIfNull(cameras);
        int frames = cameras.Count, end = firstFrame + frames, arriving = end - End;
        if (frames < 1 || frames > MaxFrames - SinkFrames)
            throw new ArgumentException($"A pass takes 1 to {MaxFrames - SinkFrames} frames in this window; got {frames}.", nameof(cameras));
        if (firstFrame < 0 || firstFrame > End || arriving < 0)
            throw new ArgumentException($"Frames {firstFrame} to {end - 1} do not continue a stream of {End} frames.", nameof(firstFrame));

        int leaving = Length + arriving - MaxFrames;
        if (leaving > 0)
        {
            Keys.DropFrames(SinkFrames, leaving);
            Array.Copy(_cameras, SinkFrames + leaving, _cameras, SinkFrames, Length - SinkFrames - leaving);
            Length -= leaving;
        }
        Length += arriving;
        End = end;
        int slot = Length - frames;
        for (int f = 0; f < frames; f++) _cameras[slot + f] = cameras[f];
        return slot;
    }

    /// <inheritdoc/>
    public void Dispose() => Keys.Dispose();
}
