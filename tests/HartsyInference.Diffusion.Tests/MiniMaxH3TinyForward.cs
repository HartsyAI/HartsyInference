using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Tests.Duo;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The routes a plain MiniMax-H3 forward can take, each on the tiny two-block model with random weights.</summary>
public enum MiniMaxH3TinyRoute
{
    /// <summary>Unchunked attention and MLP, one timestep row per segment.</summary>
    Dense,

    /// <summary>Unchunked, with a timestep row per video and audio token (the output heads' indexed branch).</summary>
    DenseTimestepRows,

    /// <summary>Attention and MLP chunked at 4 rows through <c>vram.h3ChunkRows</c>.</summary>
    Chunked,

    /// <summary>The DiT split across two backends after block 1.</summary>
    Sharded,

    /// <summary>The pruned checkpoint form: the time embedding is a lerp of the <c>adaln_t_table</c> curve.</summary>
    CurveTable,

    /// <summary>Text states already at hidden width, which skip condition_proj and the token refiner (the passthrough).</summary>
    TextAtHidden,
}

/// <summary>One tiny MiniMax-H3 forward on the CPU per <see cref="MiniMaxH3TinyRoute"/>: 5 text rows, 6 audio rows and 4 video rows
/// (15 packed rows), two blocks, one token-refiner block and the checkpoint's split-half RoPE over all 96 head dims.</summary>
internal sealed class MiniMaxH3TinyForward : IDisposable
{
    /// <summary>The chunk height the chunked route forces; 15 rows give three full chunks and a 3-row tail.</summary>
    public const int ChunkRows = 4;

    private const int CurveGrid = 5;
    private readonly MiniMaxH3PackedLayout _layout = new(textLen: 5, latentT: 1, latentH: 4, latentW: 4, audioT: 3);
    private readonly Tensor _text, _video, _audio, _cos, _sin;
    private readonly float[] _timesteps = [0.7f, 0.2f];
    private readonly Dictionary<MiniMaxH3SegmentKind, int> _timestepRowOf = new()
    {
        [MiniMaxH3SegmentKind.Text] = 0,
        [MiniMaxH3SegmentKind.Audio] = 1,
        [MiniMaxH3SegmentKind.Video] = 1,
    };

    /// <param name="layers">DiT blocks; the sharded route splits after the first.</param>
    public MiniMaxH3TinyForward(MiniMaxH3TinyRoute route, int layers = 2)
    {
        Route = route;
        Transformer = Build(route, layers);
        int textWidth = route == MiniMaxH3TinyRoute.TextAtHidden ? MiniMaxH3DuoForwardTests.Hidden : MiniMaxH3DuoForwardTests.TextDim;
        _text = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(5, textWidth), MiniMaxH3DuoForwardTests.Values(2, 5 * textWidth));
        _video = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(4, MiniMaxH3DuoForwardTests.VideoIn),
            MiniMaxH3DuoForwardTests.Values(3, 4 * MiniMaxH3DuoForwardTests.VideoIn));
        _audio = MiniMaxH3DuoForwardTests.MakeTensor(new TensorShape(6, MiniMaxH3DuoForwardTests.AudioIn),
            MiniMaxH3DuoForwardTests.Values(4, 6 * MiniMaxH3DuoForwardTests.AudioIn));
        (_cos, _sin) = MiniMaxH3Rope.BuildTables(_layout.PositionIds, MiniMaxH3Rope.DefaultInvFreq(16), MiniMaxH3DuoForwardTests.HeadDim);
    }

    public MiniMaxH3TinyRoute Route { get; }

    public MiniMaxH3Transformer Transformer { get; }

    public CpuBackend Primary { get; } = new();

    public CpuBackend Shard { get; } = new();

    /// <summary>Runs one forward on <see cref="Route"/>; the caller owns both outputs. The chunked route sets and clears
    /// <c>vram.h3ChunkRows</c>, so its caller must sit in the <c>GlobalKnobStore</c> collection.</summary>
    public (Tensor Video, Tensor Audio) Run() => Run(Primary, Route == MiniMaxH3TinyRoute.Sharded ? Shard : null);

    /// <summary>Runs one forward on the given backends: <paramref name="shard"/> takes blocks 1 and later when it is not null.
    /// <paramref name="videoTimestepRows"/> replaces the route's per-token video timestep rows (4 rows, one per video token).
    /// <paramref name="cancel"/> goes to the planned forwards, which the released entry points run with the default token.</summary>
    public (Tensor Video, Tensor Audio) Run(IBackend primary, IBackend? shard, int[]? videoTimestepRows = null,
        CancellationToken cancel = default)
    {
        bool chunked = Route == MiniMaxH3TinyRoute.Chunked;
        if (chunked)
        {
            KnobStore.Set(EngineKnobs.H3ChunkRows, (int?)ChunkRows);
        }
        try
        {
            int[]? videoRows = videoTimestepRows ?? (Route == MiniMaxH3TinyRoute.DenseTimestepRows ? [0, 1, 1, 0] : null);
            int[]? audioRows = Route == MiniMaxH3TinyRoute.DenseTimestepRows ? [1, 1, 0, 0, 1, 0] : null;
            if (cancel.CanBeCanceled)
            {
                return shard is null
                    ? Transformer.ForwardPlanned(primary, _layout, _video, _audio, _text, _cos, _sin, _timesteps, _timestepRowOf,
                        videoTimestepRows: videoRows, audioTimestepRows: audioRows, cancel: cancel)
                    : Transformer.ForwardShardedPlanned(primary, shard, _layout, _video, _audio, _text, _cos, _sin, _timesteps,
                        _timestepRowOf, splitBlock: 1, videoTimestepRows: videoRows, audioTimestepRows: audioRows, cancel: cancel);
            }
            return shard is null
                ? Transformer.Forward(primary, _layout, _video, _audio, _text, _cos, _sin, _timesteps, _timestepRowOf,
                    videoTimestepRows: videoRows, audioTimestepRows: audioRows)
                : Transformer.ForwardSharded(primary, shard, _layout, _video, _audio, _text, _cos, _sin, _timesteps,
                    _timestepRowOf, splitBlock: 1, videoTimestepRows: videoRows, audioTimestepRows: audioRows);
        }
        finally
        {
            if (chunked)
            {
                KnobStore.Clear(EngineKnobs.H3ChunkRows);
            }
        }
    }

    /// <summary>The raw bytes of a forward's outputs, video then audio, for a bit-exact comparison.</summary>
    public static byte[] Bytes(Tensor video, Tensor audio)
    {
        byte[] v = video.AsSpan<byte>().ToArray(), a = audio.AsSpan<byte>().ToArray();
        return [.. v, .. a];
    }

    private static MiniMaxH3Transformer Build(MiniMaxH3TinyRoute route, int layers)
    {
        if (route != MiniMaxH3TinyRoute.CurveTable)
        {
            return MiniMaxH3DuoForwardTests.Transformer(layers);
        }
        MiniMaxH3Transformer transformer = new(new MiniMaxH3Config
        {
            HiddenSize = MiniMaxH3DuoForwardTests.Hidden,
            NumLayers = layers,
            TokenRefinerNumLayers = 1,
            NumAttentionHeads = MiniMaxH3DuoForwardTests.Heads,
            AttentionHeadDim = MiniMaxH3DuoForwardTests.HeadDim,
            FfnHiddenSize = MiniMaxH3DuoForwardTests.Ffn,
            LatentsDim = 24,
            HasAudio = true,
            TextDim = MiniMaxH3DuoForwardTests.TextDim,
            OutputHeadCount = 4,
            TimeEmbedHiddenSize = MiniMaxH3DuoForwardTests.TimeEmbedHidden,
            TimeEmbedDim = MiniMaxH3DuoForwardTests.TimeEmbedDim,
            AdalnCurveGrid = CurveGrid,
        });
        Dictionary<string, Tensor> weights = MiniMaxH3DuoForwardTests.Weights(layers);
        weights["adaln_t_table"] = MiniMaxH3DuoForwardTests.MakeTensor(
            new TensorShape(CurveGrid, MiniMaxH3DuoForwardTests.TimeEmbedDim),
            MiniMaxH3DuoForwardTests.Values(30, CurveGrid * MiniMaxH3DuoForwardTests.TimeEmbedDim));
        transformer.LoadWeights(weights);
        return transformer;
    }

    public void Dispose()
    {
        Transformer.Dispose();
        _text.Dispose();
        _video.Dispose();
        _audio.Dispose();
        _cos.Dispose();
        _sin.Dispose();
        Primary.Dispose();
        Shard.Dispose();
    }
}
