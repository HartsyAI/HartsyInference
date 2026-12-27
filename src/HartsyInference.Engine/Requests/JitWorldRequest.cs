using HartsyInference.World.Memory;

namespace HartsyInference.Engine.Requests;

/// <summary>A track's stable annotation ID and independent text description.</summary>
public sealed record JitWorldTrack(string Id, string Description);

/// <summary>A complete 17-frame recording block. Each list holds the visible boxes of one frame.</summary>
public sealed record JitWorldControl(IReadOnlyList<IReadOnlyList<JitWorldBox>> Frames);

/// <summary>A recorded JiT-World scene at 832 by 480, 24 fps. Supply the original Ref2VA
/// folder for Qwen, tokenizer and codecs, and the separate <c>DuoRepacker.MergeBackbone</c>
/// output produced with <c>DuoLoraSource.FromJitWorld</c> and default merge options.</summary>
/// <param name="Ref2VaDirectory">Local Ref2VA snapshot.</param>
/// <param name="MergedDirectory">Local merged JiT transformer shards, with QKV in block order.</param>
/// <param name="Prompt">Scene text paired with each block's box video.</param>
/// <param name="ReferenceRgb">One interleaved RGB24 frame.</param>
/// <param name="Tracks">All tracks in stable palette order, including hidden objects.</param>
/// <param name="Blocks">Complete control blocks in chronological order.</param>
/// <param name="CameraToWorld">One row-major rigid OpenCV 4 by 4 matrix per frame.</param>
/// <param name="Seed">Initial seed for the continuous H3 CUDA noise stream.</param>
public sealed record JitWorldRequest(string Ref2VaDirectory, string MergedDirectory, string Prompt,
    byte[] ReferenceRgb, IReadOnlyList<JitWorldTrack> Tracks, IReadOnlyList<JitWorldControl> Blocks,
    double[] CameraToWorld, long Seed = 42);

/// <summary>One decoded scene block with interleaved RGB24 frames and the indices of older
/// camera-selected references. The previous block is always supplied independently.</summary>
public sealed record JitWorldOutput(int Block, byte[] Rgb, IReadOnlyList<int> History);
