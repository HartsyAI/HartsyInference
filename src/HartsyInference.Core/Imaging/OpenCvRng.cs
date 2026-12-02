// Transcribed and modified from OpenCV 4.10.0 (Apache-2.0 and the Intel licence header); see NOTICE in this folder.
using System.Runtime.CompilerServices;

namespace HartsyInference.Core.Imaging;

/// <summary>OpenCV's <c>cv::RNG</c> (multiply-with-carry, <c>core/operations.hpp</c> @ 4.10.0), so a port that draws from
/// <c>theRNG()</c> after <c>cv::setRNGSeed</c> sees the same numbers. Not thread-safe, like the per-thread original.</summary>
public sealed class OpenCvRng
{
    private const ulong Coefficient = 4164903690UL;
    private ulong _state;

    /// <summary>The generator <c>cv::setRNGSeed(seed)</c> installs: a zero state becomes <c>0xffffffff</c>.</summary>
    public OpenCvRng(ulong seed) => _state = seed != 0 ? seed : 0xffffffffUL;

    /// <summary>The next 32-bit value (<c>RNG::next</c>, also <c>(unsigned)rng</c>).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public uint Next()
    {
        _state = (ulong)(uint)_state * Coefficient + (uint)(_state >> 32);
        return (uint)_state;
    }

    /// <summary><c>(double)rng</c>: two draws, high word first, scaled by 2^-64.</summary>
    public double NextDouble()
    {
        uint high = Next();
        return (((ulong)high << 32) | Next()) * 5.4210108624275221700372640043497e-20;
    }
}
