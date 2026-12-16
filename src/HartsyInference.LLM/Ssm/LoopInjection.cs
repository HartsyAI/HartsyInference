using HartsyInference.Core.Tensors;

namespace HartsyInference.LLM.Ssm;

/// <summary>The learned boundary in front of every visit to a looped block (ACE Music V1 Flash, <c>loop_boundary.py</c>). The first visit computes
/// <c>write = (hidden @ projection^T) * scale</c> and starts from the position's row of <see cref="InitialState"/>; a later visit keeps that write and starts from
/// the hidden state it is given. The block's input is <c>retained - proj(retained, write) + write</c> with <c>retained = state * decay</c>.</summary>
/// <remarks>Ported from <c>acemusic/backend/pytorch/loop_boundary.py</c> of github.com/ACE-Music/ACE-Music-V1-Flash at 009c3c6b22ec88ce1309a5f461a0ed292bb120a1 (Apache-2.0).
/// The tensors stay the caller's, like the checkpoint they come from, and must outlive the model.</remarks>
public sealed class LoopInjection
{
    /// <param name="plan">The layer order whose visits the boundary precedes.</param>
    /// <param name="projection"><c>[hidden, hidden]</c>, any dtype the backend multiplies with.</param>
    /// <param name="scale"><c>[hidden]</c>: the width of the write per channel.</param>
    /// <param name="decay"><c>[hidden]</c>: what each channel keeps of the state.</param>
    /// <param name="initialState"><c>[positions, hidden]</c>: the state the first visit starts from, read on the host one row per token.</param>
    /// <param name="orthoEpsilon">Added to the squared norm of the write in the projection.</param>
    /// <exception cref="InvalidDataException">The shapes do not agree or the epsilon is not positive.</exception>
    public LoopInjection(LoopLayerPlan plan, Tensor projection, Tensor scale, Tensor decay, Tensor initialState, float orthoEpsilon)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(projection);
        ArgumentNullException.ThrowIfNull(scale);
        ArgumentNullException.ThrowIfNull(decay);
        ArgumentNullException.ThrowIfNull(initialState);
        long width = scale.ElementCount;
        if (projection.Shape.Rank != 2 || projection.Shape[0] != width || projection.Shape[1] != width || decay.ElementCount != width
            || initialState.Shape.Rank != 2 || initialState.Shape[1] != width)
        {
            throw new InvalidDataException($"The loop boundary's tensors disagree: projection {projection.Shape}, scale {scale.Shape}, decay {decay.Shape}, initial state {initialState.Shape}.");
        }
        if (!float.IsFinite(orthoEpsilon) || orthoEpsilon <= 0f) throw new InvalidDataException("The loop boundary needs a positive, finite epsilon.");
        Plan = plan;
        Projection = projection;
        Scale = scale;
        Decay = decay;
        InitialState = initialState;
        OrthoEpsilon = orthoEpsilon;
    }

    /// <summary>The layer order whose visits the boundary precedes.</summary>
    public LoopLayerPlan Plan { get; }

    /// <summary>The projection that makes the write from the hidden state.</summary>
    public Tensor Projection { get; }

    /// <summary>The width of the write per channel.</summary>
    public Tensor Scale { get; }

    /// <summary>What each channel keeps of the state.</summary>
    public Tensor Decay { get; }

    /// <summary>The state the first visit starts from, one row per position.</summary>
    public Tensor InitialState { get; }

    /// <summary>Added to the squared norm of the write in the projection.</summary>
    public float OrthoEpsilon { get; }

    /// <summary>Channels of the hidden state.</summary>
    public int Width => (int)Scale.ElementCount;

    /// <summary>Positions the initial state covers: the longest context the model can run.</summary>
    public int Positions => (int)InitialState.Shape[0];
}
