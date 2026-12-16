using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Audio;

/// <summary>The ACE-Step request rules that need neither a decoded source clip nor a loaded model. The loaders run each one when they
/// synthesize and the recipe runs them all before any load, so a rule lives here once. What needs the source clip's length stays in the loader.</summary>
internal static class AceStepRequestRules
{
    /// <summary>Everything the recipe checks before a load. <paramref name="v1"/> picks the v1 pipeline's rules, else 1.5's.</summary>
    /// <exception cref="ArgumentException">A value no pipeline of the family runs.</exception>
    /// <exception cref="NotSupportedException">A combination the model cannot do.</exception>
    internal static void Validate(MusicRequest request, bool v1)
    {
        if (v1)
        {
            V1Guidance(request.GuidanceType);
            V1Solver(request.InferMethod);
            return;
        }
        AceStepPipeline15.NormalizeGuidanceType(request.GuidanceType);
        PlannerWithEdit(request);
        RepaintSpan(request);
    }

    /// <summary>v1 runs the apg and cfg blends; adg is a 1.5 type.</summary>
    internal static AceStepPipeline.GuidanceMode V1Guidance(string? type)
    {
        string value = string.IsNullOrEmpty(type) ? "apg" : type.Trim().ToLowerInvariant();
        return value switch
        {
            "apg" => AceStepPipeline.GuidanceMode.Apg,
            "cfg" => AceStepPipeline.GuidanceMode.Cfg,
            "adg" => throw new NotSupportedException("ACE-Step v1 guidance types are apg and cfg; 'adg' is ACE-Step 1.5 only."),
            _ => throw new ArgumentException($"Unknown ACE-Step guidance type '{type}': v1 expects apg or cfg.", nameof(MusicRequest.GuidanceType)),
        };
    }

    /// <summary>v1's solvers: ode (Euler), heun, and sde (ping-pong).</summary>
    internal static AceStepPipeline.SamplerMode V1Solver(string? method) =>
        (method ?? string.Empty).Trim().ToLowerInvariant() switch
        {
            "" or "ode" or "euler" => AceStepPipeline.SamplerMode.Euler,
            "heun" => AceStepPipeline.SamplerMode.Heun,
            "sde" or "pingpong" => AceStepPipeline.SamplerMode.PingPong,
            string other => throw new ArgumentException(
                $"Unknown ACE-Step v1 solver '{other}': expected ode (Euler), heun, or sde (ping-pong).", nameof(MusicRequest.InferMethod)),
        };

    /// <summary>The edit mode the request sets, or null for plain text-to-music.</summary>
    internal static string? EditMode(MusicRequest request) =>
        request.Continuation is not null ? "continuation" : request.Repaint is not null ? "repaint" : request.Cover is not null ? "cover" : null;

    /// <summary>The planner and an edit mode both fill the source-latents slot, so they cannot run together.</summary>
    internal static void PlannerWithEdit(MusicRequest request)
    {
        if (EditMode(request) is string mode && MusicRequestValidator.PlannerSelected(request.LmModel))
        {
            throw new NotSupportedException(
                $"ACE-Step '{mode}' and the 5 Hz LM planner both occupy the src_latents slot — "
                + "disable the planner (LmModel = \"none\") to use an audio-conditioned edit mode.");
        }
    }

    /// <summary>A repaint span must run forward from a non-negative start. That it starts inside the source needs the clip's length, so the loader checks it.</summary>
    internal static void RepaintSpan(MusicRequest request)
    {
        if (request.Repaint is null)
        {
            return;
        }
        if (request.RepaintEnd <= request.RepaintStart)
        {
            throw new ArgumentException(
                $"ACE-Step 'repaint' needs RepaintEnd > RepaintStart; got [{request.RepaintStart:0.00}, {request.RepaintEnd:0.00}] s.", nameof(request));
        }
        if (request.RepaintStart < 0d)
        {
            throw new ArgumentException($"ACE-Step 'repaint' span starts at {request.RepaintStart:0.00}s, before the source.", nameof(request));
        }
    }
}
