namespace HartsyInference.Core.Configuration;

/// <summary>When a knob binds: <see cref="Runtime"/> is re-read per generation, <see cref="Construction"/> is baked into a model at load and changing it requires a pipeline rebuild.</summary>
public enum KnobScope
{
    /// <summary>Read each generation; safe to override per request.</summary>
    Runtime,

    /// <summary>Baked at load time. Overriding per request would need the value in the recipe cache key.</summary>
    Construction,
}

/// <summary>Which typed options record a knob will fold into in C3.</summary>
public enum KnobDomain
{
    /// <summary>Kernel selection, precision, fusion, sampler math.</summary>
    Numerics,

    /// <summary>Residency, streaming, chunking, cache precision.</summary>
    Vram,

    /// <summary>Tracing, dumps, probes, profiling. Never affects output.</summary>
    Diagnostics,

    /// <summary>Filesystem locations for native libraries and assets.</summary>
    Paths,

    /// <summary>How a LoRA stack treats a unit it cannot apply.</summary>
    Lora,
}

/// <summary>One declared engine setting: its id, type, default, scope and domain, resolved through <see cref="KnobStore"/>.</summary>
/// <remarks>Declaring a knob does not read anything — resolution happens on <see cref="Value"/>, at the point of
/// use, every time.
/// <para><b>A <see cref="KnobScope.Runtime"/> knob must not be cached into a <c>static readonly</c> field.</b> Such a
/// field is bound once at type-initialization and never re-read, which contradicts the scope's own promise that the
/// value is read each generation and can be overridden per request: a <see cref="KnobProfileScope"/> pushed for one
/// request could never reach it, and because the field is process-wide, whichever request touched the type first
/// would decide for every later request and every device. That is what <c>KnobScopeIsEnforcedTests</c> checks. If a
/// value genuinely is baked in when something is built, declare the knob <see cref="KnobScope.Construction"/> and say
/// why — that scope exists precisely to make the freeze legible instead of accidental.</para>
/// <para>Some behaviours are deliberately split across a PAIR of knobs with opposite defaults — an opt-in and a
/// default-on flag. <c>numerics.ditGraph</c> / <c>numerics.ditGraphDefaultOn</c> is such a pair; changing one without the
/// other changes only half the behaviour. <c>KnobRegistryTests</c> pins it.</para></remarks>
public sealed class Knob<T>
{
    internal Knob(string id, T defaultValue, KnobScope scope, KnobDomain domain, string summary,
        Func<T, T>? coerce = null, IReadOnlyList<string>? choices = null)
    {
        Choices = choices;
        Id = id;
        Default = defaultValue;
        Scope = scope;
        Domain = domain;
        Summary = summary;
        Coerce = coerce;
        KnobRegistry.Register(this);
    }


    /// <summary>Applied to the parsed value to produce the effective one. Null means take it as parsed.</summary>
    /// <remarks>Load-bearing: the historic call sites did two different things with an out-of-range value and
    /// both survive here. Some rejected it (<c>gb &gt; 0 ? gb : 14</c>); others clamped it
    /// (<c>Math.Clamp(w, 1, 16)</c>), where <c>17</c> means 16 and emphatically not the default 4.</remarks>
    internal Func<T, T>? Coerce { get; }

    /// <summary>The values a text setting takes, matched ignoring case; null for a setting that takes any value. A value outside
    /// them is refused where it is set (<see cref="KnobRegistry.Rejection"/>), not where it is first used. Unset is always allowed.</summary>
    public IReadOnlyList<string>? Choices { get; }

    /// <summary>Dotted id, e.g. <c>numerics.sageAttention</c>. The name used by CLI <c>--set</c> and the API.</summary>
    public string Id { get; }

    public T Default { get; }

    public KnobScope Scope { get; }

    public KnobDomain Domain { get; }

    /// <summary>One line describing what the knob does, surfaced by <c>--list-knobs</c> and the docs generator.</summary>
    public string Summary { get; }

    /// <summary>Resolved value: explicit override first, then the legacy environment name, then <see cref="Default"/>.</summary>
    public T Value => KnobStore.Resolve(this);

    /// <summary>The host setting before applying any per-request profile.</summary>
    public T HostValue => KnobStore.Resolve(this, hostOnly: true);

    public override string ToString() => Id;
}
