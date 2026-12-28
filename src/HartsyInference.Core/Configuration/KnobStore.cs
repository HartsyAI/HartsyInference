using System.Collections.Concurrent;

namespace HartsyInference.Core.Configuration;

/// <summary>Resolves a knob's value: scoped profile → explicit override → declared default.</summary>
/// <remarks>The engine no longer reads its configuration from the process environment. Settings come from
/// <see cref="KnobFile"/>, from <see cref="Set{T}"/> (what a host or extension calls), or from a scoped
/// <see cref="KnobProfile"/> for one generation.
/// <para>The environment was removed rather than kept as a lowest-precedence fallback because a fallback is what
/// let the old surface rot: ~210 names accumulated in six mutually inconsistent value grammars, several
/// documented as working that nothing read, and a doc that was always one commit stale. A second source of truth
/// re-creates that pressure no matter how tidy the first one is.</para></remarks>
public static class KnobStore
{
    /// <summary>Each override with the layer that set it, so "where did this value come from" is recorded rather than guessed.</summary>
    private static readonly ConcurrentDictionary<string, (object? Value, string Source)> _overrides = new(StringComparer.Ordinal);

    /// <summary>The whole-run profile (<see cref="ApplyRunProfile"/>). Its own layer, not part of <c>_overrides</c>, so <see cref="ResetOverrides"/>
    /// (and <see cref="KnobFile.Reload"/>) and <see cref="Clear{T}"/> do not remove it.</summary>
    private static volatile KnobProfile? _runProfile;

    /// <summary>Bumped by every change to the host-wide layers (overrides, settings file, run profile).</summary>
    private static long _generation;

    /// <summary>A counter that changes whenever a host-wide knob value may have changed: <see cref="Set{T}"/>,
    /// <see cref="Clear{T}"/>, <see cref="ResetOverrides"/>, <see cref="ApplyRunProfile"/> and the settings file's loads
    /// and saves. Caches of computed results put it in their key so a live settings change cannot serve a result
    /// computed under the old values. It does not cover per-request <see cref="KnobProfileScope"/> profiles, which a
    /// cache keys on directly.</summary>
    public static long Generation => Interlocked.Read(ref _generation);

    private static void Bump() => Interlocked.Increment(ref _generation);

    /// <summary>Sets an explicit value. Beats the settings file; beaten by a scoped profile.</summary>
    /// <remarks>Loads the settings file first if nothing has yet. Otherwise a Set made before the first read would be
    /// overwritten by that read's load of the file, and a host had to remember to read a knob before setting one.</remarks>
    /// <exception cref="ArgumentException">The setting lists its values and <paramref name="value"/> is not one of them.</exception>
    public static void Set<T>(Knob<T> knob, T value)
    {
        if (KnobRegistry.Rejection(knob, value) is { } rejection)
        {
            throw new ArgumentException(rejection, nameof(value));
        }
        KnobFile.EnsureLoaded();
        _overrides[knob.Id] = (value, "host");
        Bump();
    }

    /// <summary>Sets by dotted id with an already-parsed value. Used by <see cref="KnobFile"/>, which owns the parsing.</summary>
    internal static void SetByIdRaw(string id, object? value, string source)
    {
        _overrides[id] = (value, source);
        Bump();
    }

    /// <summary>Applies every value of a profile as a process-wide run profile, for a whole test run (the GpuIntegration lane switch, <c>HARTSY_GPU_TEST_KNOBS</c>).
    /// It sits between a per-request scope and host overrides, and survives <see cref="KnobFile.Reload"/> and <see cref="Clear{T}"/>.</summary>
    public static void ApplyRunProfile(KnobProfile profile)
    {
        KnobFile.EnsureLoaded();
        _runProfile = profile;
        Bump();
    }

    /// <summary>Which layer supplies <paramref name="id"/>'s current value: a per-request profile, the whole-run profile, the settings file or a host, else the declared default.</summary>
    /// <remarks>Recorded when the override is set. Inferring it instead cannot work: a host override and a file
    /// value land in the same dictionary, so after the file supplies a value a later host Set is invisible.</remarks>
    public static string SourceOf(string id)
    {
        if (KnobProfileScope.Current is { } profile && profile.Values.ContainsKey(id))
        {
            return "request profile";
        }
        if (_runProfile is { } run && run.Values.ContainsKey(id))
        {
            return "run profile";
        }
        KnobFile.EnsureLoaded();
        return _overrides.TryGetValue(id, out (object? Value, string Source) entry) ? entry.Source : "default";
    }

    /// <summary>The value currently overriding <paramref name="id"/>, or null when nothing does. Used by <see cref="KnobFile.Save"/> to persist exactly what the loader parsed.</summary>
    internal static object? Raw(string id) => _overrides.TryGetValue(id, out (object? Value, string Source) entry) ? entry.Value : null;

    /// <summary>Clears an override so the knob falls back to its declared default.</summary>
    /// <remarks>Loads the settings file first, for the same reason as <see cref="Set{T}"/>: a later first load would
    /// otherwise put the file's value back.</remarks>
    public static void Clear<T>(Knob<T> knob)
    {
        KnobFile.EnsureLoaded();
        _overrides.TryRemove(knob.Id, out _);
        Bump();
    }

    /// <summary>Drops every override. For tests and <see cref="KnobFile.Reload"/>.</summary>
    public static void ResetOverrides()
    {
        _overrides.Clear();
        Bump();
    }

    public static bool HasOverride<T>(Knob<T> knob) => _overrides.ContainsKey(knob.Id);

    internal static T Resolve<T>(Knob<T> knob)
    {
        // The settings file is discovered rather than injected, because the SwarmUI extension is loaded as a
        // library and never gets a Main to call a loader from.
        KnobFile.EnsureLoaded();
        if (KnobProfileScope.Current is { } profile
            && profile.Values.TryGetValue(knob.Id, out object? scoped))
        {
            // A pinned null means retain the caller's contextual default, not inherit a machine override.
            if (scoped is null && default(T) is null)
                return default!;
            if (scoped is T scopedTyped)
                return Coerce(knob, scopedTyped);
        }
        return ResolveHost(knob);
    }

    /// <summary>Resolve host policy without any per-request overrides.</summary>
    internal static T ResolveHost<T>(Knob<T> knob)
    {
        KnobFile.EnsureLoaded();
        if (_runProfile is { } run && run.Values.TryGetValue(knob.Id, out object? whole) && whole is T wholeTyped)
        {
            return Coerce(knob, wholeTyped);
        }
        if (_overrides.TryGetValue(knob.Id, out (object? Value, string Source) entry) && entry.Value is T typed)
        {
            return Coerce(knob, typed);
        }
        return knob.Default;
    }


    /// <summary>Applies the knob's range rule to a supplied value. The declared default is trusted as already valid.</summary>
    /// <remarks>Load-bearing for settings that arrive from a file or <c>--set</c>: without it
    /// <c>numerics.gemvWpb = 17</c> would reach a kernel that expects 1..16, and <c>vram.audioEvictBelowGb = -5</c>
    /// would be accepted where the original call site rejected it.</remarks>
    private static T Coerce<T>(Knob<T> knob, T value)
        => knob.Coerce is null ? value : knob.Coerce(value);

}
