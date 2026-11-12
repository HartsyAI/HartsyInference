using System.Diagnostics;
using System.Globalization;
using System.Text;
using HartsyInference.Core.Backends;

namespace HartsyInference.Diffusion.Utilities;

/// <summary>Opt-in phase timing for the MiniMax-H3 image path. Set <c>HARTSY_H3_PROFILE=1</c> to enable it.
/// Each mark synchronizes the backend first, so the time between two marks is the device work done between them.
/// Keys are <c>phase</c> or <c>sub|unit</c>, where <c>unit</c> is a block (<c>blocks.N</c>) or a text layer (<c>N</c>).
/// Disabled, every call is a single flag check.</summary>
public static class H3Profile
{
    /// <summary>True when <c>HARTSY_H3_PROFILE</c> is <c>1</c>. Read once per process.</summary>
    public static readonly bool Enabled = Environment.GetEnvironmentVariable("HARTSY_H3_PROFILE") == "1";

    private sealed class Session
    {
        public long Start;
        public long Last;
        public readonly Dictionary<string, (double Ms, int Count)> Totals = new(StringComparer.Ordinal);
    }

    private static readonly AsyncLocal<Session?> s_session = new();

    /// <summary>Opens a session on the calling flow. The backend is synchronized first, so earlier work is not charged here.</summary>
    public static void Begin(IBackend backend)
    {
        if (!Enabled)
        {
            return;
        }
        backend.Sync();
        long now = Stopwatch.GetTimestamp();
        s_session.Value = new Session { Start = now, Last = now };
    }

    /// <summary>Charges the device time since the previous mark to <paramref name="key"/>. A no-op without a session.</summary>
    public static void Mark(IBackend backend, string key)
    {
        Session? session = s_session.Value;
        if (!Enabled || session is null)
        {
            return;
        }
        backend.Sync();
        long now = Stopwatch.GetTimestamp();
        double ms = (now - session.Last) * 1000.0 / Stopwatch.Frequency;
        session.Totals.TryGetValue(key, out (double Ms, int Count) current);
        session.Totals[key] = (current.Ms + ms, current.Count + 1);
        session.Last = now;
    }

    /// <summary>Closes the session and returns the summary line, or null when profiling is off or no session was open.</summary>
    public static string? End(IBackend backend)
    {
        Session? session = s_session.Value;
        s_session.Value = null;
        if (!Enabled || session is null)
        {
            return null;
        }
        backend.Sync();
        double totalMs = (Stopwatch.GetTimestamp() - session.Start) * 1000.0 / Stopwatch.Frequency;

        List<string> phases = new List<string>();
        Dictionary<string, double> subs = new Dictionary<string, double>(StringComparer.Ordinal);
        Dictionary<string, double> units = new Dictionary<string, double>(StringComparer.Ordinal);
        foreach (KeyValuePair<string, (double Ms, int Count)> entry in session.Totals)
        {
            int bar = entry.Key.IndexOf('|');
            if (bar < 0)
            {
                phases.Add($"{entry.Key}={entry.Value.Ms:F1}ms(n{entry.Value.Count})");
                continue;
            }
            string sub = entry.Key[..bar];
            string unit = Unit(entry.Key[(bar + 1)..]);
            subs[sub] = subs.GetValueOrDefault(sub) + entry.Value.Ms;
            units[unit] = units.GetValueOrDefault(unit) + entry.Value.Ms;
        }
        phases.Sort(StringComparer.Ordinal);

        StringBuilder sb = new StringBuilder();
        sb.Append(CultureInfo.InvariantCulture, $"[H3-PROFILE] total={totalMs:F1}ms phases: {string.Join(' ', phases)}");
        if (subs.Count > 0)
        {
            sb.Append(CultureInfo.InvariantCulture, $"\n[H3-PROFILE] sub totals (summed over units): ");
            foreach (KeyValuePair<string, double> s in subs.OrderByDescending(p => p.Value))
            {
                sb.Append(CultureInfo.InvariantCulture, $"{s.Key}={s.Value:F1} ");
            }
        }
        if (units.Count > 0)
        {
            sb.Append(CultureInfo.InvariantCulture, $"\n[H3-PROFILE] units (summed over subs, ms): ");
            foreach (KeyValuePair<string, double> u in units.OrderBy(p => UnitOrder(p.Key)).ThenBy(p => p.Key, StringComparer.Ordinal))
            {
                sb.Append(CultureInfo.InvariantCulture, $"{u.Key}={u.Value:F1} ");
            }
        }
        return sb.ToString();
    }

    /// <summary>Keeps the block or layer part of a unit key, so <c>blocks.7.attn</c> and <c>blocks.7</c> land together.</summary>
    private static string Unit(string unit)
    {
        if (unit.StartsWith("blocks.", StringComparison.Ordinal))
        {
            int second = unit.IndexOf('.', "blocks.".Length);
            return second < 0 ? unit : unit[..second];
        }
        return unit;
    }

    private static int UnitOrder(string unit)
    {
        int dot = unit.LastIndexOf('.');
        string number = dot < 0 ? unit : unit[(dot + 1)..];
        return int.TryParse(number, NumberStyles.None, CultureInfo.InvariantCulture, out int value) ? value : int.MaxValue;
    }
}
