using System.Text.Json;

namespace HartsyInference.Core.Configuration;

/// <summary>Loads engine settings from a JSON file — the replacement for the environment variables the engine used to read.</summary>
/// <remarks>Discovered rather than passed, because the engine has no single entry point: the CLI has a
/// <c>Main</c>, but the SwarmUI extension is loaded as a library and never gets one, so anything requiring an
/// explicit startup call would silently do nothing there. Loading happens once, on the first knob resolution.
/// <para>There is exactly ONE file: <c>~/.config/hartsyinference/settings.json</c> (see <see cref="Path"/>),
/// unless a host points <see cref="ExplicitPath"/> somewhere else. It used to be searched for in the working
/// directory and beside the entry assembly too, which meant the settings that applied depended on where the
/// process happened to be started from — the same engine could read a different file per host, which is the
/// opposite of what a settings file is for.</para>
/// <para>File shape — a profile applied first, then individual settings on top, matching the CLI and the API:</para>
/// <code>
/// {
///   "profile": "reference",
///   "settings": { "numerics.ltx2TwoStage": true, "vram.int8RowBudgetMb": 256 }
/// }
/// </code>
/// <para>A malformed file THROWS rather than being skipped. A silently-ignored settings file is how an operator
/// ends up benchmarking a configuration they never actually applied.</para></remarks>
public static class KnobFile
{
    private static readonly object _gate = new();
    private static bool _loaded;

    /// <summary>True while the thread holding <see cref="_gate"/> applies the file. Only that thread can see it set, and
    /// the knob reads Apply makes on the way come back to <see cref="EnsureLoaded"/>, which must return rather than load
    /// the file a second time inside the first.</summary>
    private static bool _applying;

    /// <summary>Set by a host that keeps its settings elsewhere; overrides <see cref="Path"/>. Must be set before the first knob is read or set, since either loads the file.</summary>
    public static string? ExplicitPath { get; set; }

    /// <summary>The settings file this process reads and writes, whether or not it exists yet.</summary>
    public static string Path => string.IsNullOrWhiteSpace(ExplicitPath)
        ? System.IO.Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
            ".config", "hartsyinference", "settings.json")
        : ExplicitPath;

    /// <summary>The file actually loaded, or null when none was found. For diagnostics and the CLI banner.</summary>
    public static string? LoadedFrom { get; private set; }

    /// <summary>How many settings the file applied.</summary>
    public static int LoadedCount { get; private set; }



    /// <summary>Loads the settings file once. Safe to call repeatedly and from multiple threads.</summary>
    /// <remarks>Another thread that reads a knob while the file is being applied waits for the load to finish. Letting
    /// it through as soon as the load had started meant it could go on to <c>Set</c> a value that the rest of the file
    /// then wrote over, so a host's override lost to the settings file whenever the two raced.</remarks>
    internal static void EnsureLoaded()
    {
        if (Volatile.Read(ref _loaded))
        {
            return;
        }
        lock (_gate)
        {
            if (_loaded || _applying)
            {
                return;
            }
            _applying = true;
            try
            {
                string? path = Discover();
                if (path is not null)
                {
                    Apply(File.ReadAllText(path), path);
                    LoadedFrom = path;
                }
            }
            finally
            {
                _applying = false;
                // Published only once the file is applied; a failed load is not retried, as before.
                Volatile.Write(ref _loaded, true);
            }
        }
    }

    /// <summary>Re-reads the settings file, discarding what a previous load applied. For tests and for a host that rewrote its file.</summary>
    public static void Reload()
    {
        lock (_gate)
        {
            _loaded = false;
            LoadedFrom = null;
            LoadedCount = 0;
            KnobStore.ResetOverrides();
        }
        EnsureLoaded();
    }

    private static string? Discover()
    {
        if (!string.IsNullOrWhiteSpace(ExplicitPath) && !File.Exists(ExplicitPath))
        {
            throw new FileNotFoundException($"Engine settings file not found: '{ExplicitPath}'.", ExplicitPath);
        }
        return File.Exists(Path) ? Path : null;
    }

    /// <summary>Writes one setting to <see cref="Path"/> and applies it, so it survives a restart.</summary>
    /// <remarks>Validates through the same parse the file load uses, so an unknown id, a wrong type or a value
    /// outside a clamped range fails here rather than at the next startup. The rest of the document is preserved
    /// — the <c>profile</c> line and any other settings — because a user editing one value must not silently drop
    /// the others. Written to a temporary file and renamed, so a crash mid-write cannot leave a truncated file
    /// that the next load would reject outright.
    /// <para>Returns the parsed value that was stored. A <see cref="KnobScope.Construction"/> setting is written
    /// but does not take effect until the process restarts; the caller is expected to say so.</para></remarks>
    public static object? Save(string id, string rawValue)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(id);
        // A process's first load applies the whole file, so it must not run after this point: it would put the
        // setting's old value back over the one being saved.
        EnsureLoaded();
        if (KnobRegistry.Find(id) is null && KnobDeprecations.Find(id) is { } retired)
        {
            Console.Error.WriteLine(KnobDeprecations.Warning(retired));
            if (retired.NewId is null) return null;
            id = retired.NewId;
            rawValue = KnobDeprecations.MapText(retired, rawValue);
        }
        object knob = KnobRegistry.Find(id)
            ?? throw new InvalidOperationException($"Unknown setting '{id}'. Run 'hartsy settings list' to see them all.");

        // Round-trip through the loader's own parse so "true"/"1"/"256" are read exactly as the file would read them.
        string probe = "{\"settings\":{" + JsonSerializer.Serialize(id) + ":"
            + JsonSerializer.Serialize(rawValue) + "}}";
        object? parsed;
        using (JsonDocument document = JsonDocument.Parse(probe))
        {
            parsed = ParseOne(document.RootElement.GetProperty("settings").EnumerateObject().First(), "(set)");
        }
        // The coerced value, not the raw one: two knobs CLAMP rather than reject, and a file holding a number the
        // engine would quietly narrow is exactly the kind of lie this rewrite is removing. Coerced from what was
        // given rather than read back through the knob, so a value a host or a request profile holds for the same
        // knob is never what gets written. Saving replaces a value set earlier in this process, a host's included:
        // it is the newer request.
        object? stored = KnobRegistry.Coerced(knob, parsed);
        KnobStore.SetByIdRaw(id, stored, "settings file");

        Dictionary<string, JsonElement> settings = new(StringComparer.Ordinal);
        string? profile = null;
        if (File.Exists(Path))
        {
            using JsonDocument existing = JsonDocument.Parse(File.ReadAllText(Path), new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip,
                AllowTrailingCommas = true,
            });
            if (existing.RootElement.TryGetProperty("profile", out JsonElement p) && p.ValueKind == JsonValueKind.String)
            {
                profile = p.GetString();
            }
            if (existing.RootElement.TryGetProperty("settings", out JsonElement s) && s.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty entry in s.EnumerateObject())
                {
                    if (KnobRegistry.Find(entry.Name) is null && KnobDeprecations.Find(entry.Name) is { } old)
                    {
                        // Rewritten under its replacement with the value mapped, dropped when removed or already named.
                        if (old.NewId is not null && !s.TryGetProperty(old.NewId, out _))
                            settings[old.NewId] = JsonSerializer.SerializeToElement(ParseRetired(entry, old, Path));
                        continue;
                    }
                    settings[entry.Name] = entry.Value.Clone();
                }
            }
        }

        using (MemoryStream buffer = new())
        {
            using (Utf8JsonWriter writer = new(buffer, new JsonWriterOptions { Indented = true }))
            {
                writer.WriteStartObject();
                if (profile is not null)
                {
                    writer.WriteString("profile", profile);
                }
                writer.WriteStartObject("settings");
                foreach ((string key, JsonElement value) in settings.Where(kv => !string.Equals(kv.Key, id, StringComparison.Ordinal))
                             .OrderBy(kv => kv.Key, StringComparer.Ordinal))
                {
                    writer.WritePropertyName(key);
                    value.WriteTo(writer);
                }
                writer.WritePropertyName(id);
                WriteValue(writer, stored);
                writer.WriteEndObject();
                writer.WriteEndObject();
            }
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(Path)!);
            string temp = Path + ".tmp";
            File.WriteAllBytes(temp, buffer.ToArray());
            File.Move(temp, Path, overwrite: true);
        }
        LoadedFrom = Path;
        return stored;
    }

    private static void WriteValue(Utf8JsonWriter writer, object? value)
    {
        switch (value)
        {
            case null: writer.WriteNullValue(); break;
            case bool b: writer.WriteBooleanValue(b); break;
            case int i: writer.WriteNumberValue(i); break;
            case long l: writer.WriteNumberValue(l); break;
            case float f: writer.WriteNumberValue(f); break;
            default: writer.WriteStringValue(value.ToString()); break;
        }
    }

    /// <summary>Parses and applies one settings document. Public so a host can supply settings it holds in memory.</summary>
    /// <remarks>A host's document lands on top of the settings file: the file is loaded first if nothing has loaded it
    /// yet, so a later first read cannot put the file's values back over the host's.</remarks>
    public static void Apply(string json, string origin = "(inline)")
    {
        // A no-op when the file load itself is the caller, which holds the lock with _applying set.
        EnsureLoaded();
        JsonDocument doc;
        try
        {
            doc = JsonDocument.Parse(json, new JsonDocumentOptions
            {
                CommentHandling = JsonCommentHandling.Skip,
                AllowTrailingCommas = true,
            });
        }
        catch (JsonException ex)
        {
            throw new InvalidOperationException($"Engine settings file '{origin}' is not valid JSON: {ex.Message}", ex);
        }
        using (doc)
        {
            JsonElement root = doc.RootElement;
            int applied = 0;
            if (root.TryGetProperty("profile", out JsonElement profileElement)
                && profileElement.ValueKind == JsonValueKind.String)
            {
                string name = profileElement.GetString()!;
                KnobProfile profile = KnobProfiles.ByName(name)
                    ?? throw new InvalidOperationException(
                        $"Engine settings file '{origin}' names unknown profile '{name}'. "
                        + $"Known profiles: {string.Join(", ", KnobProfiles.Names)}.");
                foreach ((string id, object? value) in profile.Values)
                {
                    KnobStore.SetByIdRaw(id, value, "settings file");
                    applied++;
                }
            }
            if (root.TryGetProperty("settings", out JsonElement settings)
                && settings.ValueKind == JsonValueKind.Object)
            {
                foreach (JsonProperty entry in settings.EnumerateObject())
                {
                    ApplyOne(entry, settings, origin);
                    applied++;
                }
            }
            LoadedCount = applied;
        }
    }

    private static void ApplyOne(JsonProperty entry, JsonElement settings, string origin)
    {
        if (KnobRegistry.Find(entry.Name) is null && KnobDeprecations.Find(entry.Name) is { } retired)
        {
            // Stderr, not the logger: the logger reads settings, and this runs while they load.
            Console.Error.WriteLine($"Engine settings file '{origin}': {KnobDeprecations.Warning(retired)}");
            if (retired.NewId is null || settings.TryGetProperty(retired.NewId, out _)) return;
            KnobStore.SetByIdRaw(retired.NewId, ParseRetired(entry, retired, origin), "settings file");
            return;
        }
        KnobStore.SetByIdRaw(entry.Name, ParseOne(entry, origin), "settings file");
    }

    /// <summary>A retired setting's value as its replacement's: the entry's text mapped, then parsed by the new setting.</summary>
    private static object? ParseRetired(JsonProperty entry, KnobDeprecations.Entry retired, string origin)
    {
        if (entry.Value.ValueKind == JsonValueKind.Null) return null;
        string text = entry.Value.ValueKind == JsonValueKind.String ? entry.Value.GetString()! : entry.Value.GetRawText();
        string mapped;
        try
        {
            mapped = KnobDeprecations.MapText(retired, text);
        }
        catch (InvalidOperationException ex)
        {
            throw new InvalidOperationException($"Engine settings file '{origin}': {ex.Message}", ex);
        }
        string probe = "{\"settings\":{" + JsonSerializer.Serialize(retired.NewId) + ":" + JsonSerializer.Serialize(mapped) + "}}";
        using JsonDocument document = JsonDocument.Parse(probe);
        return ParseOne(document.RootElement.GetProperty("settings").EnumerateObject().First(), origin);
    }

    /// <summary>One setting's value parsed to its knob's type, or an exception naming what is wrong with it.</summary>
    private static object? ParseOne(JsonProperty entry, string origin)
    {
        object? knob = KnobRegistry.Find(entry.Name)
            ?? throw new InvalidOperationException(
                $"Engine settings file '{origin}' sets unknown setting '{entry.Name}'. Run 'hartsy settings list'.");
        Type declared = knob.GetType().GetGenericArguments()[0];
        Type t = Nullable.GetUnderlyingType(declared) ?? declared;
        object? value = entry.Value.ValueKind switch
        {
            JsonValueKind.Null => null,
            JsonValueKind.True or JsonValueKind.False when t == typeof(bool) => entry.Value.GetBoolean(),
            JsonValueKind.Number when t == typeof(int) => entry.Value.GetInt32(),
            JsonValueKind.Number when t == typeof(long) => entry.Value.GetInt64(),
            JsonValueKind.Number when t == typeof(float) => entry.Value.GetSingle(),
            JsonValueKind.String when t == typeof(string) => entry.Value.GetString(),
            // Strings are accepted for every type so a value can be quoted, matching CLI --set.
            JsonValueKind.String => ParseString(entry.Value.GetString()!, t, entry.Name, origin),
            _ => throw new InvalidOperationException(
                $"Engine settings file '{origin}': setting '{entry.Name}' expects {t.Name}, got {entry.Value.ValueKind}."),
        };
        if (KnobRegistry.Rejection(knob, value) is { } rejection)
        {
            throw new InvalidOperationException($"Engine settings file '{origin}': {rejection}");
        }
        return value;
    }

    private static object ParseString(string raw, Type t, string id, string origin)
    {
        if (t == typeof(bool) && (raw is "1" or "0" || bool.TryParse(raw, out _)))
        {
            return raw is "1" || (bool.TryParse(raw, out bool b) && b);
        }
        if (t == typeof(int) && int.TryParse(raw, out int i)) { return i; }
        if (t == typeof(long) && long.TryParse(raw, out long l)) { return l; }
        if (t == typeof(float) && float.TryParse(raw, System.Globalization.NumberStyles.Float,
            System.Globalization.CultureInfo.InvariantCulture, out float f)) { return f; }
        throw new InvalidOperationException(
            $"Engine settings file '{origin}': setting '{id}' expects {t.Name}, got '{raw}'.");
    }
}
