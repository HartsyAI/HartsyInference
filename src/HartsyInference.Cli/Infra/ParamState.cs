using System.Globalization;
using HartsyInference.Engine.Planning.Memory;

namespace HartsyInference.Cli.Infra;

/// <summary>Mutable, printable bag of generation parameters shared by the subcommands and the interactive REPL.</summary>
/// <remarks>Holds the global selectors (backend, model, output) plus the per-modality tunable keys. A key seeded empty
/// means "not chosen" — it is sent to the engine as null so the model family's own official default applies.</remarks>
public sealed class ParamState
{
    private readonly Dictionary<string, string> _values = new(StringComparer.OrdinalIgnoreCase);
    private readonly HashSet<string> _chosen = new(StringComparer.OrdinalIgnoreCase);

    /// <summary>Creates a param state seeded with the defaults for <paramref name="modality"/>.</summary>
    public ParamState(Modality modality)
    {
        Modality = modality;
        ApplyDefaults(modality);
    }

    /// <summary>The modality whose defaults and tunables are currently loaded.</summary>
    public Modality Modality { get; private set; }

    /// <summary>Backend selector: auto, cpu, cuda, or vulkan.</summary>
    public string Backend { get; set; } = "auto";

    /// <summary>Explicit memory limits for this invocation.</summary>
    public MemoryPolicy? Memory { get; init; }

    /// <summary>Selected model id (catalog id) or a local/HF path; null means "use the modality default".</summary>
    public string? Model { get; set; }

    /// <summary>Directory generated artifacts are written to; null means the repo/cwd default.</summary>
    public string? OutputDir { get; set; }

    /// <summary>The per-modality tunable keys and their current string values.</summary>
    public IReadOnlyDictionary<string, string> Values => _values;

    /// <summary>Re-seeds the tunables for a new modality (used when the REPL switches command family).</summary>
    public void SwitchModality(Modality modality)
    {
        Modality = modality;
        ApplyDefaults(modality);
    }

    /// <summary>Restores the tunables to the defaults for the current modality, leaving backend/model/output intact.</summary>
    public void Reset() => ApplyDefaults(Modality);

    /// <summary>Sets a tunable. Returns false when the key is not a recognized tunable for the current modality.</summary>
    public bool TrySet(string key, string value)
    {
        if (!_values.ContainsKey(key))
            return false;
        _values[key] = value;
        _chosen.Add(key);
        return true;
    }

    /// <summary>True when the user set <paramref name="key"/> (a flag or a REPL <c>/set</c>), as opposed to the value the modality seeds it with.</summary>
    public bool WasChosen(string key) => _chosen.Contains(key);

    /// <summary>Adds or overwrites a tunable regardless of whether it was seeded (used by command binders).</summary>
    public void Put(string key, string value)
    {
        _values[key] = value;
        _chosen.Add(key);
    }

    /// <summary>Gets a tunable's raw string value, or null when unset.</summary>
    public string? Get(string key) => _values.TryGetValue(key, out string? v) ? v : null;

    /// <summary>Gets a tunable as an int, falling back when unset or unparseable.</summary>
    public int GetInt(string key, int fallback) =>
        _values.TryGetValue(key, out string? v) && int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int i) ? i : fallback;

    /// <summary>Gets a tunable as a float, falling back when unset or unparseable.</summary>
    public float GetFloat(string key, float fallback) =>
        _values.TryGetValue(key, out string? v) && float.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out float f) ? f : fallback;

    /// <summary>Gets a tunable as an int, or null when the user never set it — the engine then applies the model family's own default.</summary>
    public int? GetIntOrNull(string key) =>
        _values.TryGetValue(key, out string? v) && int.TryParse(v, NumberStyles.Integer, CultureInfo.InvariantCulture, out int i) ? i : null;

    /// <summary>Gets a tunable as a float, or null when the user never set it — the engine then applies the model family's own default.</summary>
    public float? GetFloatOrNull(string key) =>
        _values.TryGetValue(key, out string? v) && float.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out float f) ? f : null;

    /// <summary>Gets a tunable as a double, or null when the user never set it — the engine then applies the model family's own default.</summary>
    public double? GetDoubleOrNull(string key) =>
        _values.TryGetValue(key, out string? v) && double.TryParse(v, NumberStyles.Float, CultureInfo.InvariantCulture, out double d) ? d : null;

    /// <summary>Gets a tunable as a non-empty string, or null when the user never set it.</summary>
    public string? GetStringOrNull(string key) =>
        _values.TryGetValue(key, out string? v) && v.Length > 0 ? v : null;

    /// <summary>Gets a tunable as a bool, or null when the user never set it (or it does not parse) — the engine then applies the model's own default.</summary>
    public bool? GetBoolOrNull(string key) =>
        _values.TryGetValue(key, out string? v) && bool.TryParse(v, out bool b) ? b : null;

    /// <summary>Gets a tunable as a bool, falling back when unset or unparseable.</summary>
    public bool GetBool(string key, bool fallback) =>
        _values.TryGetValue(key, out string? v) && bool.TryParse(v, out bool b) ? b : fallback;

    private void ApplyDefaults(Modality modality)
    {
        _chosen.Clear();
        _values.Clear();
        switch (modality)
        {
            case Modality.Image:
                _values["width"] = "";
                _values["height"] = "";
                _values["steps"] = "";
                _values["cfg"] = "";
                _values["sampler"] = "";
                _values["scheduler"] = "";
                _values["sigma-shift"] = "";
                _values["seed"] = "-1";
                _values["negative"] = "";
                break;
            case Modality.Text:
                _values["max-tokens"] = "256";
                // Empty = the model family recommendation, applied by the engine.
                _values["temperature"] = "";
                _values["top-p"] = "";
                _values["seed"] = "-1";
                _values["graph-decode"] = "false";
                _values["system"] = "";
                _values["image"] = "";
                _values["top-k"] = "";
                _values["min-p"] = "";
                _values["repetition-penalty"] = "";
                _values["presence-penalty"] = "";
                _values["frequency-penalty"] = "";
                _values["repeat-last-n"] = "";
                _values["thinking"] = "";
                _values["hide-thinking"] = "false";
                _values["low-vram-quant"] = "false";
                _values["always-free-memory"] = "false";
                break;
            case Modality.Speech:
                _values["voice"] = "default";
                _values["speed"] = "1.0";
                _values["reference"] = "";
                _values["ref-text"] = "";
                _values["references"] = "";
                _values["history"] = "";
                _values["save-turns"] = "";
                _values["exaggeration"] = "";
                _values["nfe-step"] = "";
                _values["cfg-scale"] = "";
                _values["instruction"] = "";
                _values["duration"] = "";
                break;
            case Modality.Music:
                // Empty = the model's recipe duration, like every other music knob below.
                _values["duration"] = "";
                _values["seed"] = "-1";
                // Empty = "the model decides". TrySet refuses a key that is not already present, so every knob the
                // REPL should be able to set has to be seeded here even when it has no CLI default.
                _values["steps"] = "";
                _values["cfg-scale"] = "";
                _values["temperature"] = "";
                _values["top-k"] = "";
                _values["top-p"] = "";
                _values["repetition-penalty"] = "";
                _values["cot"] = "";
                _values["abc"] = "";
                _values["abc-temperature"] = "";
                _values["abc-top-p"] = "";
                _values["abc-top-k"] = "";
                _values["abc-repetition-penalty"] = "";
                _values["abc-max-tokens"] = "";
                _values["penalty-window"] = "";
                _values["min-tokens"] = "";
                _values["genre"] = "";
                _values["bpm"] = "";
                _values["key"] = "";
                _values["time-signature"] = "";
                _values["language"] = "";
                _values["whole-song"] = "false";
                _values["wav-format"] = "";
                _values["save-stages"] = "false";
                _values["save-stages-file"] = "";
                _values["from-stages"] = "";
                _values["stage"] = "";
                _values["vae"] = "";
                _values["score-only"] = "false";
                _values["cover"] = "";
                _values["keep-harmony"] = "false";
                _values["instrumental"] = "false";
                break;
            case Modality.Transcribe:
                _values["language"] = "en";
                _values["translate"] = "false";
                _values["timestamps"] = "false";
                _values["json"] = "false";
                break;
            case Modality.Vision:
                _values["mode"] = "embed";
                _values["confidence"] = "0.25";
                break;
            case Modality.Video:
                _values["width"] = "";
                _values["height"] = "";
                _values["steps"] = "";
                _values["cfg"] = "";
                _values["frames"] = "";
                _values["fps"] = "";
                _values["negative"] = "";
                _values["seed"] = "-1";
                break;
            case Modality.Mesh:
                _values["grid"] = "0";
                _values["steps"] = "0";
                _values["seed"] = "-1";
                break;
            case Modality.World:
                // Unset: the engine's world plan applies the model's own defaults (Oasis 16 frames and 10 steps,
                // SANA-WM 161 frames and 60 steps). A seeded value here would read as a request and override them.
                _values["frames"] = "";
                _values["steps"] = "";
                _values["seed"] = "-1";
                break;
            case Modality.VoiceConvert:
                _values["target-path"] = "";
                _values["pitch-shift"] = "0";
                break;
            case Modality.Fx:
                _values["mode"] = "separate";
                _values["lambda"] = "";
                _values["tau"] = "";
                _values["seed"] = "-1";
                break;
            case Modality.Restore:
                _values["width"] = "";
                _values["height"] = "";
                _values["clip-frames"] = "";
                _values["overlap"] = "";
                _values["strength"] = "";
                _values["fps"] = "";
                _values["seed"] = "-1";
                break;
            case Modality.LiveMusic:
                // Empty = the model's own value; the seed is fixed so a rendered stream repeats.
                _values["seconds"] = "";
                _values["then"] = "";
                _values["seed"] = "0";
                _values["temperature"] = "";
                _values["top-k"] = "";
                _values["style-guidance"] = "";
                break;
        }
    }
}
