namespace HartsyInference.ModelAssets.Json;

/// <summary>An insertion-ordered JSON object; a repeated key keeps its first position and takes the last value, as a Python dict does.</summary>
public sealed class PyDict
{
    private readonly List<string> _keys = [];
    private readonly Dictionary<string, object?> _values = new(StringComparer.Ordinal);

    /// <summary>Number of keys.</summary>
    public int Count => _keys.Count;

    /// <summary>Keys in insertion order.</summary>
    public IReadOnlyList<string> Keys => _keys;

    /// <summary>Whether <paramref name="key"/> is present.</summary>
    public bool ContainsKey(string key) => _values.ContainsKey(key);

    /// <summary>Looks up <paramref name="key"/>.</summary>
    public bool TryGetValue(string key, out object? value) => _values.TryGetValue(key, out value);

    /// <summary>Sets <paramref name="key"/>; a new key goes last, an existing one keeps its position.</summary>
    public void Set(string key, object? value)
    {
        if (!_values.ContainsKey(key))
            _keys.Add(key);
        _values[key] = value;
    }

    /// <summary>Removes <paramref name="key"/> and returns its value, or null when it is absent.</summary>
    public object? Pop(string key)
    {
        if (!_values.Remove(key, out object? value))
            return null;
        _keys.Remove(key);
        return value;
    }

    /// <summary>The value of <paramref name="key"/>, or null when it is absent.</summary>
    public object? Get(string key) => _values.TryGetValue(key, out object? value) ? value : null;
}
