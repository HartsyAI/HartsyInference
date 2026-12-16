using System.Security.Cryptography;

namespace HartsyInference.ModelAssets.Tflite;

/// <summary>A borrowed view of one operator's options table. Fields are addressed by their schema field id (for
/// <c>WhileOptions</c>, 0 is <c>cond_subgraph_index</c> and 1 is <c>body_subgraph_index</c>); an absent field reads as
/// the supplied default, which must be the schema default. Valid only while the owning model is open.</summary>
public readonly struct TfliteOptions
{
    private readonly TfliteModel? _model;
    private readonly long _table;

    internal TfliteOptions(TfliteModel model, byte unionType, long table)
    {
        _model = model;
        UnionType = unionType;
        _table = table;
    }

    /// <summary>The union discriminator (the <c>BuiltinOptions</c> or <c>BuiltinOptions2</c> member index); 0 when
    /// the operator has no options of this kind.</summary>
    public byte UnionType { get; }

    /// <summary>Whether an options table is present.</summary>
    public bool IsPresent => _model is not null && _table >= 0;

    /// <summary>Reads an <c>int</c> or enum-as-int field.</summary>
    public int GetInt32(int field, int defaultValue = 0) =>
        IsPresent ? View.ReadInt32Field(_table, field, defaultValue) : defaultValue;

    /// <summary>Reads a <c>float</c> field.</summary>
    public float GetSingle(int field, float defaultValue = 0f) =>
        IsPresent ? View.ReadSingleField(_table, field, defaultValue) : defaultValue;

    /// <summary>Reads a <c>bool</c> field.</summary>
    public bool GetBool(int field, bool defaultValue = false) =>
        IsPresent && View.ReadBoolField(_table, field, defaultValue);

    /// <summary>Reads a <c>byte</c> or byte-sized enum field, such as <c>fused_activation_function</c>.</summary>
    public byte GetByte(int field, byte defaultValue = 0) =>
        IsPresent ? View.ReadByteField(_table, field, defaultValue) : defaultValue;

    /// <summary>Reads an <c>[int]</c> field; empty when absent.</summary>
    public int[] GetInt32Array(int field) => IsPresent ? View.ReadInt32VectorField(_table, field) : [];

    /// <summary>Reads a <c>string</c> field; null when absent.</summary>
    public string? GetString(int field) => IsPresent ? View.ReadStringField(_table, field) : null;

    /// <summary>Appends every present field's id and stored bytes to <paramref name="hash"/>; used to fingerprint
    /// options without knowing their schema. Offset-typed fields contribute their stored relative offset.</summary>
    internal void HashRawFields(IncrementalHash hash)
    {
        if (IsPresent)
        {
            View.HashRawFields(_table, hash);
        }
    }

    private FlatBufferView View => _model!.View;
}
