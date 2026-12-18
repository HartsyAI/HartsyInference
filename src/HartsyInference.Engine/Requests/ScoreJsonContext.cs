using System.Text.Json.Serialization;
using HartsyInference.Audio.Notation;

namespace HartsyInference.Engine.Requests;

/// <summary>Source-generated JSON for the score tools' results: camelCase names, enums as strings.</summary>
[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.CamelCase, WriteIndented = true, UseStringEnumConverter = true,
    DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull)]
[JsonSerializable(typeof(ScoreValidationReport))]
[JsonSerializable(typeof(ScoreComparison))]
[JsonSerializable(typeof(InstrumentalResult))]
[JsonSerializable(typeof(ScorePlanResult))]
public sealed partial class ScoreJsonContext : JsonSerializerContext;
