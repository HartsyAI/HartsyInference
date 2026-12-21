using System.Text.Json.Serialization;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Engine.Audio;

/// <summary>The JSON shapes of a bundle's notes, source-generated.</summary>
[JsonSerializable(typeof(Dictionary<string, string>))]
[JsonSerializable(typeof(string[]))]
[JsonSerializable(typeof(CheckpointIdentity))]
internal sealed partial class StageBundleJsonContext : JsonSerializerContext;
