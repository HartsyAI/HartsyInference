using HartsyInference.Audio.Models.Music;

namespace HartsyInference.Audio.Pipelines;

/// <summary>Where to start a run and what it starts from.</summary>
/// <param name="From">The first stage that runs again: <see cref="Yue2Stage.Semantic"/>, <see cref="Yue2Stage.Acoustic"/> or <see cref="Yue2Stage.Decode"/>.</param>
/// <param name="Stages">The saved outputs of every stage before it.</param>
public sealed record Yue2Resume(Yue2Stage From, Yue2Stages Stages);
