namespace HartsyInference.Audio.Models.Music;

/// <summary>A song as the language model wrote it: the plan and the music tokens the flow stage renders.</summary>
/// <param name="Plan">The plan, with the fields the request gave.</param>
/// <param name="Duration">The planned length in seconds, which conditions the flow stage; the audio is as long as the codes.</param>
/// <param name="Score">The score in ABC notation, or null when the request wanted none or the model wrote no complete bar.</param>
/// <param name="ScoreTruncated">The model did not end its score, so the song has its complete bars only, or no score.</param>
/// <param name="Codes">Music tokens in <c>[0, 32768)</c>, 25 for a second.</param>
public sealed record AceFlashSong(AceFlashPlan Plan, double Duration, string? Score, bool ScoreTruncated, int[] Codes);
