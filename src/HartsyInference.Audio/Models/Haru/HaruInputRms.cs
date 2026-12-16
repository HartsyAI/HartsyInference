namespace HartsyInference.Audio.Models.Haru;

/// <summary>The root mean square, over the hidden width, of the last position's token embedding and of what the model's and the user's audio streams added
/// to it.</summary>
internal readonly record struct HaruInputRms(float Token, float ModelStream, float UserStream);
