namespace HartsyInference.Engine.Services;

/// <summary>One word of the user's speech on the session timeline, assigned to the 0.708 s chunk it starts in.</summary>
/// <param name="Text">The word as spoken, without surrounding spaces.</param>
/// <param name="StartSeconds">Start, in seconds from the first sample of the session.</param>
/// <param name="EndSeconds">End, in seconds from the first sample of the session.</param>
/// <param name="ChunkIndex">Zero-based index of the chunk that contains <paramref name="StartSeconds"/>.</param>
/// <param name="IsFinal">True once the word is committed and will not be revised; a word near the live edge is not.</param>
public readonly record struct DuoUserSpeechWord(string Text, double StartSeconds, double EndSeconds, int ChunkIndex, bool IsFinal);
