namespace HartsyInference.API.Endpoints;

/// <summary>Body of <c>/v1/native/music/score/validate</c>.</summary>
public sealed class NativeScoreValidateRequest
{
    /// <summary>The ABC score text, at most <see cref="HartsyInference.Engine.Services.ScoreService.MaxTextChars"/> characters.</summary>
    public required string Text { get; set; }
}
