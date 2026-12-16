namespace HartsyInference.API.Endpoints;

/// <summary>Body of <c>/v1/native/music/score/transform</c>.</summary>
public sealed class NativeScoreTransformRequest
{
    /// <summary>The ABC score text, at most <see cref="HartsyInference.Engine.Services.ScoreService.MaxTextChars"/> characters.</summary>
    public required string Text { get; set; }

    /// <summary><c>stripChords</c> or <c>instrumental</c>.</summary>
    public required string Operation { get; set; }

    /// <summary>For <c>stripChords</c>: <c>vocal</c> or <c>ins</c> keeps only that voice's melody; null keeps both.</summary>
    public string? KeepVoice { get; set; }

    /// <summary>For <c>instrumental</c>: <c>vocal</c> (default) or <c>error</c>.</summary>
    public string? Overlap { get; set; }

    /// <summary>For <c>instrumental</c>: write the score without chord symbols.</summary>
    public bool DropChords { get; set; }
}
