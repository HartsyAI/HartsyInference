namespace HartsyInference.Engine.Recipes.Video;

/// <summary>Where a Duo run keeps the video decoder's weights, decided once at open by <see cref="DuoMemoryPlan.Placement"/>.</summary>
internal enum DuoDecoderPlacement
{
    /// <summary>Placed at the first video decode and kept on the device for the run, beside the denoise; the audio decoder is placed per call.</summary>
    Resident,

    /// <summary>Each decoder placed for its call and freed after it.</summary>
    PerCall,

    /// <summary>No placement: each decode uploads the weights its operations read.</summary>
    Streamed,
}
