namespace HartsyInference.Engine.Recipes.Video;

/// <summary>What a Bernini-R request asks for, read off which media it carries and its frame count.</summary>
internal enum BerniniTask
{
    /// <summary>A prompt alone, one frame.</summary>
    TextToImage,

    /// <summary>A prompt alone.</summary>
    TextToVideo,

    /// <summary>An init image at one frame: the picture is edited.</summary>
    ImageEdit,

    /// <summary>Reference images, one frame.</summary>
    ReferenceToImage,

    /// <summary>Reference images.</summary>
    ReferenceToVideo,

    /// <summary>One source video.</summary>
    VideoEdit,

    /// <summary>Source videos with reference images.</summary>
    VideoEditWithReferences,

    /// <summary>Several videos: the later ones are put into the first.</summary>
    VideoInsertion,
}
