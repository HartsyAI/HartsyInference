namespace HartsyInference.Diffusion.Models.Duo;

/// <summary>Which of Duo's two decoders a decode call runs, so a caller can place only that decoder's weights.</summary>
public enum DuoCodecKind
{
    Video,
    Audio,
}
