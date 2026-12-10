namespace HartsyInference.LLM.Transformer;

/// <summary>How the host router divides the selected weights by their sum when <see cref="MoeConfig.NormTopKProb"/> is set.</summary>
public enum RenormConvention
{
    /// <summary><c>w / max(sum, 1e-20)</c>: the divisor is the sum itself unless every selected score underflows.</summary>
    MaxClamp,

    /// <summary><c>w / (sum + epsilon)</c> with <see cref="MoeConfig.RenormEpsilon"/> (Ergo, DeepSeek-V3, and the device router).</summary>
    AddEpsilon,
}
