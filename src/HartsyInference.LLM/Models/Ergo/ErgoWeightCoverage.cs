using System.Globalization;
using HartsyInference.LLM.Transformer;

namespace HartsyInference.LLM.Models.Ergo;

/// <summary>What an Ergo checkpoint's tensors map to: key-level coverage, plus the shape and dtype checks the layout adds on top.</summary>
/// <param name="Keys">Mapped keys, the MXFP4 scale companions, unmapped keys and missing parameters. No key is intentionally ignored: both released layouts carry exactly the keys the model reads.</param>
/// <param name="ShapeMismatches">Tensors whose shape, or whose byte count for that shape and dtype, differs from the config's.</param>
/// <param name="DtypeMismatches">Tensors whose storage dtype differs from the layout's.</param>
public sealed record ErgoWeightCoverage(CheckpointKeyCoverage Keys, IReadOnlyList<string> ShapeMismatches, IReadOnlyList<string> DtypeMismatches)
{
    /// <summary>Fails when any key feeds nothing, any parameter has no key, or any shape or dtype disagrees, naming the first few of each.</summary>
    /// <exception cref="InvalidDataException">The checkpoint and the config do not match.</exception>
    public void RequireComplete()
    {
        if (Keys.Unmapped.Count == 0 && Keys.Missing.Count == 0 && ShapeMismatches.Count == 0 && DtypeMismatches.Count == 0) return;
        throw new InvalidDataException(string.Create(CultureInfo.InvariantCulture,
            $"The Ergo checkpoint does not match the config: {Keys.Unmapped.Count} unmapped key(s) [{string.Join(", ", Keys.Unmapped.Take(6))}], "
            + $"{Keys.Missing.Count} missing [{string.Join(", ", Keys.Missing.Take(6))}], {ShapeMismatches.Count} shape mismatch(es) "
            + $"[{string.Join("; ", ShapeMismatches.Take(4))}], {DtypeMismatches.Count} dtype mismatch(es) [{string.Join("; ", DtypeMismatches.Take(4))}]."));
    }
}
