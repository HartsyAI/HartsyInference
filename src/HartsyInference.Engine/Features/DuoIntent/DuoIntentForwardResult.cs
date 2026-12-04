namespace HartsyInference.Engine.Features.DuoIntent;

/// <summary>What one Intent forward returns.</summary>
/// <param name="Rows">The selected rows, <c>[selected, hidden]</c> row-major.</param>
/// <param name="NextToken">The greedy next token after the segment.</param>
public readonly record struct DuoIntentForwardResult(float[] Rows, int NextToken);
