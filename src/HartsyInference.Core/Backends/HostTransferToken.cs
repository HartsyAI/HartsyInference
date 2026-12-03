namespace HartsyInference.Core.Backends;

/// <summary>A point an <see cref="IHostRowTransfer"/> copy or fence reaches; consumed once. <see cref="None"/> needs no wait.</summary>
public readonly record struct HostTransferToken(nint Handle)
{
    /// <summary>The token of a copy that is already done.</summary>
    public static HostTransferToken None => default;

    /// <summary>True when there is nothing to wait for.</summary>
    public bool IsNone => Handle == 0;
}
