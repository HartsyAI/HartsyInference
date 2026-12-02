namespace HartsyInference.Engine.Planning.Memory;

/// <summary>How a generation's host memory fits the machine.</summary>
public enum HostMemoryVerdict
{
    /// <summary>The machine's memory could not be read, so nothing is claimed and nothing is refused.</summary>
    Unknown,

    /// <summary>Fits with room to spare.</summary>
    Fits,

    /// <summary>Fits the machine but not what is free now (or, on Windows, the commit it can grant without growing the page file):
    /// it runs, paging while other programs hold memory.</summary>
    Tight,

    /// <summary>The copies the run owns exceed the machine's RAM less a reserve: it would page for the whole run or fail to commit.</summary>
    Infeasible,
}
