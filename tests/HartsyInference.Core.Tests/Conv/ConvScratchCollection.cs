using Xunit;

namespace HartsyInference.Core.Tests.Conv;

/// <summary>The scratch allocation observer is process-wide.</summary>
[CollectionDefinition("ConvScratch", DisableParallelization = true)]
public sealed class ConvScratchCollection;
