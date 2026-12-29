using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine.Tests.Registry;

/// <summary>Listings and case-insensitive lookups share one model per public ID across all modalities.</summary>
public sealed class CatalogIdentityTests
{
    [Fact]
    public void EveryListedIdNamesExactlyOneModel()
    {
        HashSet<string> seen = new(StringComparer.OrdinalIgnoreCase);
        foreach (CatalogEntry entry in ModelCatalog.All)
        {
            Assert.True(seen.Add(entry.Id), $"Duplicate catalog ID '{entry.Id}'.");
            Assert.Same(entry, ModelCatalog.Find(entry.Id));
        }
    }
}
