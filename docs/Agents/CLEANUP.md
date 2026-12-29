# Cleanup and documentation

<cleanup>

Refactor for measured cost, duplication, boundary or ownership defects. Preserve public compatibility and
numerical tolerances. Benchmark performance changes before and after.

For docs, use the [map and maintenance rules](../README.md). Remove completed work after preserving unique
evidence. Check examples against current code, local links and heading targets. Avoid repeating shared rules.

</cleanup>

## Packaging

Check [metadata](../../Directory.Build.props) and the [publish workflow](../../.github/workflows/publish-nuget.yml).
Test Release packages in a fresh consumer on both target frameworks. CLI and API are unpackaged.
Use `UseLocalHartsy=true` for local extension work. Confirm the release is available on NuGet
before relying on it in SwarmUI.
