# Contributing

Use Git and the .NET 10 SDK. Libraries target net8.0 and net10.0, tests net10.0.
Read [AGENTS.md](AGENTS.md) and follow the [draft PR workflow](docs/Agents/AGENTS.md#shipping-a-change).

Run `dotnet build`, then the [CPU filter and relevant test lanes](docs/CODE_STYLE.md#testing).
GPU tests need hardware, [built kernels](docs/Agents/KERNEL.md) and sometimes checkpoints.
For docs, check links, examples and claims.

Include the change and checks in your PR. For bugs, give a minimal reproduction, OS, .NET version,
GPU and driver, checkpoint and settings. For performance, record a matched external baseline in
[scoreboards](benchmarks/scoreboards/). Contributions use the [MIT licence](LICENSE).
