using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Tests.Registry;
using Xunit;

namespace HartsyInference.Engine.Tests.PlacementChecks;

/// <summary>The per-pipeline memory line says when a model that declares block streaming runs on a backend without a streaming cache (Vulkan, CPU),
/// so "model supports BlockStreaming" is not read as the backend streaming.</summary>
public sealed class MemorySupportReportStreamingNoteTests
{
    [Fact]
    public void AStreamingModelOnABackendWithoutAStreamingCache_IsToldTheBlocksStayResident()
    {
        using CpuBackend cpu = new();
        string note = MemorySupportReport.BackendStreamingNote(cpu, MemoryCapabilities.BlockStreaming);
        Assert.Contains("has no streaming weight cache, so every block is uploaded and stays resident", note);
    }

    [Fact]
    public void AModelWithoutStreaming_OrABackendThatStreams_GetsNoNote()
    {
        using CpuBackend cpu = new();
        Assert.Equal("", MemorySupportReport.BackendStreamingNote(cpu, MemoryCapabilities.None));
        MovieRollDitFitTests.FakeDevice streaming = MovieRollDitFitTests.FakeDevice.Create(totalBytes: 1L << 30, freeBytes: 1L << 30, streams: true);
        Assert.Equal("", MemorySupportReport.BackendStreamingNote(streaming.Backend, MemoryCapabilities.BlockStreaming));
    }
}
