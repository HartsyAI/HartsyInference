using HartsyInference.Core.Configuration;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tests.Distributed;
using HartsyInference.Cuda;
using HartsyInference.LLM.Tests.Kimi;
using Xunit.Abstractions;

namespace HartsyInference.Tools.NcclProbe;

/// <summary>Run one two-device integration case per process. Missing hardware and host fallback fail this probe.</summary>
internal static class Program
{
    private static int Main(string[] args)
    {
        if (args.Length != 1 || args[0] is not ("collectives" or "kimi"))
        {
            Console.Error.WriteLine("Expected collectives or kimi.");
            return 2;
        }
        using IDisposable knobs = KnobProfile.Create("nccl-probe").With(EngineKnobs.AllowDownloads, false)
            .With(EngineKnobs.CublasAutofetch, false).With(EngineKnobs.CudnnAutofetch, false).Push();
        bool nccl = false;
        Logs.SetLogger((level, line) =>
        {
            Console.WriteLine($"[{level}] {line}");
            if (line.StartsWith("[Collective] transport=nccl ", StringComparison.Ordinal)) nccl = true;
        });
        try
        {
            if (!CudaContext.IsAvailable() || CudaContext.GetDeviceCount() < 2)
                throw new InvalidOperationException($"Two usable CUDA devices are required. {CudaContext.LastUnavailableReason}");
            if (args[0] == "collectives")
                new NcclAllToAllTests(new Output()).TwoGpus_AllToAll_DeliversEveryChunk();
            else
            {
                using KimiK31ShardedCudaTests test = new();
                test.TwoRanks_CudaShardedCheckpoint_MatchesTheCpuLogits();
            }
            if (!nccl) throw new InvalidOperationException("Required NCCL transport was not selected.");
            Console.WriteLine($"PASS {args[0]}");
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error);
            return 1;
        }
    }

    private sealed class Output : ITestOutputHelper
    {
        public void WriteLine(string message) => Console.WriteLine(message);
        public void WriteLine(string format, params object[] args) => Console.WriteLine(format, args);
    }
}
