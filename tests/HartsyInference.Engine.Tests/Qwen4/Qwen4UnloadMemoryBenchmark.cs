using System.Diagnostics;
using System.Globalization;
using System.Runtime;
using System.Runtime.InteropServices;
using System.Text;
using HartsyInference.Core.Memory.Host;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Engine.Tests.Qwen4;

/// <summary>Loads the real qwen4exp GGUF through one long-lived engine, answers a short prompt, unloads it the way a host's "free memory" call
/// does (<see cref="Services.ITextService.Unload"/> with no device), and records what the process still holds, for several cycles in a row.
/// Each record splits the resident set by kind (/proc/self/status), names the largest mappings (/proc/self/smaps), and reads the managed heap,
/// the native allocator (glibc <c>mallinfo2</c>), the engine's host-memory counters and the cgroup, so what stays after an unload can be put
/// on an owner. Linux records the most; elsewhere only the process totals are read.</summary>
/// <remarks>Environment (beside <see cref="Qwen4RealWeightsGpuTests"/>' <c>QWEN4_GGUF_PATH</c>, <c>QWEN4_DEVICE</c> and <c>QWEN4_PLACEMENT</c>):
/// <list type="bullet">
/// <item><c>QWEN4_UNLOAD_CYCLES</c>: load, answer, unload cycles, default 3.</item>
/// <item><c>QWEN4_UNLOAD_TOKENS</c>: the reply length of each answer, default 48.</item>
/// <item><c>QWEN4_UNLOAD_FOLLOWUP</c>: 1 sends a second turn on the same conversation key, so the retained prefix cache is filled before
/// the unload.</item>
/// <item><c>QWEN4_UNLOAD_IMAGE</c>: 1 adds an image turn to each cycle (the model's mmproj sidecar must sit beside it).</item>
/// <item><c>QWEN4_UNLOAD_ALWAYS_FREE</c>: 1 sends every request with <c>AlwaysFreeMemory</c>, so each request loads and frees the model
/// and the cycle's records are taken after its last request.</item>
/// <item><c>QWEN4_UNLOAD_DROP_CACHE</c>: 1 advises the model files' clean page cache away before each load, so a container whose memory limit
/// counts the page cache admits the load on what processes hold.</item>
/// <item><c>QWEN4_UNLOAD_OUT</c>: the report file; the report is also written to the test output.</item>
/// <item><c>QWEN4_UNLOAD_MAX_GROWTH_MB</c>: when set, fails if the resident set after the last unload exceeds the one before the first load
/// by more than this.</item>
/// </list>
/// Run it with the garbage collector the host uses (<c>DOTNET_gcServer=1</c> for an ASP.NET Core host such as SwarmUI).</remarks>
[Trait("Category", "GpuBenchmark")]
[Trait("Category", "Integration")]
public sealed partial class Qwen4UnloadMemoryBenchmark(ITestOutputHelper output)
{
    private const int TopMappings = 14;

    /// <summary>Every request frees its model when it ends (<see cref="TextRequest.AlwaysFreeMemory"/>), set from <c>QWEN4_UNLOAD_ALWAYS_FREE</c>.</summary>
    private static bool _alwaysFree;

    [Qwen4RealWeightsFact(needsProbePrompt: false)]
    public async Task LoadAnswerUnload_Cycles_RecordsWhatTheProcessKeeps()
    {
        string path = Environment.GetEnvironmentVariable("QWEN4_GGUF_PATH")!;
        string device = Environment.GetEnvironmentVariable("QWEN4_DEVICE") is { Length: > 0 } d ? d.Trim().ToLowerInvariant() : "cuda:0";
        string? placement = Environment.GetEnvironmentVariable("QWEN4_PLACEMENT") is { Length: > 0 } p ? p.Trim().ToLowerInvariant() : null;
        int cycles = ReadInt("QWEN4_UNLOAD_CYCLES", 3);
        int tokens = ReadInt("QWEN4_UNLOAD_TOKENS", 48);
        bool followUp = Environment.GetEnvironmentVariable("QWEN4_UNLOAD_FOLLOWUP") == "1";
        bool dropCache = Environment.GetEnvironmentVariable("QWEN4_UNLOAD_DROP_CACHE") == "1";
        bool image = Environment.GetEnvironmentVariable("QWEN4_UNLOAD_IMAGE") == "1";
        _alwaysFree = Environment.GetEnvironmentVariable("QWEN4_UNLOAD_ALWAYS_FREE") == "1";
        List<Snapshot> records = [];
        StringBuilder log = new();
        string knobs = Environment.GetEnvironmentVariable("HARTSY_GPU_TEST_KNOBS") ?? "";
        log.AppendLine(CultureInfo.InvariantCulture, $"model {Path.GetFileName(path)} device {device} placement {placement ?? "(auto)"} "
            + $"cycles {cycles} tokens {tokens} followUp {followUp} image {image} alwaysFree {_alwaysFree} "
            + $"serverGC {GCSettings.IsServerGC} knobs '{knobs}'");
        records.Add(Snapshot.Take("start"));
        Exception? failure = null;
        using (InferenceEngine engine = new(device))
        {
            records.Add(Snapshot.Take("engine"));
            ModelSpec spec = new() { Requested = path, Modality = Modality.Text, LocalPath = path };
            for (int cycle = 1; cycle <= cycles && failure is null; cycle++)
            {
                Stopwatch clock = Stopwatch.StartNew();
                string key = $"unload-bench-{cycle}";
                if (dropCache)
                    log.AppendLine(CultureInfo.InvariantCulture, $"cycle {cycle}: dropped {DropFilePages(path) >> 20} MB of the model's page cache");
                try
                {
                    TextResult first = await engine.Text.GenerateAsync(spec, Request(device, placement, tokens, key,
                        [new TextMessage { Role = TextRole.User, Content = "Name three rivers in Europe and one fact about each." }]));
                    Assert.True(first.CompletionTokens > 0, $"Cycle {cycle}: the first answer is empty.");
                    if (followUp)
                    {
                        TextResult second = await engine.Text.GenerateAsync(spec, Request(device, placement, tokens, key,
                        [
                            new TextMessage { Role = TextRole.User, Content = "Name three rivers in Europe and one fact about each." },
                            new TextMessage { Role = TextRole.Assistant, Content = first.Text },
                            new TextMessage { Role = TextRole.User, Content = "Which of them is the longest?" },
                        ]));
                        Assert.True(second.CompletionTokens > 0, $"Cycle {cycle}: the follow-up answer is empty.");
                    }
                    if (image)
                    {
                        TextResult seen = await engine.Text.GenerateAsync(spec, Request(device, placement, tokens, key + "-image",
                            [new TextMessage { Role = TextRole.User, Content = "Describe this picture in one sentence.", Images = [Gradient()] }]));
                        Assert.True(seen.CompletionTokens > 0, $"Cycle {cycle}: the image answer is empty.");
                    }
                    log.AppendLine(CultureInfo.InvariantCulture,
                        $"cycle {cycle}: loaded and answered in {clock.Elapsed.TotalSeconds:F1} s ({first.CompletionTokens} tokens)");
                }
                catch (Exception ex)
                {
                    // A refused or failed load is the finding: record what the process held when it happened, then report it.
                    failure = ex;
                    log.AppendLine(CultureInfo.InvariantCulture, $"cycle {cycle}: FAILED: {ex.Message}");
                    records.Add(Snapshot.Take($"c{cycle} failed"));
                    break;
                }
                records.Add(Snapshot.Take($"c{cycle} loaded"));
                // With the per-request free every request already unloaded its model, so there is nothing left to unload.
                if (!_alwaysFree) Assert.True(engine.Text.Unload(), $"Cycle {cycle}: Unload freed nothing.");
                records.Add(Snapshot.Take($"c{cycle} unloaded"));
                GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
                GC.WaitForPendingFinalizers();
                records.Add(Snapshot.Take($"c{cycle} +gc"));
                Console.Error.WriteLine($"[unload-bench] {records[^3].Brief()} | {records[^2].Brief()} | {records[^1].Brief()}");
            }
            // Diagnostic only, after the last cycle: what the native allocator keeps of memory already freed.
            if (MallInfo.TrimAvailable)
            {
                MallInfo.Trim();
                records.Add(Snapshot.Take("last +trim"));
            }
        }
        records.Add(Snapshot.Take("engine disposed"));
        string report = Report(log.ToString(), records);
        output.WriteLine(report);
        if (Environment.GetEnvironmentVariable("QWEN4_UNLOAD_OUT") is { Length: > 0 } outPath) File.WriteAllText(outPath, report);
        // TODO(qwen4): this fails when the GPU lacks the free memory for the load; it should skip with a message naming the free and needed bytes, as the
        // real-weight facts skip without a file. Tell a refused-for-memory load (an expected skip) from a real failure.
        if (failure is not null) throw new InvalidOperationException($"A cycle failed: {failure.Message}", failure);
        if (Environment.GetEnvironmentVariable("QWEN4_UNLOAD_MAX_GROWTH_MB") is { Length: > 0 } limitText)
        {
            long limitKb = long.Parse(limitText, CultureInfo.InvariantCulture) * 1024;
            Snapshot before = records.Find(static r => r.Label == "engine")!;
            Snapshot after = records.FindLast(static r => r.Label.EndsWith(" unloaded", StringComparison.Ordinal))!;
            Assert.True(after.RssKb - before.RssKb <= limitKb,
                $"The resident set after the last unload is {(after.RssKb - before.RssKb) >> 10} MB above the one before the first load; "
                + $"the limit is {limitKb >> 10} MB.");
        }
    }

    /// <summary>A 256x256 colour gradient, so the image turn runs the tower over a real grid.</summary>
    private static ImageData Gradient()
    {
        const int Side = 256;
        byte[] rgb = new byte[Side * Side * 3];
        for (int y = 0; y < Side; y++)
            for (int x = 0; x < Side; x++)
            {
                int i = (y * Side + x) * 3;
                rgb[i] = (byte)x;
                rgb[i + 1] = (byte)y;
                rgb[i + 2] = (byte)(255 - x);
            }
        return new ImageData { Rgb = rgb, Width = Side, Height = Side };
    }

    private static TextRequest Request(string device, string? placement, int tokens, string key, IReadOnlyList<TextMessage> messages) => new()
    {
        Messages = messages,
        Device = device,
        Placement = placement,
        Temperature = 0,
        Greedy = true,
        MaxTokens = tokens,
        EnableThinking = false,
        PrefixCacheKey = key,
        AlwaysFreeMemory = _alwaysFree ? true : null,
    };

    /// <summary>Advises the clean page cache of every shard of the model away, so a container's memory limit sees only what processes hold.</summary>
    private static long DropFilePages(string path)
    {
        string dir = Path.GetDirectoryName(Path.GetFullPath(path))!;
        string name = Path.GetFileName(path);
        int split = name.IndexOf("-00001-of-", StringComparison.Ordinal);
        IEnumerable<string> shards = split < 0 ? [path] : Directory.EnumerateFiles(dir, name[..split] + "-*-of-*.gguf");
        long dropped = 0;
        foreach (string shard in shards)
        {
            using MmapHandle file = MmapHandle.OpenRead(shard);
            dropped += file.DropPages(0, file.ByteLength);
        }
        return dropped;
    }

    private static int ReadInt(string name, int fallback) =>
        Environment.GetEnvironmentVariable(name) is { Length: > 0 } text ? int.Parse(text, CultureInfo.InvariantCulture) : fallback;

    private static string Report(string header, List<Snapshot> records)
    {
        StringBuilder sb = new(header);
        sb.AppendLine();
        sb.AppendLine("MB             |   VmRSS |  RssAnon |  RssFile | RssShmem |   VmLck |  GC heap | GC commit | malloc used | "
            + "malloc free | mmapped | pinned(eng) | guard avail | cg anon | cg file | threads | native buf | mmap | host copies | meminfo avail");
        foreach (Snapshot r in records)
        {
            sb.AppendLine(CultureInfo.InvariantCulture,
                $"{r.Label,-15}| {r.RssKb >> 10,7} | {r.RssAnonKb >> 10,8} | {r.RssFileKb >> 10,8} | {r.RssShmemKb >> 10,8} | {r.VmLckKb >> 10,7} | "
                + $"{r.GcHeapBytes >> 20,8} | {r.GcCommittedBytes >> 20,9} | {r.MallocUsedBytes >> 20,11} | {r.MallocFreeBytes >> 20,11} | "
                + $"{r.MallocMappedBytes >> 20,7} | {r.EnginePinnedBytes >> 20,11} | {r.MemAvailableKb >> 10,11} | {r.CgroupAnonBytes >> 20,7} | "
                + $"{r.CgroupFileBytes >> 20,7} | {r.Threads,7} | "
                + $"{r.NativeBufferBytes >> 20,10} | {r.MappedBytes >> 20,4} | {r.HostCopyBytes >> 20,11} | {r.MeminfoAvailableKb >> 10,13}");
        }
        foreach (Snapshot r in records)
        {
            sb.AppendLine();
            sb.AppendLine(CultureInfo.InvariantCulture, $"[{r.Label}] largest mappings by Rss (MB rss / anon / size, name):");
            foreach (Mapping m in r.Top)
                sb.AppendLine(CultureInfo.InvariantCulture, $"  {m.RssKb >> 10,7} {m.AnonKb >> 10,7} {m.SizeKb >> 10,8}  {m.Name}");
            sb.AppendLine(CultureInfo.InvariantCulture, $"  mappings by kind (MB rss): {r.Kinds}");
            sb.AppendLine(CultureInfo.InvariantCulture, $"  threads: {r.ThreadNames}");
        }
        return sb.ToString();
    }

    private sealed record Mapping(string Name, long SizeKb, long RssKb, long AnonKb);

    private sealed record Snapshot(string Label, long RssKb, long RssAnonKb, long RssFileKb, long RssShmemKb, long VmLckKb, long GcHeapBytes,
        long GcCommittedBytes, long MallocUsedBytes, long MallocFreeBytes, long MallocMappedBytes, long EnginePinnedBytes, long MemAvailableKb,
        long CgroupAnonBytes, long CgroupFileBytes, int Threads, long NativeBufferBytes, long MappedBytes, long HostCopyBytes,
        IReadOnlyList<Mapping> Top, string Kinds, string ThreadNames, long MeminfoAvailableKb)
    {
        /// <summary>One line for the progress log.</summary>
        public string Brief() =>
            $"{Label}: rss {RssKb >> 10} anon {RssAnonKb >> 10} file {RssFileKb >> 10} native {NativeBufferBytes >> 20} mmap {MappedBytes >> 20} MB";

        public static Snapshot Take(string label)
        {
            Dictionary<string, long> status = ReadKeyed("/proc/self/status");
            Dictionary<string, long> cgroup = ReadPairs("/sys/fs/cgroup/memory.stat");
            (long used, long free, long mapped) = MallInfo.Read();
            (List<Mapping> top, string kinds, long smapsAnonKb, long smapsRssKb) = Mappings();
            using Process self = Process.GetCurrentProcess();
            long rssKb = status.TryGetValue("VmRSS", out long rss) ? rss : self.WorkingSet64 >> 10;
            // Some container kernels leave RssAnon and RssFile out of status; smaps has both.
            long anonKb = status.TryGetValue("RssAnon", out long anon) ? anon : smapsAnonKb;
            long fileKb = status.TryGetValue("RssFile", out long file) ? file : smapsRssKb - smapsAnonKb;
            return new Snapshot(label, rssKb, anonKb, fileKb, status.GetValueOrDefault("RssShmem"),
                status.GetValueOrDefault("VmLck"), GC.GetTotalMemory(false), GC.GetGCMemoryInfo().TotalCommittedBytes, used, free, mapped,
                PinnedHostMemory.Bytes, (HostMemoryInfo.AvailableBytes() ?? -1024) >> 10, cgroup.GetValueOrDefault("anon"),
                cgroup.GetValueOrDefault("file"), self.Threads.Count, NativeBuffer.LiveBytes, MmapHandle.LiveMappedBytes,
                StreamedWeightHostCopies.ProcessBytesHeld, top, kinds, ReadThreadNames(),
                ReadKeyed("/proc/meminfo").GetValueOrDefault("MemAvailable", -1));
        }

        private static Dictionary<string, long> ReadKeyed(string file)
        {
            Dictionary<string, long> values = new(StringComparer.Ordinal);
            if (!File.Exists(file)) return values;
            foreach (string line in File.ReadAllLines(file))
            {
                int colon = line.IndexOf(':');
                if (colon <= 0) continue;
                string[] parts = line[(colon + 1)..].Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length > 0 && long.TryParse(parts[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out long v))
                    values[line[..colon]] = v;
            }
            return values;
        }

        private static Dictionary<string, long> ReadPairs(string file)
        {
            Dictionary<string, long> values = new(StringComparer.Ordinal);
            if (!File.Exists(file)) return values;
            foreach (string line in File.ReadAllLines(file))
            {
                string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                if (parts.Length == 2 && long.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out long v))
                    values[parts[0]] = v;
            }
            return values;
        }

        /// <summary>The largest mappings by resident size, anonymous ones grouped under their kind, and the resident total per kind.</summary>
        private static (List<Mapping> Top, string Kinds, long AnonKb, long RssKb) Mappings()
        {
            const string Smaps = "/proc/self/smaps";
            List<Mapping> all = [];
            if (!File.Exists(Smaps)) return (all, "", 0, 0);
            string? name = null;
            long size = 0, rss = 0, anon = 0;
            foreach (string line in File.ReadLines(Smaps))
            {
                if (IsHeader(line))
                {
                    if (name is not null) all.Add(new Mapping(name, size, rss, anon));
                    string[] parts = line.Split(' ', 6, StringSplitOptions.RemoveEmptyEntries);
                    name = parts.Length >= 6 ? parts[5].Trim() : "[anon]";
                    size = rss = anon = 0;
                    continue;
                }
                if (line.StartsWith("Size:", StringComparison.Ordinal)) size = Kb(line);
                else if (line.StartsWith("Rss:", StringComparison.Ordinal)) rss = Kb(line);
                else if (line.StartsWith("Anonymous:", StringComparison.Ordinal)) anon = Kb(line);
            }
            if (name is not null) all.Add(new Mapping(name, size, rss, anon));
            Dictionary<string, long> kinds = new(StringComparer.Ordinal);
            foreach (Mapping m in all)
            {
                // Files group by extension (the model shards, the libraries); devices and anonymous mappings keep their names.
                bool file = m.Name.StartsWith('/') && !m.Name.StartsWith("/dev/", StringComparison.Ordinal);
                string kind = file && Path.GetExtension(m.Name) is { Length: > 0 } ext ? "*" + ext : m.Name;
                kinds[kind] = kinds.GetValueOrDefault(kind) + m.RssKb;
            }
            long anonTotal = all.Sum(static m => m.AnonKb), rssTotal = all.Sum(static m => m.RssKb);
            all.Sort(static (a, b) => b.RssKb.CompareTo(a.RssKb));
            string summary = string.Join(", ", kinds.Where(static k => k.Value >= 16 * 1024).OrderByDescending(static k => k.Value)
                .Select(static k => $"{k.Key} {k.Value >> 10}"));
            return (all.Take(TopMappings).ToList(), summary, anonTotal, rssTotal);
        }

        private static bool IsHeader(string line)
        {
            // "start-end perms offset dev inode [name]"; a field line starts with a name and a colon.
            int space = line.IndexOf(' ');
            if (space <= 0 || line[space - 1] == ':' || line.Length < space + 5 || line[space + 1] is not ('r' or '-')) return false;
            foreach (char c in line.AsSpan(0, space))
                if (c != '-' && !char.IsAsciiHexDigit(c)) return false;
            return true;
        }

        private static long Kb(string line)
        {
            string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            return parts.Length >= 2 && long.TryParse(parts[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out long v) ? v : 0;
        }

        private static string ReadThreadNames()
        {
            const string Tasks = "/proc/self/task";
            if (!Directory.Exists(Tasks)) return "";
            Dictionary<string, int> names = new(StringComparer.Ordinal);
            foreach (string task in Directory.EnumerateDirectories(Tasks))
            {
                string comm;
                try { comm = File.ReadAllText(Path.Combine(task, "comm")).Trim(); }
                catch (IOException) { continue; }
                names[comm] = names.GetValueOrDefault(comm) + 1;
            }
            return string.Join(", ", names.OrderBy(static n => n.Key, StringComparer.Ordinal)
                .Select(static n => n.Value == 1 ? n.Key : $"{n.Key} x{n.Value}"));
        }
    }

    /// <summary>glibc's allocator statistics and trim, where the process runs on glibc 2.33 or later.</summary>
    private static partial class MallInfo
    {
        private static readonly bool Available = Probe();

        public static bool TrimAvailable => Available;

        /// <summary>Bytes in use, bytes free but kept by the arenas, and bytes in direct mappings; zeros where glibc is absent.</summary>
        public static (long Used, long Free, long Mapped) Read()
        {
            if (!Available) return (0, 0, 0);
            Info info = mallinfo2();
            return ((long)info.Uordblks, (long)info.Fordblks, (long)info.Hblkhd);
        }

        public static void Trim()
        {
            if (Available) malloc_trim(0);
        }

        private static bool Probe()
        {
            if (!OperatingSystem.IsLinux()) return false;
            try
            {
                mallinfo2();
                return true;
            }
            catch (Exception ex) when (ex is DllNotFoundException or EntryPointNotFoundException)
            {
                return false;
            }
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct Info
        {
            public nuint Arena, Ordblks, Smblks, Hblks, Hblkhd, Usmblks, Fsmblks, Uordblks, Fordblks, Keepcost;
        }

        [LibraryImport("libc.so.6")]
        private static partial Info mallinfo2();

        [LibraryImport("libc.so.6")]
        private static partial int malloc_trim(nuint pad);
    }
}
