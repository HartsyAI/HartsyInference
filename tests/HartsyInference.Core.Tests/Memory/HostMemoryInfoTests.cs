using HartsyInference.Core.Memory.Host;
using Xunit;

namespace HartsyInference.Core.Tests.Memory;

/// <summary>Free host memory under a cgroup limit, read from fake cgroup trees.</summary>
public sealed class HostMemoryInfoTests : IDisposable
{
    private const long GiB = 1L << 30;
    private readonly string _root = Path.Combine(Path.GetTempPath(), $"cgroup-{Guid.NewGuid():N}");

    public HostMemoryInfoTests() => Directory.CreateDirectory(_root);

    public void Dispose() => Directory.Delete(_root, recursive: true);

    [Fact]
    public void MemAvailable_IsReadInBytes()
    {
        Assert.Equal(3L * 1024, HostMemoryInfo.MemAvailableBytes("MemTotal:  8 kB\nMemFree:  1 kB\nMemAvailable:  3 kB\n"));
        Assert.Null(HostMemoryInfo.MemAvailableBytes("MemTotal:  8 kB\n"));
    }

    [Fact]
    public void MemTotal_IsReadInBytes()
    {
        Assert.Equal(8L * 1024, HostMemoryInfo.MemTotalBytes("MemTotal:  8 kB\nMemFree:  1 kB\nMemAvailable:  3 kB\n"));
        Assert.Null(HostMemoryInfo.MemTotalBytes("MemFree:  1 kB\n"));
    }

    [Fact]
    public void TotalIsAtLeastWhatIsAvailable()
    {
        // Both read live: on a platform that answers, the machine's total can never be below what is free on it.
        if (HostMemoryInfo.TotalBytes() is long total && HostMemoryInfo.AvailableBytes() is long available)
            Assert.True(total >= available, $"total {total} below available {available}");
    }

    [Fact]
    public void V2_LimitLessWorkingSet_CountsInactiveFileCacheAsFree()
    {
        // A 46 GiB pod with 40 GiB charged, 10 GiB of it inactive file cache: 46 - (40 - 10) = 16 GiB.
        WriteV2(_root, $"{46 * GiB}", 40 * GiB, 10 * GiB);
        Assert.Equal(16 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/\n"));
    }

    [Fact]
    public void V2_AnonymousRoom_LeavesFilePagesOut_AndCountsShmem()
    {
        // 58 GiB limit; 20 GiB anon + 2 GiB shmem, and 30 GiB of file pages (15 of them active, so the working-set figure charges them):
        // 58 - (20 + 2) = 36 GiB, against 58 - (52 - 15 inactive) = 21 GiB for the working-set reading.
        Directory.CreateDirectory(_root);
        File.WriteAllText(Path.Combine(_root, "memory.max"), $"{58 * GiB}\n");
        File.WriteAllText(Path.Combine(_root, "memory.current"), $"{52 * GiB}\n");
        File.WriteAllText(Path.Combine(_root, "memory.stat"),
            $"anon {20 * GiB}\nfile {30 * GiB}\nshmem {2 * GiB}\ninactive_file {15 * GiB}\nactive_file {15 * GiB}\n");
        Assert.Equal(36 * GiB, HostMemoryInfo.CgroupAnonymousRoomBytes(_root, "0::/\n"));
        Assert.Equal(21 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/\n"));
    }

    [Fact]
    public void ALoadRoom_DoesNotChargeTheModelFilesOwnPageCache()
    {
        // Recorded shape of a 46 GiB container after unloading a 38.5 GiB GGUF: the file's pages stay charged and active (mapped, recently read), the
        // heap is nearly empty. The host has 150 GiB available. The working-set reading leaves 4.5 GiB and refuses the reload; the load
        // room does not.
        File.WriteAllText(Path.Combine(_root, "memory.max"), $"{46 * GiB}\n");
        File.WriteAllText(Path.Combine(_root, "memory.current"), $"{41 * GiB + GiB / 2}\n");
        File.WriteAllText(Path.Combine(_root, "memory.stat"),
            $"anon {3 * GiB}\nfile {38 * GiB + GiB / 2}\nshmem 0\nactive_file {38 * GiB + GiB / 2}\ninactive_file 0\n");
        string meminfo = $"MemTotal: {251 * GiB / 1024} kB\nMemFree: 1000 kB\nMemAvailable: {150 * GiB / 1024} kB\n";

        Assert.Equal(4 * GiB + GiB / 2, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/\n"));
        Assert.Equal(43 * GiB, HostMemoryInfo.LoadRoomOf(meminfo, _root, "0::/\n", null));
    }

    [Fact]
    public void ALoadRoom_IsCappedByTheMachinesAvailableMemory_AndWorksFromEitherSourceAlone()
    {
        File.WriteAllText(Path.Combine(_root, "memory.max"), $"{46 * GiB}\n");
        File.WriteAllText(Path.Combine(_root, "memory.current"), $"{2 * GiB}\n");
        File.WriteAllText(Path.Combine(_root, "memory.stat"), $"anon {2 * GiB}\nshmem 0\n");
        string small = $"MemAvailable: {10 * GiB / 1024} kB\n";

        Assert.Equal(10 * GiB, HostMemoryInfo.LoadRoomOf(small, _root, "0::/\n", null));
        Assert.Equal(44 * GiB, HostMemoryInfo.LoadRoomOf(null, _root, "0::/\n", null));
        Assert.Equal(10 * GiB, HostMemoryInfo.LoadRoomOf(small, _root, null, null));
        Assert.Null(HostMemoryInfo.LoadRoomOf(null, _root, null, null));
    }

    [Fact]
    public void V2_AnonymousRoom_TheTightestAncestorWins_AndNoLimitOrNoStatIsNull()
    {
        WriteV2(_root, $"{64 * GiB}", 44 * GiB, 0);
        WriteV2(Path.Combine(_root, "slice"), $"{12 * GiB}", 8 * GiB, 0);
        WriteV2(Path.Combine(_root, "slice", "app"), "max", 8 * GiB, 0);
        // WriteV2 puts everything charged in anon: the slice leaves 12 - 8 = 4 GiB, the root 64 - 44 = 20.
        Assert.Equal(4 * GiB, HostMemoryInfo.CgroupAnonymousRoomBytes(_root, "0::/slice/app\n"));

        string noStat = Path.Combine(_root, "nostat");
        Directory.CreateDirectory(noStat);
        File.WriteAllText(Path.Combine(noStat, "memory.max"), $"{2 * GiB}\n");
        File.WriteAllText(Path.Combine(noStat, "memory.current"), "1\n");
        Assert.Equal(20 * GiB, HostMemoryInfo.CgroupAnonymousRoomBytes(_root, "0::/nostat\n"));

        string unlimited = Path.Combine(_root, "unlimited");
        WriteV2(unlimited, "max", 40 * GiB, 0);
        Assert.Equal(20 * GiB, HostMemoryInfo.CgroupAnonymousRoomBytes(_root, "0::/unlimited\n"));
    }

    [Fact]
    public void V1_AnonymousRoom_UsesTotalRssAndTotalShmem()
    {
        WriteV1(Path.Combine(_root, "memory"), 32 * GiB, 30 * GiB, $"rss 1\ntotal_rss {10 * GiB}\ntotal_shmem {2 * GiB}\ntotal_inactive_file {6 * GiB}\n");
        Assert.Equal(20 * GiB, HostMemoryInfo.CgroupAnonymousRoomBytes(_root, "12:memory:/\n"));
        Assert.Equal(8 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "12:memory:/\n"));
    }

    [Fact]
    public void AnonymousRoom_IsReadLiveOnLinuxAndNullElsewhere()
    {
        long? room = HostMemoryInfo.AnonymousRoomBytes();
        if (!OperatingSystem.IsLinux())
        {
            Assert.Null(room);
        }
        else if (room is long left && HostMemoryInfo.TotalBytes() is long total)
        {
            Assert.InRange(left, 0, total);
        }
    }

    [Fact]
    public void V2_NoLimitAnywhere_IsNull()
    {
        WriteV2(_root, "max", 40 * GiB, 0);
        Assert.Null(HostMemoryInfo.CgroupAvailableBytes(_root, "0::/\n"));
    }

    [Fact]
    public void V2_TheTightestAncestorWins()
    {
        // The process sits in /slice/app; the app has no limit, its slice leaves 4 GiB and the root leaves 20.
        WriteV2(_root, $"{64 * GiB}", 44 * GiB, 0);
        WriteV2(Path.Combine(_root, "slice"), $"{12 * GiB}", 8 * GiB, 0);
        WriteV2(Path.Combine(_root, "slice", "app"), "max", 8 * GiB, 0);
        Assert.Equal(4 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/slice/app\n"));
    }

    [Fact]
    public void V2_AGroupTheMountDoesNotShow_FallsBackToTheRoot()
    {
        WriteV2(_root, $"{46 * GiB}", 6 * GiB, 0);
        Assert.Equal(40 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/docker/abc123\n"));
    }

    [Fact]
    public void V2_ASubtreeMount_ResolvesTheMembershipAgainstTheMountRoot()
    {
        // The mount shows /docker/abc; the process sits in /docker/abc/worker, capped at 4 GiB under the container's 32.
        WriteV2(_root, $"{32 * GiB}", 2 * GiB, 0);
        WriteV2(Path.Combine(_root, "worker"), $"{4 * GiB}", 1 * GiB, 0);
        string mountInfo = $"30 25 0:26 /docker/abc {Escaped(_root)} rw,nosuid shared:4 - cgroup2 cgroup2 rw\n";
        Assert.Equal(3 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/docker/abc/worker\n", mountInfo));
    }

    [Fact]
    public void V2_AMembershipOutsideTheMountRoot_ReadsTheMount()
    {
        WriteV2(_root, $"{32 * GiB}", 2 * GiB, 0);
        string mountInfo = $"30 25 0:26 /docker/abc {Escaped(_root)} rw - cgroup2 cgroup2 rw\n";
        Assert.Equal(30 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/system.slice/other\n", mountInfo));
    }

    [Fact]
    public void V2_ALevelWithoutUsage_IsSkippedAndTheAncestorCounts()
    {
        WriteV2(_root, $"{46 * GiB}", 6 * GiB, 0);
        string app = Path.Combine(_root, "app");
        Directory.CreateDirectory(app);
        File.WriteAllText(Path.Combine(app, "memory.max"), $"{GiB}\n");   // no memory.current
        Assert.Equal(40 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/app\n"));
    }

    [Fact]
    public void V2_APathOutsideTheNamespaceRoot_IsReadAsTheRoot()
    {
        WriteV2(_root, $"{46 * GiB}", 6 * GiB, 0);
        Assert.Equal(40 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/../../user.slice\n"));
    }

    [Fact]
    public void AnUnreadableLevel_KeepsTheLevelsAlreadyRead()
    {
        WriteV2(_root, $"{64 * GiB}", 4 * GiB, 0);
        WriteV2(Path.Combine(_root, "app"), $"{8 * GiB}", 6 * GiB, 0);
        // Hold the root's stat file exclusively, so reading that level throws; the app's 2 GiB, read first, must survive.
        using FileStream locked = new(Path.Combine(_root, "memory.stat"), FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        Assert.Equal(2 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/app\n"));
    }

    [Fact]
    public void Usage_OverTheLimit_IsZeroNotNegative()
    {
        WriteV2(_root, $"{4 * GiB}", 5 * GiB, 0);
        Assert.Equal(0, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/\n"));
    }

    [Fact]
    public void V1_LimitAndTotalInactiveFile()
    {
        WriteV1(Path.Combine(_root, "memory"), 32 * GiB, 30 * GiB, $"cache 1\ninactive_file 1\ntotal_inactive_file {6 * GiB}\n");
        Assert.Equal(8 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "12:memory:/\n"));
    }

    [Fact]
    public void V1_TheProcessGroupUnderAnUnlimitedRoot_IsRead()
    {
        WriteV1(Path.Combine(_root, "memory"), 9223372036854771712, 30 * GiB, "");
        WriteV1(Path.Combine(_root, "memory", "system.slice", "app.service"), 16 * GiB, 10 * GiB, "");
        Assert.Equal(6 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "12:cpu,memory:/system.slice/app.service\n"));
    }

    [Fact]
    public void V1_HierarchicalLimitCapsTheGroupsOwn()
    {
        // The group sets no limit of its own, but an ancestor the mount does not show does: memory.stat carries it down.
        WriteV1(Path.Combine(_root, "memory"), 9223372036854771712, 10 * GiB, $"hierarchical_memory_limit {12 * GiB}\n");
        Assert.Equal(2 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "12:memory:/\n"));
    }

    [Fact]
    public void V1_ACoMountedMemoryController_IsFoundFromMountInfo()
    {
        string coMount = Path.Combine(_root, "cpu,memory");
        WriteV1(coMount, 16 * GiB, 4 * GiB, "");
        string mountInfo = $"40 25 0:30 / {Escaped(coMount)} rw,nosuid shared:9 - cgroup cgroup rw,cpu,memory\n"
            + $"41 25 0:31 / {Escaped(Path.Combine(_root, "pids"))} rw shared:10 - cgroup cgroup rw,pids\n";
        Assert.Equal(12 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "9:cpu,memory:/\n", mountInfo));
    }

    [Fact]
    public void StackedMounts_TheLastLineIsTheVisibleOne()
    {
        // An outer cgroup2 mount of the whole tree is covered by a later mount of the container's subtree at the same point.
        WriteV2(_root, $"{32 * GiB}", 2 * GiB, 0);
        WriteV2(Path.Combine(_root, "worker"), $"{4 * GiB}", 1 * GiB, 0);
        string mountInfo = $"30 25 0:26 / {Escaped(_root)} rw - cgroup2 cgroup2 rw\n"
            + $"50 30 0:26 /docker/abc {Escaped(_root)} rw - cgroup2 cgroup2 rw\n";
        Assert.Equal(3 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/docker/abc/worker\n", mountInfo));
    }

    [Fact]
    public void AnUnrelatedLaterBindMount_DoesNotHideTheMountThatShowsTheGroup()
    {
        // The full tree at the root shows /app/worker (4 GiB, 1 used); a later bind of /other elsewhere has a looser limit of its own.
        WriteV2(_root, $"{64 * GiB}", 2 * GiB, 0);
        WriteV2(Path.Combine(_root, "app", "worker"), $"{4 * GiB}", 1 * GiB, 0);
        string monitor = Path.Combine(_root, "monitor");
        WriteV2(monitor, $"{32 * GiB}", 2 * GiB, 0);
        string mountInfo = $"30 25 0:26 / {Escaped(_root)} rw - cgroup2 cgroup2 rw\n"
            + $"60 25 0:26 /other {Escaped(monitor)} rw - cgroup2 cgroup2 rw\n";
        Assert.Equal(3 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "0::/app/worker\n", mountInfo));
    }

    [Fact]
    public void V1_UnlimitedSentinel_IsNull()
    {
        WriteV1(Path.Combine(_root, "memory"), 9223372036854771712, 30 * GiB, "");
        Assert.Null(HostMemoryInfo.CgroupAvailableBytes(_root, "12:memory:/\n"));
    }

    [Fact]
    public void Hybrid_WithNoV2Limit_FallsBackToTheV1Controller()
    {
        WriteV1(Path.Combine(_root, "memory"), 20 * GiB, 5 * GiB, "");
        Assert.Equal(15 * GiB, HostMemoryInfo.CgroupAvailableBytes(_root, "12:memory:/\n0::/\n"));
    }

    [Fact]
    public void NoCgroupFiles_IsNull() => Assert.Null(HostMemoryInfo.CgroupAvailableBytes(_root, "0::/\n"));

    [Fact]
    public void Total_IsTheCgroupLimitNotWhatIsLeft()
    {
        // A 46 GiB pod with 8 GiB held by a sibling and 15 GiB of active cache: the total is the limit, whatever is charged now.
        WriteV2(_root, $"{46 * GiB}", 23 * GiB, 0);
        long? limit = HostMemoryInfo.CgroupLimitBytes(_root, "0::/\n");
        Assert.Equal(46 * GiB, limit);
        Assert.Equal(46 * GiB, HostMemoryInfo.TotalOf(251 * GiB, limit));
        // A machine smaller than the limit keeps its own total.
        Assert.Equal(32 * GiB, HostMemoryInfo.TotalOf(32 * GiB, limit));
    }

    [Fact]
    public void Total_TheTightestLimitWins_AndNoLimitLeavesMemTotal()
    {
        WriteV2(_root, $"{64 * GiB}", 44 * GiB, 0);
        WriteV2(Path.Combine(_root, "slice"), $"{12 * GiB}", 8 * GiB, 0);
        WriteV2(Path.Combine(_root, "slice", "app"), "max", 8 * GiB, 0);
        Assert.Equal(12 * GiB, HostMemoryInfo.CgroupLimitBytes(_root, "0::/slice/app\n"));
        WriteV1(Path.Combine(_root, "v1", "memory"), 9223372036854771712, 30 * GiB, "");
        Assert.Null(HostMemoryInfo.CgroupLimitBytes(Path.Combine(_root, "v1"), "12:memory:/\n"));
        Assert.Equal(64 * GiB, HostMemoryInfo.TotalOf(64 * GiB, null));
    }

    [Fact]
    public void Total_AZeroFigureIsUnread()
    {
        Assert.Equal(64 * GiB, HostMemoryInfo.TotalOf(64 * GiB, 0));
        Assert.Equal(16 * GiB, HostMemoryInfo.TotalOf(0, 16 * GiB));
        Assert.Null(HostMemoryInfo.TotalOf(0, 0));
        Assert.Null(HostMemoryInfo.TotalOf(null, null));
    }

    // mountinfo escapes a backslash, space and tab in a path as three octal digits.
    private static string Escaped(string path) => path.Replace("\\", "\\134").Replace(" ", "\\040").Replace("\t", "\\011");

    private static void WriteV2(string dir, string max, long current, long inactiveFile)
    {
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "memory.max"), max + "\n");
        File.WriteAllText(Path.Combine(dir, "memory.current"), $"{current}\n");
        File.WriteAllText(Path.Combine(dir, "memory.stat"), $"anon {current - inactiveFile}\nfile {inactiveFile}\ninactive_file {inactiveFile}\n");
    }

    private static void WriteV1(string dir, long limit, long usage, string stat)
    {
        Directory.CreateDirectory(dir);
        File.WriteAllText(Path.Combine(dir, "memory.limit_in_bytes"), $"{limit}\n");
        File.WriteAllText(Path.Combine(dir, "memory.usage_in_bytes"), $"{usage}\n");
        File.WriteAllText(Path.Combine(dir, "memory.stat"), stat);
    }
}
