namespace HartsyInference.Core.Memory.Host;

/// <summary>Best-effort available HOST (not GPU) RAM query, cross-backend diagnostic.</summary>
/// <remarks>Just as relevant to diagnosing a CPU-backend OOM as a cuDNN host-allocation failure on the CUDA
/// backend. Never throws; returns <c>null</c> on any unsupported platform or read failure rather than let a
/// diagnostic query itself become a new failure mode.</remarks>
public static partial class HostMemoryInfo
{
    /// <summary>Available host RAM in bytes, or <c>null</c> if it couldn't be determined.</summary>
    /// <remarks>Linux: the smaller of <c>/proc/meminfo</c>'s <c>MemAvailable</c> (accounts for reclaimable cache/buffers,
    /// not just raw free) and what the process's memory cgroup still allows (<see cref="CgroupAvailableBytes"/>). Inside a
    /// container <c>/proc/meminfo</c> describes the whole machine: a pod capped at 46 GB on a 251 GB host reads about 150 GB
    /// there, so a check against it passes and the container is OOM-killed anyway. Windows: <c>GlobalMemoryStatusEx</c>.
    /// Anything else: unsupported, returns <c>null</c>.</remarks>
    public static long? AvailableBytes()
    {
        try
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                return AvailableBytesWindows();
            }
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                return AvailableBytesLinux();
            }
        }
        catch
        {
            // Best-effort — a failed diagnostic probe should never itself become a new failure.
        }
        return null;
    }

    private static long? AvailableBytesLinux()
    {
        // Each read stands alone: a sandboxed /proc that refuses one file must not throw away a figure another file gave.
        long? machine = null, cgroup = null;
        string? mountInfo = null;
        try { machine = MemAvailableBytes(File.ReadAllText("/proc/meminfo")); }
        catch (Exception) { /* the cgroup figure, if any, stands alone */ }
        try { mountInfo = File.ReadAllText("/proc/self/mountinfo"); }
        catch (Exception) { /* each mount is then taken as its tree's root at the usual place */ }
        try { cgroup = CgroupAvailableBytes("/sys/fs/cgroup", File.ReadAllText("/proc/self/cgroup"), mountInfo); }
        catch (Exception) { /* the machine figure stands alone */ }
        return Smaller(machine, cgroup);
    }

    /// <summary>Host memory that cannot be reclaimed by dropping file pages, still free, in bytes, or <c>null</c> off Linux or when unread: the smaller
    /// of what the memory cgroup lets the group hold beyond its anonymous and shared memory (<see cref="CgroupAnonymousRoomBytes"/>, every process in
    /// the group counted) and <c>/proc/meminfo</c>'s <c>MemAvailable</c>, which counts the other processes on the machine.</summary>
    /// <remarks>The figure to check a load against that is mostly mapped files (a checkpoint's mapped shards are re-read from disk when short) and
    /// partly heap: <see cref="AvailableBytes"/> charges the group's active file pages, so a mapped checkpoint counts against itself there. Windows has
    /// no such figure (commit is charged to a page file that grows on demand), so it answers null.</remarks>
    public static long? AnonymousRoomBytes()
    {
        try
        {
            return RuntimeInformation.IsOSPlatform(OSPlatform.Linux) ? AnonymousRoomBytesLinux() : null;
        }
        catch
        {
            return null;
        }
    }

    private static long? AnonymousRoomBytesLinux()
    {
        string? meminfo = null, mountInfo = null, selfCgroup = null;
        try { meminfo = File.ReadAllText("/proc/meminfo"); }
        catch (Exception) { /* the cgroup figure, if any, stands alone */ }
        try { mountInfo = File.ReadAllText("/proc/self/mountinfo"); }
        catch (Exception) { /* each mount is then taken as its tree's root at the usual place */ }
        try { selfCgroup = File.ReadAllText("/proc/self/cgroup"); }
        catch (Exception) { /* the machine figure stands alone */ }
        return LoadRoomOf(meminfo, "/sys/fs/cgroup", selfCgroup, mountInfo);
    }

    /// <summary>The room to check a model load against: on Linux <see cref="AnonymousRoomBytes"/>, where the model file's own page cache
    /// counts as free, since the kernel
    /// drops it before it OOM-kills and a mapped checkpoint is re-read from disk (the working-set figure of <see cref="AvailableBytes"/>
    /// charged the previous load's
    /// active file pages against the next load of the same file); elsewhere <see cref="AvailableBytes"/>.</summary>
    public static long? LoadRoomBytes() => AnonymousRoomBytes() ?? AvailableBytes();

    /// <summary>What <see cref="LoadRoomBytes"/> reads, for a refusal message.</summary>
    public static string LoadRoomSource => RuntimeInformation.IsOSPlatform(OSPlatform.Linux)
        ? "the smaller of /proc/meminfo MemAvailable and the memory cgroup's limit less its anonymous and shared memory (memory.stat anon " +
            "+ shmem; file cache is not counted)"
        : "the system's available physical memory";

    /// <summary>The smaller of <c>MemAvailable</c> in <paramref name="meminfo"/> and the cgroup's limit less the group's anonymous and
    /// shared memory; either may be null.</summary>
    internal static long? LoadRoomOf(string? meminfo, string root, string? selfCgroup, string? mountInfo)
    {
        long? machine = null, cgroup = null;
        try { machine = meminfo is null ? null : MemAvailableBytes(meminfo); }
        catch (Exception) { /* the cgroup figure, if any, stands alone */ }
        try { cgroup = selfCgroup is null ? null : CgroupAnonymousRoomBytes(root, selfCgroup, mountInfo); }
        catch (Exception) { /* the machine figure stands alone */ }
        return Smaller(machine, cgroup);
    }

    /// <summary>The host RAM this process could ever hold, in bytes, or <c>null</c> if it couldn't be determined.</summary>
    /// <remarks>Unlike <see cref="AvailableBytes"/> it does not move with what other processes hold, so a plan judged against it gives the
    /// same answer whatever else is running. Windows: <c>GlobalMemoryStatusEx</c>'s total physical memory. Linux: <c>/proc/meminfo</c>'s
    /// <c>MemTotal</c>, capped by the memory cgroup's limit (<c>memory.max</c> or <c>memory.limit_in_bytes</c>, the tightest level).</remarks>
    public static long? TotalBytes()
    {
        try
        {
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
            {
                MEMORYSTATUSEX status = new() { dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>() };
                return GlobalMemoryStatusEx(ref status) ? (long)status.ullTotalPhys : null;
            }
            if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
            {
                return TotalBytesLinux();
            }
        }
        catch
        {
            // Best-effort, as AvailableBytes.
        }
        return null;
    }

    /// <summary>Commit the system can still grant without growing its page file, in bytes; <c>null</c> off Windows or when unread.</summary>
    /// <remarks>Windows charges commit for every private allocation and for a process's device memory. A system-managed page file
    /// grows past this figure on demand, so a shortfall is a warning, not a limit.</remarks>
    public static long? AvailableCommitBytes()
    {
        try
        {
            if (!RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
                return null;
            MEMORYSTATUSEX status = new() { dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>() };
            return GlobalMemoryStatusEx(ref status) ? (long)status.ullAvailPageFile : null;
        }
        catch
        {
            return null;
        }
    }

    private static long? TotalBytesLinux()
    {
        long? machine = null, cgroup = null;
        try { machine = MemTotalBytes(File.ReadAllText("/proc/meminfo")); }
        catch (Exception) { /* the cgroup figure, if any, stands alone */ }
        try
        {
            string? mountInfo = File.Exists("/proc/self/mountinfo") ? File.ReadAllText("/proc/self/mountinfo") : null;
            cgroup = CgroupLimitBytes("/sys/fs/cgroup", File.ReadAllText("/proc/self/cgroup"), mountInfo);
        }
        catch (Exception) { /* the machine figure stands alone */ }
        return TotalOf(machine, cgroup);
    }

    /// <summary>The machine's total capped by the cgroup's limit; a figure of zero or less is taken as unread.</summary>
    internal static long? TotalOf(long? memTotal, long? cgroupLimit) =>
        Smaller(memTotal is > 0 ? memTotal : null, cgroupLimit is > 0 ? cgroupLimit : null);

    /// <summary><c>MemTotal</c> from the text of <c>/proc/meminfo</c>, in bytes, or <c>null</c> when it is missing.</summary>
    internal static long? MemTotalBytes(string meminfo) => MeminfoBytes(meminfo, "MemTotal:");

    /// <summary><c>MemAvailable</c> from the text of <c>/proc/meminfo</c>, in bytes, or <c>null</c> when it is missing.</summary>
    internal static long? MemAvailableBytes(string meminfo) => MeminfoBytes(meminfo, "MemAvailable:");

    private static long? MeminfoBytes(string meminfo, string key)
    {
        foreach (string line in meminfo.Split('\n'))
        {
            if (line.StartsWith(key, StringComparison.Ordinal))
            {
                string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
                return parts.Length >= 2 && long.TryParse(parts[1], out long kb) ? kb * 1024 : null;
            }
        }
        return null;
    }

    /// <summary>What the memory cgroup lets the process still take, in bytes, or <c>null</c> when no limit applies.</summary>
    /// <remarks>The process's group and each ancestor up to the mount are read, and the tightest level wins; a group the mount does not
    /// show (a container whose own group is mounted as the root) is skipped. cgroup v2: the <c>0::</c> line of <c>/proc/self/cgroup</c>
    /// and <c>memory.max</c> under the <c>cgroup2</c> mount. cgroup v1, also on a hybrid host whose v2 tree sets no limit: the
    /// <c>memory</c> controller's line and <c>memory.limit_in_bytes</c> under the <c>cgroup</c> mount whose options name <c>memory</c>
    /// (<c>/sys/fs/cgroup/memory</c>, or a co-mount such as <c>cpu,memory</c>), capped by <c>memory.stat</c>'s
    /// <c>hierarchical_memory_limit</c>. Each level counts its limit minus its working set, the usage less the inactive file cache
    /// (<c>inactive_file</c>, <c>total_inactive_file</c> on v1), which the kernel reclaims before it OOM-kills; that is the working set
    /// the kubelet evicts on. A level that cannot be read is skipped, never the whole answer. The mounts come from
    /// <c>/proc/self/mountinfo</c> (the last line where mounts stack at one point), and every mount whose tree root contains the group is
    /// read, the membership path made relative to that root (the line's fourth field): a mount of the subtree <c>/docker/abc</c> shows the
    /// group <c>/docker/abc/worker</c> at <c>worker</c>. When no mount contains the group (or a mount root lies outside the cgroup
    /// namespace), the mount itself is read, which may be an ancestor with a looser limit: the figure is then an upper bound.</remarks>
    /// <param name="root">Where the cgroup tree is mounted when <paramref name="mountInfo"/> lists no cgroup mount: <c>/sys/fs/cgroup</c>
    /// for v2 and its <c>memory</c> directory for v1.</param>
    /// <param name="selfCgroup">The text of <c>/proc/self/cgroup</c>.</param>
    /// <param name="mountInfo">The text of <c>/proc/self/mountinfo</c>, or <c>null</c> to use <paramref name="root"/> as each tree's root.</param>
    internal static long? CgroupAvailableBytes(string root, string selfCgroup, string? mountInfo = null) =>
        CgroupBytes(root, selfCgroup, mountInfo, limitOnly: false);

    /// <summary>What the memory cgroup lets the group still hold as unreclaimable memory, in bytes, or <c>null</c> when no limit applies: the
    /// tightest level's limit less its anonymous memory and shared memory (<c>anon</c> and <c>shmem</c> in <c>memory.stat</c>, <c>total_rss</c> and
    /// <c>total_shmem</c> on v1). File pages are left out whether active or inactive: the kernel reclaims them before it OOM-kills, and a mapped
    /// checkpoint is re-read from disk, so counting them (as <see cref="CgroupAvailableBytes"/> does for the active ones) would count a mapped
    /// weight file against the group that maps it. Every process in the group is counted, the caller's included. A level whose
    /// <c>memory.stat</c> cannot be read is skipped.</summary>
    internal static long? CgroupAnonymousRoomBytes(string root, string selfCgroup, string? mountInfo = null) =>
        CgroupBytes(root, selfCgroup, mountInfo, limitOnly: false, anonymous: true);

    /// <summary>The memory cgroup's limit, in bytes: the tightest level's <c>memory.max</c> (v2) or <c>memory.limit_in_bytes</c> capped by
    /// <c>hierarchical_memory_limit</c> (v1), read as <see cref="CgroupAvailableBytes"/> reads them; <c>null</c> when no limit applies.</summary>
    /// <remarks>Unlike the available figure it does not move with what the group holds now: no usage or page cache enters it.</remarks>
    internal static long? CgroupLimitBytes(string root, string selfCgroup, string? mountInfo = null) =>
        CgroupBytes(root, selfCgroup, mountInfo, limitOnly: true);

    private static long? CgroupBytes(string root, string selfCgroup, string? mountInfo, bool limitOnly, bool anonymous = false)
    {
        string? v2Group = null, v1Group = null;
        foreach (string line in selfCgroup.Split('\n'))
        {
            string[] parts = line.Trim().Split(':', 3);
            if (parts.Length != 3) continue;
            if (parts[0] == "0" && parts[1].Length == 0) v2Group = parts[2];
            else if (parts[1].Split(',').Contains("memory")) v1Group = parts[2];
        }
        if (v2Group is not null
            && WalkMounts(FindMounts(mountInfo, "cgroup2", null, root), v2Group, "memory.max", "memory.current", "inactive_file", null, limitOnly,
                anonymous ? ["anon", "shmem"] : null) is { } v2)
        {
            return v2;
        }
        return WalkMounts(FindMounts(mountInfo, "cgroup", "memory", Path.Combine(root, "memory")), v1Group ?? "/", "memory.limit_in_bytes",
            "memory.usage_in_bytes", "total_inactive_file", "hierarchical_memory_limit", limitOnly, anonymous ? ["total_rss", "total_shmem"] : null);
    }

    // A limit at or above 2^60 bytes is v1's "no limit" (PAGE_COUNTER_MAX in pages); v2 writes "max".
    private const long NoLimitBytes = 1L << 60;

    /// <summary>The visible mounts of filesystem type <paramref name="fsType"/> whose super options name <paramref name="controller"/>
    /// (any, when null): each mount point with the tree path mounted there, the last line winning where mounts stack at one point. With
    /// no <paramref name="mountInfo"/> or no such line, <paramref name="fallbackPoint"/> as the tree's root.</summary>
    /// <remarks>A line reads <c>id parent dev root point options [optional...] - fstype source superoptions</c>; paths escape a space,
    /// tab, newline or backslash as three octal digits (<c>\040</c>, <c>\011</c>, <c>\012</c>, <c>\134</c>).</remarks>
    private static List<(string Point, string Root)> FindMounts(string? mountInfo, string fsType, string? controller, string fallbackPoint)
    {
        List<(string Point, string Root)> mounts = [];
        foreach (string line in (mountInfo ?? "").Split('\n'))
        {
            string[] fields = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            int dash = Array.IndexOf(fields, "-");
            if (dash < 6 || fields.Length < dash + 4 || fields[dash + 1] != fsType) continue;
            if (controller is not null && !fields[dash + 3].Split(',').Contains(controller)) continue;
            string point = Unescape(fields[4]);
            mounts.RemoveAll(m => m.Point == point);
            mounts.Add((point, Unescape(fields[3])));
        }
        if (mounts.Count == 0) mounts.Add((fallbackPoint, "/"));
        return mounts;
    }

    /// <summary>The tightest figure over every mount whose tree root contains <paramref name="group"/>; when none does, the last mount
    /// read at its own root (an upper bound).</summary>
    private static long? WalkMounts(List<(string Point, string Root)> mounts, string group, string limitName, string usageName, string inactiveKey,
        string? hierarchicalKey, bool limitOnly, string[]? anonKeys = null)
    {
        long? tightest = null;
        bool exposed = false;
        foreach ((string point, string mountRoot) in mounts)
        {
            if (!Exposes(mountRoot, group)) continue;
            exposed = true;
            tightest = Smaller(tightest,
                Walk(point, MountRelative(group, mountRoot), limitName, usageName, inactiveKey, hierarchicalKey, limitOnly, anonKeys));
        }
        return exposed ? tightest : Walk(mounts[^1].Point, "/", limitName, usageName, inactiveKey, hierarchicalKey, limitOnly, anonKeys);
    }

    /// <summary>A <c>mountinfo</c> path with each <c>\ooo</c> octal escape decoded.</summary>
    private static string Unescape(string field)
    {
        if (!field.Contains('\\')) return field;
        System.Text.StringBuilder text = new(field.Length);
        for (int i = 0; i < field.Length; i++)
        {
            if (field[i] == '\\' && i + 3 < field.Length
                && field[i + 1] is >= '0' and <= '7' && field[i + 2] is >= '0' and <= '7' && field[i + 3] is >= '0' and <= '7')
            {
                text.Append((char)(((field[i + 1] - '0') << 6) | ((field[i + 2] - '0') << 3) | (field[i + 3] - '0')));
                i += 3;
            }
            else
            {
                text.Append(field[i]);
            }
        }
        return text.ToString();
    }

    private static bool Exposes(string mountRoot, string group)
    {
        string g = "/" + group.Trim().Trim('/'), r = "/" + mountRoot.Trim().Trim('/');
        return r == "/" || g == r || g.StartsWith(r + "/", StringComparison.Ordinal);
    }

    /// <summary><paramref name="group"/> relative to the mounted tree's root <paramref name="mountRoot"/>; a group outside it (one the
    /// mount does not show) reads as the mount itself.</summary>
    private static string MountRelative(string group, string mountRoot)
    {
        string g = "/" + group.Trim().Trim('/'), r = "/" + mountRoot.Trim().Trim('/');
        if (r == "/") return g;
        if (g == r) return "/";
        return g.StartsWith(r + "/", StringComparison.Ordinal) ? g[r.Length..] : "/";
    }

    /// <summary>The tightest level from the group at <paramref name="group"/> (relative to <paramref name="mount"/>) up to the mount. A group
    /// outside the cgroup namespace's root shows as a path with <c>..</c>; it is read as the mount itself.</summary>
    private static long? Walk(string mount, string group, string limitName, string usageName, string inactiveKey, string? hierarchicalKey,
        bool limitOnly, string[]? anonKeys = null)
    {
        string relative = group.Trim().Trim('/');
        if (relative.Split('/').Contains("..")) relative = "";
        string top = Path.GetFullPath(mount).TrimEnd(Path.DirectorySeparatorChar);
        string dir = relative.Length == 0 ? top : Path.GetFullPath(Path.Combine(top, relative));
        long? tightest = null;
        while (true)
        {
            tightest = Smaller(tightest, LevelAvailable(dir, limitName, usageName, inactiveKey, hierarchicalKey, limitOnly, anonKeys));
            if (dir.Length <= top.Length) return tightest;
            dir = Path.GetDirectoryName(dir) ?? top;
        }
    }

    /// <summary>One level's limit less its working set, or its limit alone when <paramref name="limitOnly"/>; null when it sets no limit.</summary>
    private static long? LevelAvailable(string dir, string limitName, string usageName, string inactiveKey, string? hierarchicalKey,
        bool limitOnly, string[]? anonKeys = null)
    {
        try
        {
            string limitFile = Path.Combine(dir, limitName), usageFile = Path.Combine(dir, usageName), statFile = Path.Combine(dir, "memory.stat");
            if (!File.Exists(limitFile) || (!limitOnly && anonKeys is null && !File.Exists(usageFile))) return null;
            string? stat = File.Exists(statFile) ? File.ReadAllText(statFile) : null;
            long limit = long.TryParse(File.ReadAllText(limitFile).Trim(), out long parsed) ? parsed : long.MaxValue;   // "max": no limit
            if (hierarchicalKey is not null && stat is not null && StatValue(stat, hierarchicalKey) is > 0 and var inherited)
                limit = Math.Min(limit, inherited);
            if (limitOnly) return limit >= NoLimitBytes ? null : limit;
            if (anonKeys is not null)
            {
                // Anonymous and shared memory only: the level counts nothing without a memory.stat to read them from.
                if (limit >= NoLimitBytes || stat is null) return null;
                long held = 0;
                foreach (string key in anonKeys) held += StatValue(stat, key);
                return Math.Max(0, limit - held);
            }
            if (limit >= NoLimitBytes || !long.TryParse(File.ReadAllText(usageFile).Trim(), out long usage)) return null;
            long inactive = stat is null ? 0 : StatValue(stat, inactiveKey);
            long workingSet = Math.Max(0, usage - Math.Min(inactive, usage));
            return Math.Max(0, limit - workingSet);
        }
        catch (Exception)
        {
            // One unreadable level (EACCES on an ancestor, say) must not discard the levels already read.
            return null;
        }
    }

    private static long StatValue(string stat, string key)
    {
        foreach (string line in stat.Split('\n'))
        {
            string[] parts = line.Split(' ', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length == 2 && parts[0] == key && long.TryParse(parts[1], out long value)) return value;
        }
        return 0;
    }

    private static long? Smaller(long? a, long? b) => a is null ? b : b is null ? a : Math.Min(a.Value, b.Value);

    [StructLayout(LayoutKind.Sequential)]
    private struct MEMORYSTATUSEX
    {
        public uint dwLength;
        public uint dwMemoryLoad;
        public ulong ullTotalPhys;
        public ulong ullAvailPhys;
        public ulong ullTotalPageFile;
        public ulong ullAvailPageFile;
        public ulong ullTotalVirtual;
        public ulong ullAvailVirtual;
        public ulong ullAvailExtendedVirtual;
    }

    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool GlobalMemoryStatusEx(ref MEMORYSTATUSEX lpBuffer);

    private static long? AvailableBytesWindows()
    {
        MEMORYSTATUSEX status = new() { dwLength = (uint)Marshal.SizeOf<MEMORYSTATUSEX>() };
        return GlobalMemoryStatusEx(ref status) ? (long)status.ullAvailPhys : null;
    }
}
