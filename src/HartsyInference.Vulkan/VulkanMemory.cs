using HartsyInference.Core.Configuration;
using System.Diagnostics;
using System.Numerics;
using HartsyInference.Core.Logging;

namespace HartsyInference.Vulkan;

/// <summary>Low-level VkDeviceMemory wrapper analogous to CudaMemory. Selects the right memory type from the physical-device properties and binds it to a buffer. Higher-level allocator (<see cref="VulkanMemoryAllocator"/>) sub-allocates from these.</summary>
public static class VulkanMemoryHelpers
{
    /// <summary>Picks a memory type index that satisfies <c>memoryTypeBitsMask</c> and contains all <c>required</c> property flags. Among candidates, prefers ones with the most <c>preferred</c> flags set and the fewest extras.</summary>
    public static uint FindMemoryType(
        in VkPhysicalDeviceMemoryProperties memProps,
        uint memoryTypeBitsMask,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred = 0)
    {
        uint best = uint.MaxValue;
        int bestScore = int.MinValue;
        for (uint i = 0; i < memProps.memoryTypeCount; i++)
        {
            if ((memoryTypeBitsMask & (1u << (int)i)) == 0) continue;
            VkMemoryType t = memProps.GetMemoryType((int)i);
            if ((t.propertyFlags & required) != required) continue;

            int score = BitOperations.PopCount((uint)(t.propertyFlags & preferred)) * 4;
            // Penalize extras (e.g. don't pick HOST_CACHED when only HOST_VISIBLE was wanted)
            VkMemoryPropertyFlags extras = t.propertyFlags & ~required & ~preferred;
            score -= BitOperations.PopCount((uint)extras);

            if ((required & VkMemoryPropertyFlags.DeviceLocal) != 0)
            {
                ulong heapSize = memProps.GetMemoryHeap((int)t.heapIndex).size;
                score += (int)Math.Min(heapSize >> 30, int.MaxValue);
            }

            if (score > bestScore) { bestScore = score; best = i; }
        }
        if (best == uint.MaxValue)
            throw new VulkanException(-8, $"No memory type satisfies typeBits=0x{memoryTypeBitsMask:X8} required={required}");
        return best;
    }
}

/// <summary>One sub-allocated region inside a <see cref="VulkanMemoryBlock"/>. Returned by <see cref="VulkanMemoryAllocator.Allocate"/>; freed via <see cref="VulkanMemoryAllocator.Free"/>.</summary>
public readonly record struct VulkanAllocation(ulong DeviceMemory, ulong Offset, ulong Size, nint MappedPointer,
    uint MemoryTypeIndex, int BlockId)
{
    /// <summary>Empty allocation sentinel; used for unsuccessful or never-bound allocations.</summary>
    public bool IsEmpty => DeviceMemory == 0 && Size == 0;
}

/// <summary>One backing <see cref="VkDeviceMemory"/> with a sorted free-list. Internal to <see cref="VulkanMemoryAllocator"/>.</summary>
internal sealed class VulkanMemoryBlock : IDisposable
{
    public ulong DeviceMemory;
    public ulong Size;
    public uint MemoryTypeIndex;
    public uint HeapIndex;
    public VkMemoryPropertyFlags PropertyFlags;
    public nint MappedPointer;
    public int BlockId;
    public int LiveAllocations;
    public List<(ulong Offset, ulong Size)> FreeList = new();
    public bool IsDedicated;     // single-allocation-per-block (for tensors larger than slab size)

    private nint _device;

    public VulkanMemoryBlock(nint device, ulong deviceMemory, ulong size, uint memoryTypeIndex,
                             uint heapIndex, VkMemoryPropertyFlags flags, nint mapped, int blockId, bool dedicated)
    {
        _device = device;
        DeviceMemory = deviceMemory;
        Size = size;
        MemoryTypeIndex = memoryTypeIndex;
        HeapIndex = heapIndex;
        PropertyFlags = flags;
        MappedPointer = mapped;
        BlockId = blockId;
        IsDedicated = dedicated;
        FreeList.Add((0, size));
    }

    /// <summary>The free bytes of all spans together.</summary>
    public ulong FreeBytes
    {
        get
        {
            ulong free = 0;
            foreach ((ulong _, ulong sz) in FreeList) free += sz;
            return free;
        }
    }

    /// <summary>The size of the smallest free span that holds the request; ulong.MaxValue when none does.</summary>
    public ulong TightestSpan(ulong size, ulong alignment)
    {
        ulong tightest = ulong.MaxValue;
        foreach ((ulong off, ulong sz) in FreeList)
        {
            ulong padding = ((off + alignment - 1) & ~(alignment - 1)) - off;
            if (sz >= padding + size && sz < tightest) tightest = sz;
        }
        return tightest;
    }

    /// <summary>First-fit allocation. Returns offset on success; ulong.MaxValue when no fit.</summary>
    public ulong TryAllocate(ulong size, ulong alignment)
    {
        for (int i = 0; i < FreeList.Count; i++)
        {
            (ulong off, ulong sz) = FreeList[i];
            ulong alignedOff = (off + alignment - 1) & ~(alignment - 1);
            ulong padding = alignedOff - off;
            if (sz >= padding + size)
            {
                ulong remainingTail = sz - padding - size;
                FreeList.RemoveAt(i);
                if (padding > 0) FreeList.Insert(i++, (off, padding));
                if (remainingTail > 0) FreeList.Insert(i, (alignedOff + size, remainingTail));
                LiveAllocations++;
                return alignedOff;
            }
        }
        return ulong.MaxValue;
    }

    /// <summary>Returns a previously allocated region to the free-list, coalescing with adjacent free spans.</summary>
    public void Free(ulong offset, ulong size)
    {
        // Insert sorted, then merge adjacent
        int insertIdx = FreeList.BinarySearch((offset, size), Comparer<(ulong, ulong)>.Create(
            (a, b) => a.Item1.CompareTo(b.Item1)));
        if (insertIdx < 0) insertIdx = ~insertIdx;
        FreeList.Insert(insertIdx, (offset, size));
        Coalesce();
        LiveAllocations--;
    }

    private void Coalesce()
    {
        for (int i = 0; i < FreeList.Count - 1;)
        {
            (ulong o1, ulong s1) = FreeList[i];
            (ulong o2, ulong s2) = FreeList[i + 1];
            if (o1 + s1 == o2)
            {
                FreeList[i] = (o1, s1 + s2);
                FreeList.RemoveAt(i + 1);
            }
            else i++;
        }
    }

    public void Dispose()
    {
        if (DeviceMemory != 0)
        {
            if (MappedPointer != 0) VulkanApi.vkUnmapMemory(_device, DeviceMemory);
            VulkanApi.vkFreeMemory(_device, DeviceMemory, 0);
            DeviceMemory = 0;
        }
        GC.SuppressFinalize(this);
    }

    ~VulkanMemoryBlock()
    {
        if (DeviceMemory != 0)
        {
            if (MappedPointer != 0) VulkanApi.vkUnmapMemory(_device, DeviceMemory);
            VulkanApi.vkFreeMemory(_device, DeviceMemory, 0);
        }
    }
}

/// <summary>Two-tier slab allocator. Sub-allocates buffer regions from large pre-allocated device-memory blocks.</summary>
/// <remarks>Blocks are 64 MB for big tensors/weights, 8 MB for small temporaries; allocations at or above
/// <see cref="DedicatedThreshold"/> get their own block sized exactly to the request. Dedicated blocks are
/// POOLED like slab blocks: a request goes to the block whose free span fits it most tightly instead of to a
/// new one, and a block is only destroyed under memory pressure via <see cref="ReleaseEmptySlabs"/>. One buffer
/// that lives on keeps its whole block from being released, so a dedicated block takes only a request that fills
/// at least half of its free span, and any other only when the driver has no memory left for a new block. Pooling
/// matters: a large activation buffer is freed and re-allocated at the SAME size every dispatch in a hot
/// loop (e.g. every <c>Silu</c>/<c>RmsNorm</c> call), and a real <c>vkAllocateMemory</c>/<c>vkFreeMemory</c>
/// pair per call costs far more than reusing a pooled block. Not thread-safe — the engine uses one allocator
/// per <see cref="VulkanBackend"/>.</remarks>
public sealed class VulkanMemoryAllocator(nint device, in VkPhysicalDeviceMemoryProperties memProps) : IDisposable
{
    public const ulong SlabLarge = 64UL * 1024 * 1024;
    public const ulong SlabSmall = 8UL * 1024 * 1024;
    public const ulong DedicatedThreshold = 16UL * 1024 * 1024;

    private readonly nint _device = device;
    private readonly VkPhysicalDeviceMemoryProperties _memProps = memProps;
    private readonly List<VulkanMemoryBlock> _blocks = new();
    private int _nextBlockId;
    private bool _disposed;

    // ── vkAllocateMemory cost diagnostics ────────────────────────────────────────────────────────────────
    // Answers "is the block-pooling gap's reserved-VRAM growth actually costing wall-clock, or just
    // reserving bytes?" (see docs/Checklists/TROUBLESHOOTING.md's Krea2Block full-scale finding) — always
    // counted (two field writes is free) so a caller doesn't need HARTSYINFERENCE_VK_PROFILE=1 to see it.
    private long _vkAllocateMemoryCallCount;
    private double _vkAllocateMemoryTotalMs;

    /// <summary>Cumulative <c>vkAllocateMemory</c> call count and host-wall-clock time spent inside it (including any OOM-retry re-attempt) since construction — isolates driver allocation cost from everything else a GEMM call pays for.</summary>
    public (long CallCount, double TotalMs) VkAllocateMemoryStats => (_vkAllocateMemoryCallCount, _vkAllocateMemoryTotalMs);

    /// <summary>Diagnostic snapshot of every live block's pooling state — lets a caller tell empty-and-idle blocks (reclaimable) apart from blocks pinned by a live sub-allocation (not reclaimable by eviction alone; see the placement question in TROUBLESHOOTING.md).</summary>
    public IReadOnlyList<(bool IsDedicated, int LiveAllocations, ulong Size)> SnapshotBlocks()
    {
        (bool, int, ulong)[] snapshot = new (bool, int, ulong)[_blocks.Count];
        for (int i = 0; i < _blocks.Count; i++)
            snapshot[i] = (_blocks[i].IsDedicated, _blocks[i].LiveAllocations, _blocks[i].Size);
        return snapshot;
    }

    /// <summary>Asked for room of a memory type before a new block is allocated; returns true when it returned memory of
    /// that type to the pool, so the pool is scanned again. Lets frees still pending on the GPU timeline be reused
    /// instead of growing the pool.</summary>
    public Func<ulong, uint, bool>? OnNeedSpace { get; set; }

    /// <summary>Optional callback fired on OOM allocation — used by VulkanBackend to flush the command stream and drain the deferred-free list before retrying. Set after the stream is constructed (chicken-and-egg: allocator created before stream).</summary>
    public Action? OnOutOfMemory { get; set; }

    /// <summary>Optional callback producing a human-readable VRAM breakdown, logged right before a genuine (post-retry) OOM is thrown — the allocator's own byte/block counters don't cover weight/activation caches or step-graph-retained buffers (those live in VulkanGpuTransferHelper), so VulkanBackend wires this up to include the full picture. Diagnostic only; adds no cost on the success path.</summary>
    public Func<string>? OnOutOfMemoryDiagnostic { get; set; }

    public VulkanAllocation Allocate(
        ulong size, ulong alignment,
        uint memoryTypeBitsMask,
        VkMemoryPropertyFlags required,
        VkMemoryPropertyFlags preferred = 0)
    {
        if (size == 0)
            throw new ArgumentOutOfRangeException(nameof(size), "Allocation size must be > 0");
        if (alignment == 0) alignment = 16;

        uint typeIdx = VulkanMemoryHelpers.FindMemoryType(in _memProps, memoryTypeBitsMask, required, preferred);

        // Pooled blocks first, then whatever the stream can hand back, before the driver is asked for a new block.
        VulkanAllocation pooled = TryAllocatePooled(size, alignment, typeIdx, anyFit: false);
        while (pooled.IsEmpty && OnNeedSpace is not null && OnNeedSpace(size, typeIdx))
            pooled = TryAllocatePooled(size, alignment, typeIdx, anyFit: false);
        if (!pooled.IsEmpty) return pooled;

        // Large (>= DedicatedThreshold) requests get a new block sized exactly to fit; smaller ones share a slab.
        bool dedicated = size >= DedicatedThreshold;
        ulong blockSize = dedicated ? size : size > SlabSmall ? SlabLarge : SlabSmall;
        VulkanMemoryBlock newBlock;
        try
        {
            newBlock = AllocateBlock(blockSize, typeIdx, dedicated);
        }
        catch (VulkanException ex) when (ex.ErrorCode == (int)VkResult.ErrorOutOfDeviceMemory)
        {
            pooled = TryAllocatePooled(size, alignment, typeIdx, anyFit: true);
            if (!pooled.IsEmpty) return pooled;
            LogOutOfMemory(size, typeIdx);
            throw;
        }
        _blocks.Add(newBlock);
        ulong newOff = newBlock.TryAllocate(size, alignment);
        if (newOff == ulong.MaxValue)
            throw new VulkanException(-2, $"Sub-allocation of {size} bytes failed even in fresh block of {blockSize}");
        return new VulkanAllocation(newBlock.DeviceMemory, newOff, size,
            newBlock.MappedPointer == 0 ? 0 : newBlock.MappedPointer + (nint)newOff,
            typeIdx, newBlock.BlockId);
    }

    /// <summary>Serves the request from the block of the type whose free span fits it most tightly, or returns an empty allocation.
    /// Without <paramref name="anyFit"/> it leaves out the dedicated blocks whose span is more than twice the request.</summary>
    private VulkanAllocation TryAllocatePooled(ulong size, ulong alignment, uint typeIdx, bool anyFit)
    {
        VulkanMemoryBlock? best = null;
        ulong tightest = ulong.MaxValue;
        foreach (VulkanMemoryBlock b in _blocks)
        {
            if (b.MemoryTypeIndex != typeIdx) continue;
            ulong span = b.TightestSpan(size, alignment);
            if (span >= tightest || (b.IsDedicated && !anyFit && span / 2 > size)) continue;
            best = b;
            tightest = span;
        }
        if (best is null) return default;
        ulong off = best.TryAllocate(size, alignment);
        return new VulkanAllocation(best.DeviceMemory, off, size,
            best.MappedPointer == 0 ? 0 : best.MappedPointer + (nint)off, typeIdx, best.BlockId);
    }

    private VulkanMemoryBlock AllocateBlock(ulong size, uint typeIdx, bool dedicated)
    {
        VkMemoryAllocateInfo ai = new()
        {
            sType = VkStructureType.MemoryAllocateInfo,
            allocationSize = size,
            memoryTypeIndex = typeIdx,
        };
        Stopwatch allocSw = Stopwatch.StartNew();
        VkResult r = VulkanApi.vkAllocateMemory(_device, in ai, 0, out ulong mem);
        _vkAllocateMemoryCallCount++;
        if (r == VkResult.ErrorOutOfDeviceMemory && OnOutOfMemory is not null)
        {
            // Drain the command-stream's deferred-free list and any pending command buffers.
            // Mirrors CUDA's cuMemAlloc OOM retry path.
            OnOutOfMemory();
            r = VulkanApi.vkAllocateMemory(_device, in ai, 0, out mem);
            _vkAllocateMemoryCallCount++;
        }
        allocSw.Stop();
        _vkAllocateMemoryTotalMs += allocSw.Elapsed.TotalMilliseconds;
        r.ThrowOnError($"vkAllocateMemory(size={size}, typeIdx={typeIdx})");

        nint mapped = 0;
        VkMemoryType mt = _memProps.GetMemoryType((int)typeIdx);
        if ((mt.propertyFlags & VkMemoryPropertyFlags.HostVisible) != 0)
        {
            VulkanApi.vkMapMemory(_device, mem, 0, VkConstants.WholeSize, 0, out mapped)
                .ThrowOnError("vkMapMemory");
        }

        return new VulkanMemoryBlock(_device, mem, size, typeIdx, mt.heapIndex, mt.propertyFlags, mapped, _nextBlockId++, dedicated);
    }

    // The biggest blocks with the most free memory come first: they show whether buffers that live on hold memory no request can use.
    private void LogOutOfMemory(ulong size, uint typeIdx)
    {
        if (OnOutOfMemoryDiagnostic is null) return;
        try
        {
            IEnumerable<string> stuck = _blocks.Where(b => b.MemoryTypeIndex == typeIdx).OrderByDescending(b => b.FreeBytes).Take(8)
                .Select(b => $"{b.FreeBytes >> 20} of {b.Size >> 20} MB free beside {b.LiveAllocations}");
            Logs.Warning($"Vulkan OOM diagnostics (allocating {size} bytes, typeIdx={typeIdx}):\n{OnOutOfMemoryDiagnostic()}\n"
                + $"  blocks with the most free memory: {string.Join("; ", stuck)}");
        }
        catch (Exception ex) { Logs.Warning($"Vulkan OOM diagnostics callback itself failed: {ex.Message}"); }
    }

    /// <summary>Returns a sub-allocated region to its owning block's free-list. The block itself (dedicated or slab) is kept alive even when it empties — see the pooling note on the class doc comment — and is only actually destroyed by <see cref="ReleaseEmptySlabs"/> under memory pressure.</summary>
    public void Free(VulkanAllocation a)
    {
        if (a.IsEmpty) return;
        for (int i = 0; i < _blocks.Count; i++)
        {
            if (_blocks[i].BlockId == a.BlockId)
            {
                _blocks[i].Free(a.Offset, a.Size);
                return;
            }
        }
    }

    /// <summary>Releases every slab block that has zero live allocations. Called from the OOM retry path to reclaim memory held by empty slabs that haven't been touched recently.</summary>
    public int ReleaseEmptySlabs()
    {
        int released = 0;
        for (int i = _blocks.Count - 1; i >= 0; i--)
        {
            if (_blocks[i].LiveAllocations == 0)
            {
                _blocks[i].Dispose();
                _blocks.RemoveAt(i);
                released++;
            }
        }
        return released;
    }

    /// <summary>Returns total bytes currently sub-allocated across all blocks of the given heap.</summary>
    public ulong UsedBytes(uint heapIndex)
    {
        ulong used = 0;
        foreach (VulkanMemoryBlock b in _blocks)
        {
            if (b.HeapIndex != heapIndex) continue;
            used += b.Size - b.FreeBytes;
        }
        return used;
    }

    /// <summary>Returns total reserved bytes (block-level) on the given heap.</summary>
    public ulong ReservedBytes(uint heapIndex)
    {
        ulong total = 0;
        foreach (VulkanMemoryBlock b in _blocks)
            if (b.HeapIndex == heapIndex) total += b.Size;
        return total;
    }

    /// <summary>Number of underlying VkDeviceMemory allocations (counts against the device's 4096-allocation limit).</summary>
    public int BlockCount => _blocks.Count;

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        foreach (VulkanMemoryBlock b in _blocks) b.Dispose();
        _blocks.Clear();
    }
}

/// <summary>A typed buffer view over a sub-allocated region of <see cref="VkDeviceMemory"/>. Owns its <see cref="VkBuffer"/> handle but not the underlying memory (the allocator owns the slab block).</summary>
public sealed class VulkanBuffer : IDisposable
{
    private readonly nint _device;
    private readonly VulkanMemoryAllocator _allocator;
    public ulong Handle { get; private set; }
    public VulkanAllocation Allocation { get; }
    public ulong Size { get; }
    public VkBufferUsageFlags Usage { get; }

    /// <summary>Returns the host-visible mapped pointer if this buffer is on a HOST_VISIBLE memory type; 0 otherwise.</summary>
    public nint MappedPointer => Allocation.MappedPointer;

    /// <summary>Set for the buffers of an aliased group (<see cref="VulkanBufferFactory.CreateAliasedGroup"/>): the one allocation they all
    /// sit in, freed by whichever of them is disposed last. Null for an ordinary buffer, which owns its <see cref="Allocation"/>.</summary>
    private readonly SharedVulkanAllocation? _shared;

    internal VulkanBuffer(nint device, VulkanMemoryAllocator alloc, ulong handle,
                          VulkanAllocation allocation, ulong size, VkBufferUsageFlags usage,
                          SharedVulkanAllocation? shared = null)
    {
        _device = device;
        _allocator = alloc;
        Handle = handle;
        Allocation = allocation;
        Size = size;
        Usage = usage;
        _shared = shared;
    }

    /// <summary>Hands the buffer's memory back: its own allocation, or its share of a group's, freed when the last sharer lets go.</summary>
    private void FreeMemory()
    {
        if (_shared is null)
        {
            _allocator.Free(Allocation);
        }
        else if (Interlocked.Decrement(ref _shared.Refs) == 0)
        {
            _allocator.Free(_shared.Allocation);
        }
    }

    /// <summary>Views the buffer's mapped memory as a typed span.</summary>
    /// <remarks>Throws if the buffer is not on a host-visible memory type — use staging upload/download instead.</remarks>
    public unsafe Span<T> AsSpan<T>() where T : unmanaged
    {
        if (Allocation.MappedPointer == 0)
            throw new InvalidOperationException("VulkanBuffer is not host-visible — cannot map. Use staging upload instead.");
        // Size is a 64-bit VkDeviceSize; a >2 GB buffer (or >2^31 byte elements) overflows
        // a Span's int length. Fail loudly instead of silently truncating to a partial view.
        ulong count = Size / (ulong)sizeof(T);
        if (count > int.MaxValue)
            throw new InvalidOperationException($"VulkanBuffer has {count} elements of {typeof(T).Name}, exceeding Span's int.MaxValue length. Access it in chunks.");
        return new Span<T>((void*)Allocation.MappedPointer, (int)count);
    }

    public void Dispose()
    {
        if (Handle != 0)
        {
            Stopwatch? destroySw = VulkanBufferDiagnostics.TimingEnabled ? Stopwatch.StartNew() : null;
            VulkanApi.vkDestroyBuffer(_device, Handle, 0);
            Handle = 0;
            FreeMemory();
            VulkanBufferDiagnostics.RecordDestroy(destroySw?.Elapsed.TotalMilliseconds ?? 0);
        }
        GC.SuppressFinalize(this);
    }

    ~VulkanBuffer()
    {
        if (Handle != 0)
        {
            VulkanApi.vkDestroyBuffer(_device, Handle, 0);
            FreeMemory();
        }
    }
}

/// <summary>One memory allocation under several <see cref="VulkanBuffer"/>s (an aliased group); <see cref="Refs"/> counts the buffers still alive.</summary>
internal sealed class SharedVulkanAllocation(VulkanAllocation allocation, int refs)
{
    public VulkanAllocation Allocation { get; } = allocation;
    public int Refs = refs;
}

/// <summary>A span buffer over a run of equal-sized member buffers: <see cref="Members"/>[i] aliases bytes <c>i * Stride ..</c> of
/// <see cref="Span"/>, all in one allocation. Members are ordinary buffers for every op that binds a whole buffer; the span lets a
/// shader address member i at <c>i * Stride</c>.</summary>
public sealed class VulkanAliasedGroup(VulkanBuffer span, VulkanBuffer[] members, ulong stride)
{
    public VulkanBuffer Span { get; } = span;
    public VulkanBuffer[] Members { get; } = members;
    public ulong Stride { get; } = stride;

    /// <summary>Members not yet released; the span is released with the last one.</summary>
    public int Live { get; set; } = members.Length;
}

/// <summary>Diagnostic-only counters for per-<see cref="VulkanBuffer"/> object overhead (<c>vkCreateBuffer</c>/<c>vkGetBufferMemoryRequirements</c>/<c>vkBindBufferMemory</c>/<c>vkDestroyBuffer</c>) — separate from <see cref="VulkanMemoryAllocator.VkAllocateMemoryStats"/>, which only measures the underlying <c>vkAllocateMemory</c> block calls. A tensor pays this cost on every create/destroy regardless of whether its memory came from a pooled block or a fresh one, so it can dominate even when block-pooling is working perfectly. Process-wide (not per-backend) since <see cref="VulkanBufferFactory"/> is static; diff two snapshots around the region being measured. Counts are always on (a `long` increment is free, same convention as <c>VulkanBackend</c>'s GEMM engagement counters); the per-call <see cref="Stopwatch"/> timing is gated on <c>HARTSYINFERENCE_VK_PROFILE=1</c> since this runs on every tensor create/destroy in every model, not just diagnostic benchmarks.</summary>
public static class VulkanBufferDiagnostics
{
    internal static readonly bool TimingEnabled = EngineKnobs.VkProfile.Value;

    private static long _createCount;
    private static double _createTotalMs;
    private static long _destroyCount;
    private static double _destroyTotalMs;

    public static (long CreateCount, double CreateTotalMs, long DestroyCount, double DestroyTotalMs) Snapshot()
        => (_createCount, _createTotalMs, _destroyCount, _destroyTotalMs);

    internal static void RecordCreate(double ms) { _createCount++; _createTotalMs += ms; }
    internal static void RecordDestroy(double ms) { _destroyCount++; _destroyTotalMs += ms; }
}

/// <summary>Static buffer-creation helper: creates a VkBuffer + binds it to allocator-provided memory.</summary>
public static class VulkanBufferFactory
{
    /// <summary>The <c>VkBuffer</c> size for a storage buffer of <paramref name="requested"/> bytes: rounded up to a whole
    /// 32-bit word, the size every buffer is created with. Internal so the sizing tests check the size that is created.</summary>
    internal static ulong VkBufferBytes(ulong requested) => (requested + 3) & ~3UL;

    /// <summary>Creates a <c>VkBuffer</c> of the given size/usage and binds allocator-sub-allocated memory to it.</summary>
    public static VulkanBuffer Create(
        nint device,
        VulkanMemoryAllocator allocator,
        in VkPhysicalDeviceMemoryProperties memProps,
        ulong size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags requiredProps,
        VkMemoryPropertyFlags preferredProps = 0)
    {
        Stopwatch? createSw = VulkanBufferDiagnostics.TimingEnabled ? Stopwatch.StartNew() : null;
        VkBufferCreateInfo bci = new()
        {
            sType = VkStructureType.BufferCreateInfo,
            // Rounded up to a whole 32-bit word: shaders read storage buffers as uint arrays, and a byte-packed tensor
            // (a GGUF row of 34- or 210-byte blocks) can end mid-word. With the descriptor range at WHOLE_SIZE, that
            // last word is then inside the buffer rather than undefined. The VulkanBuffer keeps the requested size.
            size = VkBufferBytes(size),
            usage = usage,
            sharingMode = VkSharingMode.Exclusive,
        };
        VulkanApi.vkCreateBuffer(device, in bci, 0, out ulong buffer)
            .ThrowOnError("vkCreateBuffer");

        VulkanApi.vkGetBufferMemoryRequirements(device, buffer, out VkMemoryRequirements req);

        VulkanAllocation alloc = allocator.Allocate(req.size, req.alignment, req.memoryTypeBits, requiredProps, preferredProps);
        VulkanApi.vkBindBufferMemory(device, buffer, alloc.DeviceMemory, alloc.Offset)
            .ThrowOnError("vkBindBufferMemory");

        VulkanBufferDiagnostics.RecordCreate(createSw?.Elapsed.TotalMilliseconds ?? 0);
        return new VulkanBuffer(device, allocator, buffer, alloc, size, usage);
    }

    /// <summary>Creates <paramref name="count"/> buffers of <paramref name="memberBytes"/> bound <paramref name="stride"/> bytes apart in ONE
    /// allocation, plus a span buffer over all of them, so ops that bind a whole buffer keep working on every member while a shader can
    /// address member i at <c>i * stride</c> of the span. Returns null when the driver's alignment for the members does not divide
    /// <paramref name="stride"/>; the caller then allocates the members one by one.</summary>
    public static VulkanAliasedGroup? CreateAliasedGroup(
        nint device,
        VulkanMemoryAllocator allocator,
        ulong memberBytes,
        int count,
        ulong stride,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags requiredProps,
        VkMemoryPropertyFlags preferredProps = 0)
    {
        ulong memberSize = (memberBytes + 3) & ~3UL;
        ulong spanSize = (ulong)(count - 1) * stride + memberSize;
        List<ulong> created = new();
        try
        {
            ulong span = CreateRaw(device, spanSize, usage, created);
            VulkanApi.vkGetBufferMemoryRequirements(device, span, out VkMemoryRequirements spanReq);
            ulong[] handles = new ulong[count];
            for (int i = 0; i < count; i++) handles[i] = CreateRaw(device, memberSize, usage, created);
            VulkanApi.vkGetBufferMemoryRequirements(device, handles[0], out VkMemoryRequirements memberReq);
            ulong alignment = Math.Max(spanReq.alignment, memberReq.alignment);
            uint typeBits = spanReq.memoryTypeBits & memberReq.memoryTypeBits;
            if (typeBits == 0 || stride % memberReq.alignment != 0 || memberReq.size > stride)
            {
                DestroyAll(device, created);
                return null;
            }
            ulong total = Math.Max(spanReq.size, (ulong)(count - 1) * stride + memberReq.size);
            VulkanAllocation alloc = allocator.Allocate(total, alignment, typeBits, requiredProps, preferredProps);
            VulkanApi.vkBindBufferMemory(device, span, alloc.DeviceMemory, alloc.Offset).ThrowOnError("vkBindBufferMemory");
            SharedVulkanAllocation shared = new(alloc, count + 1);
            VulkanBuffer[] members = new VulkanBuffer[count];
            for (int i = 0; i < count; i++)
            {
                ulong off = (ulong)i * stride;
                VulkanApi.vkBindBufferMemory(device, handles[i], alloc.DeviceMemory, alloc.Offset + off).ThrowOnError("vkBindBufferMemory");
                VulkanAllocation view = alloc with
                {
                    Offset = alloc.Offset + off,
                    Size = memberSize,
                    MappedPointer = alloc.MappedPointer == 0 ? 0 : alloc.MappedPointer + (nint)off,
                };
                members[i] = new VulkanBuffer(device, allocator, handles[i], view, memberBytes, usage, shared);
            }
            VulkanBuffer spanBuffer = new(device, allocator, span, alloc, spanSize, usage, shared);
            created.Clear();
            return new VulkanAliasedGroup(spanBuffer, members, stride);
        }
        catch
        {
            DestroyAll(device, created);
            throw;
        }
    }

    private static ulong CreateRaw(nint device, ulong size, VkBufferUsageFlags usage, List<ulong> created)
    {
        VkBufferCreateInfo bci = new()
        {
            sType = VkStructureType.BufferCreateInfo,
            size = VkBufferBytes(size),
            usage = usage,
            sharingMode = VkSharingMode.Exclusive,
        };
        VulkanApi.vkCreateBuffer(device, in bci, 0, out ulong buffer).ThrowOnError("vkCreateBuffer");
        created.Add(buffer);
        return buffer;
    }

    private static void DestroyAll(nint device, List<ulong> handles)
    {
        foreach (ulong h in handles) VulkanApi.vkDestroyBuffer(device, h, 0);
        handles.Clear();
    }
}
