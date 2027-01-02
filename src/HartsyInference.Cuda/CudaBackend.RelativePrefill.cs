using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda.Profiling;

namespace HartsyInference.Cuda;

public sealed partial class CudaBackend
{
    /// <inheritdoc cref="IBackend.TryRelativeAttentionPrefill"/>
    public bool TryRelativeAttentionPrefill(Tensor output, Tensor query, Tensor kv, Tensor relative, Tensor bias,
        Tensor sinks, Tensor gate, int window)
    {
        static bool Matrix(Tensor t) => t.DType == DType.F32 && t.Shape.Rank == 2;
        if (!Matrix(output) || !Matrix(query) || !Matrix(kv) || !Matrix(relative) || !Matrix(bias) || !Matrix(sinks) || !Matrix(gate))
            return false;
        if (query.Shape[0] is < 1 or > 512 || sinks.Shape[1] is < 1 or > 64 || kv.Shape[0] > 32768 ||
            kv.Shape[0] < query.Shape[0] || kv.Shape[1] is < 256 or > 16384 || kv.Shape[1] % 256 != 0 ||
            bias.Shape[0] is < 1 or > 32768 || bias.Shape[1] != 16 || window < 0) return false;
        int rows = (int)query.Shape[0], heads = (int)sinks.Shape[1], positions = (int)kv.Shape[0], kvHeads = (int)kv.Shape[1] / 256;
        if (sinks.Shape[0] != rows || heads % kvHeads != 0 || query.Shape[1] != heads * 128 || gate.Shape != query.Shape ||
            output.Shape != query.Shape || relative.Shape != new TensorShape(rows, heads * 16)) return false;

        using NvtxRange _nvtx = NvtxRange.Push("RelativeAttentionPrefill");
        using OpScope _op = EnterOp();
        EnsureKernels();
        if (!_kernels!.HasRelativePrefill) return false;
        int columns = window == 0 ? positions : Math.Min(window, positions);
        // Leave space for static block reductions under the 48 KiB dynamic shared memory limit.
        int batch = columns <= 12000 ? rows * heads : Math.Min(rows * heads, 256);
        nuint workspace = columns <= 12000 ? 0 : (nuint)(columns * batch * sizeof(float));
        nuint bytes = GpuTransferHelper.ByteSize(output);
        nuint required = workspace + 3 * bytes + GpuTransferHelper.ByteSize(kv) + GpuTransferHelper.ByteSize(bias)
            + GpuTransferHelper.ByteSize(relative) + GpuTransferHelper.ByteSize(sinks);
        GateReading memory = ReadGate();
        bool over = required > Math.Min(memory.Free, memory.Budget);
        LogGate("relativePrefill", over, memory);
        if (over) return false;

        ulong destination = 0, scratch = 0, q = 0, keys = 0, rel = 0, table = 0, sink = 0, gates = 0;
        try
        {
            destination = GpuTransferHelper.AllocateDevice(bytes);
            if (workspace != 0) scratch = GpuTransferHelper.AllocateDevice(workspace);
            q = GpuTransferHelper.CopyToDevice(query);
            keys = GpuTransferHelper.CopyToDevice(kv);
            rel = GpuTransferHelper.CopyToDevice(relative);
            table = GpuTransferHelper.CopyToDevice(bias);
            sink = GpuTransferHelper.CopyToDevice(sinks);
            gates = GpuTransferHelper.CopyToDevice(gate);
            _kernels.LaunchRelativePrefill(destination, q, keys, rel, table, sink, gates, rows, positions - rows, heads,
                kvHeads, (int)bias.Shape[0], window, scratch, columns, batch, _stream.Handle);
            GpuTransferHelper.CacheActivation(output, destination, bytes);
            destination = 0;
            return true;
        }
        catch (OutOfVramException)
        {
            return false;
        }
        finally
        {
            GpuTransferHelper.FreeDistinctInputs([q, keys, rel, table, sink, gates, scratch, destination]);
        }
    }
}
