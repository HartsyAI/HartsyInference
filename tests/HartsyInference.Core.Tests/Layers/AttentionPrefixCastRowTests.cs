using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Attention;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Layers.Attention;
using HartsyInference.Core.Tensors;
using Xunit;

namespace HartsyInference.Core.Tests.Layers;

/// <summary>The storage choice and the in-place read without a GPU: a CPU backend dressed with a token-major row shaped like CUDA's cuDNN cast
/// row (F32 operands cast to F16 with saturation, half operands read through any view). The row runs on the CPU's host reference, which reads
/// views, so the test sees which call the layer made and that its output is the joined history's.</summary>
public sealed class AttentionPrefixCastRowTests
{
    [Fact]
    public void ABackendWhoseRowCastsF32ToF16AndReadsTheViewStoresF16()
    {
        using CastRowBackend rig = new(CastRowBackend.Row.Cast);
        Assert.Equal(DType.F16, PrefixRig.Layer(2, 8).KvReadDType(rig.Backend, DType.F32, queryTokens: 3, maxKeyTokens: 33));
    }

    [Fact]
    public void ARowThatComputesInF32KeepsF32()
    {
        using CastRowBackend rig = new(CastRowBackend.Row.F32);
        Assert.Equal(DType.F32, PrefixRig.Layer(2, 8).KvReadDType(rig.Backend, DType.F32, queryTokens: 3, maxKeyTokens: 33));
    }

    /// <summary>The cast row takes the F32 call but not the half call over a view: storing F16 would send the cache to another row, so the
    /// cache keeps F32.</summary>
    [Fact]
    public void ACastRowThatDoesNotReadTheViewKeepsF32()
    {
        using CastRowBackend rig = new(CastRowBackend.Row.CastWithoutViews);
        Assert.Equal(DType.F32, PrefixRig.Layer(2, 8).KvReadDType(rig.Backend, DType.F32, queryTokens: 3, maxKeyTokens: 33));
    }

    /// <summary>The cast row admits the shortest prefix but not the longest (a size limit): the choice covers every length, so F32.</summary>
    [Fact]
    public void ACastRowThatRefusesTheLongestPrefixKeepsF32()
    {
        using CastRowBackend rig = new(CastRowBackend.Row.Cast) { MaxKeys = 20 };
        Assert.Equal(DType.F32, PrefixRig.Layer(2, 8).KvReadDType(rig.Backend, DType.F32, queryTokens: 3, maxKeyTokens: 33));
        Assert.Equal(DType.F16, PrefixRig.Layer(2, 8).KvReadDType(rig.Backend, DType.F32, queryTokens: 3, maxKeyTokens: 20));
    }

    /// <summary>F16 buffers are read in place: one attention call, its keys and values the leading rows of the buffers themselves, Q and the
    /// output in F16, and the output equal to the joined history's after the same rounding.</summary>
    [Fact]
    public void AnF16PrefixIsReadInPlaceByTheCastRow()
    {
        using CastRowBackend rig = new(CastRowBackend.Row.Cast);
        PrefixRig prefix = new(heads: 2, headDim: 8, queryRows: 3, historyRows: 5, maxRows: 11, seed: 9);
        float[] expected = prefix.Joined(rig.Cpu, DType.F16);
        rig.Calls.Clear();

        float[] got = prefix.Prefixed(rig.Backend, DType.F16);

        AttentionCall call = Assert.Single(rig.Calls);
        Assert.False(call.Key.IsPlain);
        Assert.Equal(8, call.Key.Tokens);
        Assert.Equal(11, call.Key.Storage.Shape[0]);
        Assert.Equal(DType.F16, call.Key.DType);
        Assert.Equal(DType.F16, call.Query.DType);
        Assert.Equal(DType.F16, call.Output.DType);
        // Q and the output round through F16 here, as the cast row does; the joined run keeps them F32.
        AssertClose(expected, got, 2e-3);
    }

    /// <summary>A row that refuses the view sends the call to the copy, which attends over plain F32 rows.</summary>
    [Fact]
    public void AnF16PrefixTheRowsRefuseIsCopiedAndWidened()
    {
        using CastRowBackend rig = new(CastRowBackend.Row.CastWithoutViews);
        PrefixRig prefix = new(heads: 2, headDim: 8, queryRows: 3, historyRows: 5, maxRows: 11, seed: 10);
        float[] expected = prefix.Joined(rig.Cpu, DType.F16);
        rig.Calls.Clear();

        float[] got = prefix.Prefixed(rig.Backend, DType.F16);

        AttentionCall call = Assert.Single(rig.Calls);
        Assert.True(call.Key.IsPlain);
        Assert.Equal(8, call.Key.Tokens);
        Assert.Equal(DType.F32, call.Key.DType);
        // The same F32 values through the host reference instead of the CPU's head-major kernel.
        AssertClose(expected, got, 1e-5);
    }

    private static void AssertClose(float[] expected, float[] actual, double relative)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = 0, scale = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            error += (double)(expected[i] - actual[i]) * (expected[i] - actual[i]);
            scale += (double)expected[i] * expected[i];
        }
        Assert.True(Math.Sqrt(error / scale) < relative, $"relative RMS {Math.Sqrt(error / scale):E2} over {relative:E0}");
    }
}

/// <summary>A CPU backend that serves token-major attention through one row of a chosen kind, records each call it runs and plans with that
/// row. Every other member forwards to the CPU backend.</summary>
internal sealed class CastRowBackend : IDisposable
{
    public enum Row
    {
        /// <summary>CUDA's M.2: F32 cast to F16 with saturation (whole tensors only), half operands through any view.</summary>
        Cast,

        /// <summary>The same cast row, reading whole tensors only.</summary>
        CastWithoutViews,

        /// <summary>A row that computes F32 operands in F32.</summary>
        F32,
    }

    public CastRowBackend(Row row)
    {
        RowKind = row;
        Backend = DispatchProxy.Create<IBackend, Proxy>();
        ((Proxy)(object)Backend).Owner = this;
        AttentionKernelCapability capability = new()
        {
            Id = "test.tokenmajor", Entry = AttentionRoute.TokenMajor,
            QueryTypes = AttentionDTypes.F32 | AttentionDTypes.F16, KvTypes = AttentionDTypes.F32 | AttentionDTypes.F16,
            Layouts = AttentionLayouts.TokenMajor, StridedViews = row == Row.Cast,
            Lowering = row == Row.F32 ? AttentionLowering.None : AttentionLowering.Cast, Saturates = row != Row.F32,
        };
        Rows = [new DelegateAttentionRow(capability, null, Admits, Run)];
    }

    public CpuBackend Cpu { get; } = new();

    public IBackend Backend { get; }

    public Row RowKind { get; }

    /// <summary>The most keys the row admits.</summary>
    public int MaxKeys { get; init; } = int.MaxValue;

    public List<AttentionCall> Calls { get; } = [];

    private IReadOnlyList<AttentionKernelRow> Rows { get; }

    // F32 operands are cast whole, as cuDNN's F32 path requires; half operands are read in place.
    private bool Admits(in AttentionCall c) => c.KeyTokens <= MaxKeys
        && (c.Query.DType == DType.F16 || (c.Query.IsPlain && c.Key.IsPlain && c.Value.IsPlain && c.Output.IsPlain));

    private bool Run(in AttentionCall c)
    {
        Calls.Add(c);
        Cpu.Attention(in c);
        return true;
    }

    public void Dispose() => Cpu.Dispose();

    public class Proxy : DispatchProxy
    {
        internal CastRowBackend? Owner { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            CastRowBackend owner = Owner!;
            switch (targetMethod!.Name)
            {
                case "get_SupportsTokenMajorAttention":
                    return true;
                case nameof(IBackend.PlanAttention):
                    return AttentionPlanner.Plan(owner.Rows, (AttentionCall)args![0]!);
                case nameof(IBackend.Attention):
                    AttentionPlanner.Run(owner.Rows, (AttentionCall)args![0]!);
                    return null;
                default:
                    try
                    {
                        return targetMethod.Invoke(owner.Cpu, args);
                    }
                    catch (TargetInvocationException e) when (e.InnerException is not null)
                    {
                        System.Runtime.ExceptionServices.ExceptionDispatchInfo.Throw(e.InnerException);
                        throw;
                    }
            }
        }
    }
}
