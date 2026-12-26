using System.Runtime.InteropServices;
using System.Security.Cryptography;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Host;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.Tests.Shared;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests;

/// <summary>Pins the three linear helpers <c>CudaBackend</c> shares since #1801 (<c>RunInt8GemmDequant</c>, <c>LaunchDp4aGemv</c>,
/// <c>LinearOnHostDequant</c>) on small synthetic weights: every route is checked to have run, to repeat bit for bit, and (where a route has a
/// twin) to match it bit for bit. Each output's SHA-256 prefix is logged as a <c>HASH</c> line; no hash is asserted, so on its own the test
/// shows only that every route ran, repeats bit for bit, and that the dp4a sidecar equals the own-quantize GEMV.</summary>
/// <remarks>To check a change to these helpers, run this class at the change and at its parent commit on the same card, driver and cuBLAS
/// (a diff across cards or drivers means nothing), then diff the sorted <c>HASH</c> lines:
/// <c>dotnet test tests/HartsyInference.LLM.Tests/HartsyInference.LLM.Tests.csproj --filter FullyQualifiedName~CudaBackendSharedHelperHashTests --logger "console;verbosity=detailed"</c>.
/// A changed <c>HASH</c> line means the change moved the numerics of the route that line names; find that route and decide whether
/// the move was intended. On a card without the W8A8 kernels or the cuBLASLt int8 GEMM (pre-Turing), the W8A8 case fails with "did not run"
/// rather than skipping, deliberately: a pin test must not pass without running its route.</remarks>
// The operand capture hook is shared by every CUDA backend in this test process.
[Collection(GlobalKnobStore.Name)]
[Trait("Category", "GpuIntegration")]
public sealed class CudaBackendSharedHelperHashTests(ITestOutputHelper output)
{
    private const int Rows = 64;

    /// <summary>A marked NVFP4 layer keeps its dense GEMM when only host dequantization can serve its scale layout.</summary>
    [CudaDeviceFact]
    public void FullPrecisionMatMul_Nvfp4HostDequantBypassesDynamicW8A8()
    {
        const int m = 64, k = 128, blocks = k / Nvfp4ResidentCodec.GroupSize;
        using Tensor packed = new(new TensorShape(Rows, k), DType.F4E2M1);
        // Host lookups fit in 127 rows, but the device unpack requires a full 128-row scale tile.
        using Tensor scale = new(new TensorShape(127, blocks), DType.F8E4M3);
        Assert.True(Nvfp4ResidentCodec.SwizzledScaleIndex(Rows - 1, blocks - 1, blocks) < scale.ElementCount);
        using Tensor global = new(new TensorShape(1), DType.F32);
        global.AsSpan<float>()[0] = 0.5f;
        Random random = new(44);
        random.NextBytes(packed.AsSpan<byte>());
        Span<byte> scaleBytes = scale.AsSpan<byte>();
        for (int i = 0; i < scaleBytes.Length; i++)
            scaleBytes[i] = (byte)random.Next(0x28, 0x40);
        QuantWeightInfo unmarked = new() { Format = "nvfp4", BlockScale = scale, GlobalScale = global };
        packed.QuantInfo = unmarked with { FullPrecisionMatMul = true };
        using Tensor dense = Nvfp4ResidentCodec.DequantToBf16(packed, scale, global);
        using Tensor input = RandomF32(new TensorShape(m, k), 42);
        using Tensor bias = RandomF32(new TensorShape(Rows), 43);
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.HighPrecisionGemm = false;

        (float[] Values, DType? Capture, long HostCalls) Project(Tensor weight)
        {
            long before = backend.HostDequantCount;
            (float[] values, DType? capture) = RunWithCapture(backend, input, weight, bias, m);
            return (values, capture, backend.HostDequantCount - before);
        }

        backend.EnableW8A8 = false;
        (float[] reference, DType? referenceCapture, long referenceHost) = Project(dense);
        (float[] packedOff, DType? offCapture, long offHost) = Project(packed);
        backend.EnableW8A8 = true;
        (float[] packedOn, DType? onCapture, long onHost) = Project(packed);
        packed.QuantInfo = unmarked;
        (float[] ordinary, DType? ordinaryCapture, long ordinaryHost) = Project(packed);

        bool packedMatches = SameBytes(packedOff, packedOn);
        output.WriteLine($"NVFP4 host calls (marked off/on, unmarked on): {offHost}/{onHost}/{ordinaryHost}; " +
            $"dynamic dtypes (marked/unmarked): {onCapture?.Name ?? "none"}/{ordinaryCapture?.Name ?? "none"}; " +
            $"marked output matches: {packedMatches}.");
        Assert.Equal(0L, referenceHost);
        Assert.Equal(1L, offHost);
        Assert.Equal(1L, onHost);
        Assert.Equal(1L, ordinaryHost);
        Assert.Null(referenceCapture);
        Assert.Null(offCapture);
        Assert.True(SameBytes(reference, packedOff), "The packed reference differs from its dense BF16 equivalent.");
        Assert.True(ordinaryCapture == DType.BF16, "The unmarked host fallback did not enter dynamic W8A8.");
        Assert.False(SameBytes(packedOff, ordinary), "The unmarked W8A8 control reproduced the dense reference bytes.");
        Assert.Null(onCapture);
        Assert.True(packedMatches, "The marked NVFP4 result differs from its W8A8-off reference.");
    }

    /// <summary>A rotated checkpoint weight's dense GEMM requirement survives the host dequantization fallback.</summary>
    [CudaDeviceFact]
    public void FullPrecisionMatMul_HostDequantBypassesDynamicW8A8()
    {
        const int m = 64, n = 128, k = 256, group = 256;
        using Tensor packed = Int8Weight(n, k, 31, out Tensor scale);
        using Tensor rowScale = scale;
        packed.QuantInfo = packed.QuantInfo! with { ConvRotGroupSize = group, FullPrecisionMatMul = true };
        using Tensor dense = Int8ConvRotCodec.DequantToBf16(packed, rowScale, group);
        using Tensor input = RandomF32(new TensorShape(m, k), 32);
        using Tensor bias = RandomF32(new TensorShape(n), 33);
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.HighPrecisionGemm = false;
        backend.PreloadWeights([packed]);

        (float[] Values, DType? CapturedWeight) Project(Tensor weight)
            => RunWithCapture(backend, input, weight, bias, m);

        backend.EnableW8A8 = false;
        (float[] denseReference, DType? referenceCapture) = Project(dense);
        long before = backend.HostDequantCount;
        (float[] packedReference, DType? packedReferenceCapture) = Project(packed);
        long afterReference = backend.HostDequantCount;
        backend.EnableW8A8 = true;
        (float[] packedEnabled, DType? packedCapture) = Project(packed);
        long afterPacked = backend.HostDequantCount;
        (float[] denseEnabled, DType? denseCapture) = Project(dense);

        bool packedMatches = SameBytes(packedReference, packedEnabled);
        output.WriteLine($"Host unpack calls (off/on): {afterReference - before}/{afterPacked - afterReference}; " +
            $"dynamic weight dtype (marked/unmarked): {packedCapture?.Name ?? "none"}/{denseCapture?.Name ?? "none"}; " +
            $"packed bytes match: {packedMatches}.");
        Assert.Equal(1L, afterReference - before);
        Assert.Equal(1L, afterPacked - afterReference);
        Assert.Equal(afterPacked, backend.HostDequantCount);
        Assert.Null(referenceCapture);
        Assert.Null(packedReferenceCapture);
        Assert.True(SameBytes(denseReference, packedReference), "The packed reference differs from its dense BF16 equivalent.");
        Assert.True(denseCapture == DType.BF16, "The unmarked dense BF16 control did not enter dynamic W8A8.");
        Assert.False(SameBytes(denseReference, denseEnabled), "The lossy BF16 control reproduced the dense reference bytes.");
        Assert.Null(packedCapture);
        Assert.True(packedMatches, "The marked packed result differs from its W8A8-off reference.");
    }

    /// <summary>A weight's FP32 requirement holds before and after the same weight is cached as INT8.</summary>
    [CudaDeviceFact]
    public void ForceF32Gemm_BypassesW8A8BeforeAndAfterCachePopulation()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.HighPrecisionGemm = false;
        const int m = 64, k = 128;
        using Tensor input = RandomF32(new TensorShape(m, k), 17);
        using Tensor weight = RandomF32(new TensorShape(Rows, k), 18, 0.05f);

        (float[] Values, bool UsedInt8) Project(bool forceF32)
        {
            weight.ForceF32Gemm = forceF32;
            (float[] values, DType? captured) = RunWithCapture(backend, input, weight, null, m);
            return (values, captured is not null);
        }

        backend.EnableW8A8 = false;
        (float[] reference, bool referenceInt8) = Project(forceF32: true);
        backend.EnableW8A8 = true;
        (float[] cold, bool coldInt8) = Project(forceF32: true);
        (float[] quantized, bool unflaggedInt8) = Project(forceF32: false);
        (float[] warm, bool warmInt8) = Project(forceF32: true);
        (float[] repeated, bool repeatedInt8) = Project(forceF32: false);

        bool coldMatches = SameBytes(reference, cold), warmMatches = SameBytes(reference, warm);
        output.WriteLine($"INT8 observed in reference/cold flagged/unflagged/warm flagged/repeated unflagged: " +
            $"{referenceInt8}/{coldInt8}/{unflaggedInt8}/{warmInt8}/{repeatedInt8}; dense matches: {coldMatches}/{warmMatches}.");
        Assert.False(referenceInt8, "The dense reference entered dynamic W8A8.");
        Assert.True(unflaggedInt8 && repeatedInt8, "The unflagged controls did not populate and use the W8A8 route.");
        Assert.False(SameBytes(reference, quantized), "The lossy control reproduced the FP32 reference bytes.");
        Assert.True(SameBytes(quantized, repeated), "The cached dynamic route did not repeat byte for byte.");
        Assert.False(coldInt8 || warmInt8, "The flagged weight entered dynamic W8A8.");
        Assert.True(coldMatches && warmMatches, "A flagged output differs from the dense FP32 reference.");
    }

    [CudaDeviceFact]
    public void FloatingInputProjection_WithBiasMatchesOrdinaryGemmAndPreservesW8A8()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.HighPrecisionGemm = false;
        const int m = 64, k = 128;
        using Tensor input = RandomF32(new TensorShape(m, k), 17);
        using Tensor weight = RandomF32(new TensorShape(Rows, k), 18, 0.05f);
        using Tensor bf16 = weight.CastTo(DType.BF16);
        using Tensor bias = RandomF32(new TensorShape(Rows), 19, 0.1f);

        foreach (Tensor dense in new[] { weight, bf16 })
        {
            backend.EnableW8A8 = false;
            (float[] reference, DType? baseline) = RunWithCapture(backend, input, dense, bias, m);
            backend.EnableW8A8 = true;
            (float[] cold, DType? coldCapture) = RunWithCapture(backend, input, dense, bias, m, preserveF32Input: true);
            (float[] quantized, DType? admitted) = RunWithCapture(backend, input, dense, bias, m);
            (float[] warm, DType? warmCapture) = RunWithCapture(backend, input, dense, bias, m, preserveF32Input: true);

            Assert.Null(baseline);
            Assert.Null(coldCapture);
            Assert.Equal(dense.DType, admitted);
            Assert.Null(warmCapture);
            Assert.True(SameBytes(reference, cold) && SameBytes(reference, warm));
            Assert.False(SameBytes(reference, quantized));
            using (F32ProjectionScope.PreserveFloatingInputs(backend))
            {
                (float[] scoped, DType? scopedCapture) = RunWithCapture(backend, input, dense, bias, m);
                Assert.Null(scopedCapture);
                Assert.True(SameBytes(reference, scoped));
            }
            using (F32ProjectionScope.PreserveDenseF32(backend))
            {
                (float[] scoped, DType? scopedCapture) = RunWithCapture(backend, input, dense, bias, m);
                if (dense.DType == DType.F32)
                {
                    Assert.Null(scopedCapture);
                    Assert.True(SameBytes(reference, scoped));
                }
                else
                {
                    Assert.Equal(dense.DType, scopedCapture);
                    Assert.True(SameBytes(quantized, scoped));
                }
            }
            (float[] resumed, DType? resumedCapture) = RunWithCapture(backend, input, dense, bias, m);
            Assert.Equal(dense.DType, resumedCapture);
            Assert.True(SameBytes(quantized, resumed));
            Assert.True(backend.EnableW8A8);
            output.WriteLine($"{dense.DType.Name} biased Linear admitted W8A8. Protected cold and cached results matched floating bytes.");
        }
    }

    /// <summary>A declined Ernie-size plain INT8 descriptor falls through before quantizing dense operands.</summary>
    [CudaDeviceFact]
    public void W8A8_UnsupportedDescriptorUsesDefaultDenseProjection()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        const int m = 37, n = 96, k = 24;
        backend.Context.EnsureCurrent();
        using (Int8GemmExecutor executor = new())
        {
            if (!executor.IsSupported)
            {
                output.WriteLine("SKIPPED: no cuBLASLt handle for the W8A8 fallback fixture.");
                return;
            }
            using Int8GemmExecutor.PreparedMatmul plan = executor.TryPrepare(m, n, k);
            // This shape is refused on the job 128 configuration; newer cuBLASLt versions may admit it.
            if (plan.IsSupported)
            {
                output.WriteLine($"SKIPPED: cuBLASLt admits the {m}x{n}x{k} fallback fixture on " +
                    $"{backend.Context.DeviceName} (driver API {backend.Context.QueryDriverVersion()}).");
                return;
            }
        }

        using Tensor input = RandomF32(new TensorShape(m, k), 81);
        using Tensor weight = RandomF32(new TensorShape(n, k), 82, 0.05f);
        backend.EnableW8A8 = false;
        float[] reference = RunLinear(backend, input, weight, null, m);
        backend.EnableW8A8 = true;
        bool captured = false;
        CudaBackend.CaptureW8A8Operands = (_, _, _, _, _, _) => captured = true;
        float[] fallback;
        try
        {
            fallback = RunLinear(backend, input, weight, null, m);
        }
        finally
        {
            CudaBackend.CaptureW8A8Operands = null;
        }

        Assert.False(captured, "The declined W8A8 projection entered operand quantization.");
        Assert.True(SameBytes(reference, fallback),
            "The fallback projection must reproduce the default dense output bytes.");
        output.WriteLine($"EXERCISED: cuBLASLt declined {m}x{n}x{k} and dense output matched the default.");
    }

    /// <summary>High precision protects a dense F32 projection even with a warm INT8 cache. F16 keeps its usual route.</summary>
    [CudaDeviceFact]
    public void HighPrecisionGemm_ProtectsF32AndKeepsF16W8A8()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        const int m = 64, k = 128;
        using Tensor input = RandomF32(new TensorShape(m, k), 17);
        using Tensor weight = RandomF32(new TensorShape(Rows, k), 18, 0.05f);
        using Tensor halfInput = input.CastTo(DType.F16);
        using Tensor halfWeight = weight.CastTo(DType.F16);

        float[] Project(Tensor x, Tensor w, bool highPrecision, bool expectInt8)
        {
            backend.HighPrecisionGemm = highPrecision;
            (float[] values, DType? captured) = RunWithCapture(backend, x, w, null, m);
            if (expectInt8)
                Assert.Equal(w.DType, captured);
            else
                Assert.Null(captured);
            return values;
        }

        backend.EnableW8A8 = false;
        float[] reference = Project(input, weight, true, false);
        float[] halfReference = Project(halfInput, halfWeight, true, false);
        backend.EnableW8A8 = true;
        Assert.Equal(reference, Project(input, weight, true, false));
        float[] quantized = Project(input, weight, false, true);
        Assert.False(reference.AsSpan().SequenceEqual(quantized));
        Assert.Equal(reference, Project(input, weight, true, false));
        Assert.Equal(quantized, Project(input, weight, false, true));
        float[] halfQuantized = Project(halfInput, halfWeight, false, true);
        Assert.False(halfReference.AsSpan().SequenceEqual(halfQuantized));
        Assert.Equal(halfQuantized, Project(halfInput, halfWeight, true, true));
    }

    /// <summary>Scoped dense F32 products bypass W8A8 both before and after the same weight has an int8 cache entry.</summary>
    [CudaDeviceFact]
    public void F32Projection_BypassesW8A8AndRestoresIt()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        const int k = 128, m = 64;
        using Tensor input = RandomF32(new TensorShape(m, k), 17);
        using Tensor weight = RandomF32(new TensorShape(Rows, k), 18, 0.05f);
        float[] Project() => RunLinear(backend, input, weight, null, m);

        backend.EnableW8A8 = false;
        backend.HighPrecisionGemm = true;
        float[] reference = Project();
        backend.HighPrecisionGemm = false;
        backend.EnableW8A8 = true;
        using (new F32ProjectionScope(backend))
        {
            Assert.Equal(reference, Project());
        }

        bool captured = false;
        CudaBackend.CaptureW8A8Operands = (_, _, _, _, _, _) => captured = true;
        float[] quantized;
        try
        {
            quantized = Project();
        }
        finally
        {
            CudaBackend.CaptureW8A8Operands = null;
        }
        Assert.True(captured, "The unscoped W8A8 branch did not run.");
        Assert.False(reference.AsSpan().SequenceEqual(quantized));
        using (new F32ProjectionScope(backend))
        {
            Assert.Equal(reference, Project());
        }
        Assert.Equal(quantized, Project());
    }

    /// <summary>The W8A8 branch of <c>LinearCore</c> (a 16-bit weight, m &gt;= 32, <c>EnableW8A8</c>): without a bias, with an F32 bias, and
    /// with an F16 bias (the transient cast). Then the resident int8 chain, whose GEMM+dequant is the same helper, with and without bias.</summary>
    [CudaDeviceFact]
    public void Int8GemmDequant_W8A8AndResidentInt8_RunAndRepeat()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.EnableW8A8 = true;
        const int k = 128, m = 64;
        using Tensor input = RandomF32(new TensorShape(m, k), 11);
        using Tensor weight = ToDType(RandomF32(new TensorShape(Rows, k), 12, 0.05f), DType.F16);
        using Tensor biasF32 = RandomF32(new TensorShape(Rows), 13);
        using Tensor biasF16 = ToDType(RandomF32(new TensorShape(Rows), 13), DType.F16);
        foreach ((string name, Tensor? bias) in new[] { ("w8a8-nobias", (Tensor?)null), ("w8a8-biasF32", biasF32), ("w8a8-biasF16", biasF16) })
        {
            float[] first = Repeat(name, () =>
            {
                bool captured = false;
                CudaBackend.CaptureW8A8Operands = (_, _, _, _, _, _) => captured = true;
                float[] values = RunLinear(backend, input, weight, bias, m);
                CudaBackend.CaptureW8A8Operands = null;
                Assert.True(captured, $"{name}: the W8A8 branch did not run");
                return values;
            });
            Log(name, first);
        }
        backend.EnableW8A8 = false;

        // The resident chain's other two GEMM routes must not run: no N tiling (vram.int8NChunk pinned to 0, which disables it), and
        // no fused mma kernel (FusedInt8MmaCount unchanged; it takes only F16 outputs, and these are F32).
        using IDisposable knobs = KnobProfileScope.Push(KnobProfile.Create("helper-hash").With(EngineKnobs.Int8NChunk, (int?)0));
        using Tensor int8 = Int8Weight(Rows, k, 14, out Tensor rowScale);
        using Tensor scale = rowScale;
        using Tensor residentInput = RandomF32(new TensorShape(16, k), 15);
        long before = backend.HostDequantCount;
        long fusedBefore = backend.FusedInt8MmaCount;
        foreach ((string name, Tensor? bias) in new[] { ("int8-resident-nobias", (Tensor?)null), ("int8-resident-biasF32", biasF32) })
            Log(name, Repeat(name, () => RunLinear(backend, residentInput, int8, bias, 16)));
        Assert.Equal(before, backend.HostDequantCount);
        Assert.Equal(fusedBefore, backend.FusedInt8MmaCount);
    }

    /// <summary>The dp4a decode GEMV for every dtype it admits: m = 1 fed by an <c>RmsNormEmitQ8</c> sidecar (the producer's Q8_1 bytes),
    /// m = 1 quantized by the GEMV's own pass from the same values, and m = 4. The sidecar and the own-quantize outputs must be identical.</summary>
    [CudaDeviceFact]
    public void Dp4aGemv_SidecarAndQuantizePaths_MatchAndRepeat()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.EnableDp4aGemv = true;
        const int k = 256;
        using Tensor normWeight = RandomF32(new TensorShape(k), 21, 0.5f, 1f);
        using Tensor bias = RandomF32(new TensorShape(Rows), 22);
        using Tensor batch = RandomF32(new TensorShape(4, k), 23);
        int seed = 30;
        foreach (DType dtype in new[] { DType.Q4_K, DType.Q5_K, DType.Q6_K, DType.Q2_K, DType.Q3_K, DType.Q4_0, DType.Q5_0, DType.Q8_0 })
        {
            using Tensor weight = QuantWeight(dtype, Rows, k, seed++);
            foreach ((string suffix, Tensor? b) in new[] { ("bias", bias), ("nobias", (Tensor?)null) })
            {
                string name = $"dp4a-{dtype.Name}-{suffix}";
                float[] sidecar = Repeat($"{name}-sidecar", () =>
                {
                    using Tensor x = RandomF32(new TensorShape(1, k), 24);
                    using Tensor normed = new(new TensorShape(1, k), DType.F32);
                    backend.RmsNormEmitQ8(normed, x, normWeight, 1e-6f);
                    Assert.True(GpuTransferHelper.TryGetSidecar(normed, k, out _, out _, out _), $"{name}: RmsNormEmitQ8 left no sidecar");
                    return RunLinear(backend, normed, weight, b, 1);
                });
                // The same activation as plain host values: no sidecar, so the GEMV quantizes it itself.
                float[] normedHost;
                using (Tensor x = RandomF32(new TensorShape(1, k), 24))
                using (Tensor normed = new(new TensorShape(1, k), DType.F32))
                {
                    backend.RmsNormEmitQ8(normed, x, normWeight, 1e-6f);
                    normedHost = normed.AsReadOnlySpan<float>().ToArray();
                }
                using Tensor plain = FromValues(new TensorShape(1, k), normedHost);
                float[] quantized = Repeat($"{name}-quantize", () =>
                {
                    Assert.False(GpuTransferHelper.TryGetSidecar(plain, k, out _, out _, out _), $"{name}: the plain input has a sidecar");
                    return RunLinear(backend, plain, weight, b, 1);
                });
                Assert.True(sidecar.AsSpan().SequenceEqual(quantized), $"{name}: the sidecar GEMV differs from the own-quantize GEMV");
                Log($"{name}-m1", sidecar);
                Log($"{name}-m4", Repeat($"{name}-m4", () => RunLinear(backend, batch, weight, b, 4)));
            }
        }
    }

    /// <summary>The host-dequant fallback for block-scaled weights: an nvfp4 weight (dense twin none, F16 and F32) and an mxfp8 weight whose
    /// scale tensor is not padded to 128 rows, so the resident unpack refuses it and <c>LinearOnHostDequant</c> runs on the host copy.</summary>
    [CudaDeviceFact]
    public void HostDequant_Nvfp4AndMxfp8Fallbacks_RunAndRepeat()
    {
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.EnableW8A8 = false;
        const int m = 16;
        using Tensor input64 = RandomF32(new TensorShape(m, 64), 41);
        using Tensor input128 = RandomF32(new TensorShape(m, 128), 42);
        using Tensor bias = RandomF32(new TensorShape(Rows), 43);
        foreach (DType? dense in new DType?[] { null, DType.F16, DType.F32 })
        {
            using Tensor weight = Nvfp4Weight(Rows, 64, 44, dense, out Tensor blockScale, out Tensor globalScale);
            using Tensor bs = blockScale;
            using Tensor gs = globalScale;
            string name = $"nvfp4-dense{dense?.Name ?? "None"}";
            Log(name, RunFallback(backend, name, input64, weight, bias, m));
        }
        using (Tensor weight = Mxfp8Weight(Rows, 128, 45, out Tensor blockScale))
        using (blockScale)
        {
            Log("mxfp8", RunFallback(backend, "mxfp8", input128, weight, bias, m));
            Log("mxfp8-nobias", RunFallback(backend, "mxfp8-nobias", input128, weight, null, m));
        }
        // The int8 call site: a BF16 activation sends a resident int8 weight to the host dequant.
        using Tensor int8 = Int8Weight(Rows, 128, 46, out Tensor rowScale);
        using Tensor scale = rowScale;
        using Tensor inputBf16 = ToDType(RandomF32(new TensorShape(m, 128), 47), DType.BF16);
        using Tensor biasBf16 = ToDType(RandomF32(new TensorShape(Rows), 48), DType.BF16);
        long before = backend.HostDequantCount;
        float[] int8Values = Repeat("int8-hostdequant-bf16", () =>
        {
            using Tensor result = new(new TensorShape(m, Rows), DType.BF16);
            backend.Linear(result, inputBf16, int8, biasBf16);
            using Tensor wide = result.CastTo(DType.F32);
            return wide.AsReadOnlySpan<float>().ToArray();
        });
        Assert.Equal(before + 2, backend.HostDequantCount);
        Log("int8-hostdequant-bf16", int8Values);
    }

    [CudaDeviceFact]
    public void ActiveAdjunctKeepsF32InputThroughHostUnpack()
    {
        const int k = 128, blocks = k / Nvfp4ResidentCodec.GroupSize;
        using Tensor packed = new(new TensorShape(Rows, k), DType.F4E2M1);
        // The scale grid addresses all logical rows but lacks the final row of the device tile.
        using Tensor scale = new(new TensorShape(127, blocks), DType.F8E4M3);
        using Tensor global = new(new TensorShape(1), DType.F32);
        global.AsSpan<float>()[0] = 0.5f;
        Random random = new(115);
        random.NextBytes(packed.AsSpan<byte>());
        scale.AsSpan<byte>().Fill(0x30);
        packed.QuantInfo = new QuantWeightInfo { Format = "nvfp4", BlockScale = scale, GlobalScale = global };
        using Tensor input = RandomF32(new TensorShape(Rows, k), 116);
        using Tensor delta = RandomF32(new TensorShape(Rows, k), 117, scale: 0.05f);
        using Tensor carried = packed.WithLowRankAdjunct(new LowRankAdjunct
        {
            Terms = [new LowRankAdjunctTerm { Down = delta, Scale = 1f }],
        });
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.HighPrecisionGemm = false;
        backend.EnableW8A8 = false;
        float[] reference = RunLinear(backend, input, carried, null, Rows);
        backend.EnableW8A8 = true;
        long before = backend.HostDequantCount;
        (float[] active, DType? captured) = RunWithCapture(backend, input, carried, null, Rows);
        Assert.Equal(1L, backend.HostDequantCount - before);
        Assert.Null(captured);
        Assert.True(SameBytes(reference, active));
        Assert.Equal(DType.BF16, RunWithCapture(backend, input, packed, null, Rows).CapturedWeight);
    }

    [CudaDeviceFact]
    public void ActiveAdjunctKeepsF32InputAndReleasesTheOrdinaryRoute()
    {
        const int k = 128, n = 128, rank = 32;
        using CudaBackend backend = GpuDevices.OpenCuda();
        backend.HighPrecisionGemm = false;
        using Tensor input = RandomF32(new TensorShape(Rows, k), 101);
        using Tensor weight = RandomF32(new TensorShape(n, k), 102, scale: 0.05f);
        using Tensor down = RandomF32(new TensorShape(rank, k), 103, scale: 0.1f);
        using Tensor up = RandomF32(new TensorShape(n, rank), 104, scale: 0.1f);
        AdjunctGate gate = new();
        using Tensor carried = weight.WithLowRankAdjunct(new LowRankAdjunct
        {
            Terms = [new LowRankAdjunctTerm { Down = down, Up = up, Scale = 1f, Gate = gate }],
        });

        backend.EnableW8A8 = true;
        (float[] before, DType? initial) = RunWithCapture(backend, input, carried, null, Rows);
        Assert.Equal(DType.F32, initial);
        using (gate.Enable(1f))
        {
            backend.EnableW8A8 = false;
            float[] reference = RunLinear(backend, input, carried, null, Rows);
            backend.EnableW8A8 = true;
            (float[] active, DType? captured) = RunWithCapture(backend, input, carried, null, Rows);
            Assert.Null(captured);
            Assert.True(SameBytes(reference, active));
            Assert.False(SameBytes(before, active));
        }
        (float[] after, DType? resumed) = RunWithCapture(backend, input, carried, null, Rows);
        Assert.Equal(DType.F32, resumed);
        Assert.True(SameBytes(before, after));
    }

    [CudaDeviceFact]
    public void HcGatedManyRowsKeepsF32Input()
        => AssertHcReadKeepsF32Input(composed: false);

    [CudaDeviceFact]
    public void HcGatedComposedReadKeepsF32Input()
        => AssertHcReadKeepsF32Input(composed: true);

    private void AssertHcReadKeepsF32Input(bool composed)
    {
        const int groups = 4, dim = 32, width = groups * dim, rank = 128;
        using CudaBackend backend = GpuDevices.OpenCuda();
        using Tensor input = RandomF32(new TensorShape(Rows, groups, dim), 91);
        using Tensor norm = RandomF32(new TensorShape(width), 92, scale: 0.05f, offset: 1f);
        using Tensor down = RandomF32(new TensorShape(rank, width), 93, scale: 0.02f);
        using Tensor up = RandomF32(new TensorShape(width, rank), 94, scale: 0.05f);
        using Tensor injectWeight = RandomF32(new TensorShape(groups, width), 95, scale: 0.02f);
        using Tensor mixed = new(new TensorShape(Rows, dim), DType.F32);
        using Tensor inject = new(new TensorShape(Rows, groups), DType.F32);
        if (!composed)
        {
            Assert.False(backend.HcGatedReadIsFused(Rows, groups, dim, rank));
            bool rowsLoaded = backend.Kernels!.HasHcGatedRowsKernels;
            output.WriteLine($"HC rows module loaded {rowsLoaded}, enabled {EngineKnobs.HcGatedRows.Value}.");
        }
        bool w8a8Enabled = backend.EnableW8A8;
        bool gatedQuantized = false;
        CudaBackend.CaptureW8A8Operands = (_, _, _, _, _, _) => gatedQuantized = true;
        try
        {
            if (composed)
                HcGatedCompose.Read(backend, mixed, inject, input, norm, down, up, injectWeight, 1e-6f);
            else
                backend.HcGatedRead(mixed, inject, input, norm, down, up, injectWeight, 1e-6f);
        }
        finally
        {
            CudaBackend.CaptureW8A8Operands = null;
        }

        DType? ordinaryWeight = RunWithCapture(backend, input, down, null, Rows).CapturedWeight;
        Assert.Equal(w8a8Enabled, backend.EnableW8A8);
        Assert.Equal(w8a8Enabled ? DType.F32 : (DType?)null, ordinaryWeight);
        Assert.False(gatedQuantized, "The gated residual read dynamically quantized a floating-point projection.");
        Assert.All(mixed.AsReadOnlySpan<float>().ToArray(), value => Assert.True(float.IsFinite(value)));
        Assert.All(inject.AsReadOnlySpan<float>().ToArray(), value => Assert.True(float.IsFinite(value)));
    }

    private float[] RunFallback(CudaBackend backend, string name, Tensor input, Tensor weight, Tensor? bias, int m)
    {
        long before = backend.HostDequantCount;
        float[] values = Repeat(name, () => RunLinear(backend, input, weight, bias, m));
        Assert.Equal(before + 2, backend.HostDequantCount);
        Assert.All(values, v => Assert.True(float.IsFinite(v), $"{name}: a non-finite output"));
        return values;
    }

    private static bool SameBytes(float[] left, float[] right)
        => MemoryMarshal.AsBytes(left.AsSpan()).SequenceEqual(MemoryMarshal.AsBytes(right.AsSpan()));

    private static (float[] Values, DType? CapturedWeight) RunWithCapture(
        CudaBackend backend, Tensor input, Tensor weight, Tensor? bias, int m, bool preserveF32Input = false)
    {
        DType? captured = null;
        CudaBackend.CaptureW8A8Operands = (_, _, _, _, _, operand) =>
        {
            if (weight.QuantInfo is null) Assert.Same(weight, operand);
            captured = operand.DType;
        };
        try
        {
            float[] values = RunLinear(backend, input, weight, bias, m, preserveF32Input);
            Assert.All(values, value => Assert.True(float.IsFinite(value)));
            return (values, captured);
        }
        finally
        {
            CudaBackend.CaptureW8A8Operands = null;
        }
    }

    private static float[] RunLinear(CudaBackend backend, Tensor input, Tensor weight, Tensor? bias, int m,
        bool preserveF32Input = false)
    {
        using Tensor result = new(new TensorShape(m, weight.Shape[0]), DType.F32);
        if (preserveF32Input)
            backend.LinearF32Input(result, input, weight, bias);
        else
            backend.Linear(result, input, weight, bias);
        return result.AsReadOnlySpan<float>().ToArray();
    }

    /// <summary>Runs a route twice and requires the same bits.</summary>
    private static float[] Repeat(string name, Func<float[]> run)
    {
        float[] first = run();
        float[] second = run();
        Assert.True(first.AsSpan().SequenceEqual(second), $"{name}: two calls differ");
        return first;
    }

    private void Log(string name, float[] values)
    {
        byte[] bytes = new byte[values.Length * sizeof(float)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        double sumSq = 0;
        foreach (float v in values) sumSq += (double)v * v;
        output.WriteLine(FormattableString.Invariant(
            $"HASH {name} {Convert.ToHexString(SHA256.HashData(bytes))[..16]} rms={Math.Sqrt(sumSq / values.Length):E4}"));
    }

    private static Tensor RandomF32(TensorShape shape, int seed, float scale = 1f, float offset = 0f)
    {
        Random rng = new(seed);
        Tensor tensor = new(shape, DType.F32);
        Span<float> span = tensor.AsSpan<float>();
        for (int i = 0; i < span.Length; i++)
            span[i] = offset + scale * (float)(rng.NextDouble() * 2 - 1);
        return tensor;
    }

    private static Tensor FromValues(TensorShape shape, float[] values)
    {
        Tensor tensor = new(shape, DType.F32);
        values.CopyTo(tensor.AsSpan<float>());
        return tensor;
    }

    private static Tensor ToDType(Tensor wide, DType dtype)
    {
        using (wide)
            return wide.CastTo(dtype);
    }

    private static Tensor Int8Weight(int rows, int columns, int seed, out Tensor scale)
    {
        Random rng = new(seed);
        Tensor weight = new(new TensorShape(rows, columns), DType.I8);
        Span<byte> levels = weight.AsSpan<byte>();
        for (int i = 0; i < levels.Length; i++)
            levels[i] = unchecked((byte)(sbyte)rng.Next(-127, 128));
        scale = new Tensor(new TensorShape(rows), DType.F32);
        Span<float> scales = scale.AsSpan<float>();
        for (int i = 0; i < scales.Length; i++)
            scales[i] = (float)(0.001 + 0.01 * rng.NextDouble());
        weight.QuantInfo = new QuantWeightInfo { Format = "int8_tensorwise", RowScale = scale };
        return weight;
    }

    /// <summary>Random GGUF blocks with every F16 scale field set to a small finite value, so no block decodes to NaN or infinity.</summary>
    internal static Tensor QuantWeight(DType dtype, int rows, int columns, int seed)
    {
        Random rng = new(seed);
        Tensor weight = new(new TensorShape(rows, columns), dtype);
        Span<byte> bytes = weight.AsSpan<byte>();
        rng.NextBytes(bytes);
        (int blockBytes, int[] halfOffsets) = dtype.Name switch
        {
            "Q4_0" => (18, new[] { 0 }),
            "Q5_0" => (22, new[] { 0 }),
            "Q8_0" => (34, new[] { 0 }),
            "Q2_K" => (84, new[] { 80, 82 }),
            "Q3_K" => (110, new[] { 108 }),
            "Q4_K" => (144, new[] { 0, 2 }),
            "Q5_K" => (176, new[] { 0, 2 }),
            "Q6_K" => (210, new[] { 208 }),
            _ => throw new ArgumentOutOfRangeException(nameof(dtype), dtype.Name),
        };
        Assert.Equal(0, bytes.Length % blockBytes);
        for (int block = 0; block < bytes.Length; block += blockBytes)
            foreach (int offset in halfOffsets)
                BitConverter.TryWriteBytes(bytes.Slice(block + offset, 2), (Half)(0.002 + 0.004 * rng.NextDouble()));
        return weight;
    }

    /// <summary>An nvfp4 weight whose scale tensor has only <paramref name="rows"/> rows (the resident layout pads to 128), so the
    /// resident unpack refuses it. At most 64 rows with at most four block columns stay inside that smaller tensor's swizzled index.</summary>
    private static Tensor Nvfp4Weight(int rows, int columns, int seed, DType? dense, out Tensor blockScale, out Tensor globalScale)
    {
        Random rng = new(seed);
        Tensor weight = new(new TensorShape(rows, columns), DType.F4E2M1);
        rng.NextBytes(weight.AsSpan<byte>());
        blockScale = new Tensor(new TensorShape(rows, 8), DType.F8E4M3);
        Span<byte> scales = blockScale.AsSpan<byte>();
        for (int i = 0; i < scales.Length; i++)
            scales[i] = (byte)rng.Next(0x28, 0x40); // E4M3 0.0625 .. 1.75: finite and positive
        globalScale = new Tensor(new TensorShape(1), DType.F32);
        globalScale.AsSpan<float>()[0] = 0.5f;
        weight.QuantInfo = new QuantWeightInfo { Format = "nvfp4", BlockScale = blockScale, GlobalScale = globalScale, DenseDType = dense };
        return weight;
    }

    /// <summary>An mxfp8 weight with the same short scale tensor as <see cref="Nvfp4Weight"/>.</summary>
    private static Tensor Mxfp8Weight(int rows, int columns, int seed, out Tensor blockScale)
    {
        Random rng = new(seed);
        Tensor weight = new(new TensorShape(rows, columns), DType.F8E4M3);
        Span<byte> bytes = weight.AsSpan<byte>();
        rng.NextBytes(bytes);
        for (int i = 0; i < bytes.Length; i++)
            if ((bytes[i] & 0x7F) == 0x7F) bytes[i] ^= 1; // no NaN
        blockScale = new Tensor(new TensorShape(rows, 8), DType.U8);
        Span<byte> scales = blockScale.AsSpan<byte>();
        for (int i = 0; i < scales.Length; i++)
            scales[i] = (byte)rng.Next(118, 126); // E8M0 2^-9 .. 2^-2
        weight.QuantInfo = new QuantWeightInfo { Format = "mxfp8", BlockScale = blockScale };
        return weight;
    }
}
