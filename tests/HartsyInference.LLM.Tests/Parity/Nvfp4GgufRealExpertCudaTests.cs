using HartsyInference.Core.Tensors;
using HartsyInference.Cuda;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.Gguf;
using HartsyInference.ModelAssets.Gguf.Codecs;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Parity;

/// <summary>Stacked NVFP4 experts as <see cref="GgufModelLoader"/> hands them over, multiplied on the device against the host codec: for a few experts, the
/// device's product with the identity matrix, times the expert's own output scale, must equal the host decode times the same scale. Two sources: the real
/// Haru-122B first part (<c>HARTSY_HARU122B_GGUF</c>, opt-in, maps 35 GB and reads only the experts it touches) and a tiny file of unequal sizes written
/// here, so a mix-up of the three axes fails on every machine and not only where the real file is.</summary>
[Trait("Category", "GpuIntegration")]
public sealed class Nvfp4GgufRealExpertCudaTests(ITestOutputHelper output)
{
    /// <summary>The counts the configuration gives one stacked projection: experts, output rows and input columns of each expert.</summary>
    private readonly record struct StackDims(int Experts, int Out, int In);

    private const int TinyExperts = 3, TinyInter = 128, TinyHidden = 192;
    private static readonly float[] TinyScales = [0.5f, 1.25f, 2f];

    [CudaFact]
    public void RealExperts_OnTheDevice_EqualTheHostDecodeTimesTheirOutputScale()
    {
        string? path = Environment.GetEnvironmentVariable("HARTSY_HARU122B_GGUF");
        if (string.IsNullOrEmpty(path) || !File.Exists(path))
        {
            Assert.False(Environment.GetEnvironmentVariable("HARTSY_REQUIRE_REAL_WEIGHTS") == "1", "HARTSY_HARU122B_GGUF does not name the first GGUF part.");
            return;
        }
        int experts = int.TryParse(Environment.GetEnvironmentVariable("HARTSY_HARU122B_EXPERTS"), out int n) ? n : 160;
        using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(path);
        using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
        (int viewsChecked, double widest) = CheckStacks(handle.Weights, backend, [0, 47], new StackDims(experts, 1024, 3072), new StackDims(experts, 3072, 1024));
        Assert.True(viewsChecked >= 6, $"only {viewsChecked} real expert views were reachable from the first part");
        Assert.True(widest <= 1e-6, $"the device decode of a real expert differs from the host's by {widest:E3}");
    }

    [CudaFact]
    public void TinyUnequalStacks_OnTheDevice_EqualTheHostDecodeTimesTheirOutputScale()
    {
        string path = WriteTinyGguf();
        try
        {
            using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(path);
            using CudaBackend backend = new(0, CudaPtxDirectory.Resolve());
            (int viewsChecked, double widest) = CheckStacks(handle.Weights, backend, [0], new StackDims(TinyExperts, TinyInter, TinyHidden),
                new StackDims(TinyExperts, TinyHidden, TinyInter));
            Assert.Equal(9, viewsChecked);
            Assert.True(widest <= 1e-6, $"the device decode differs from the host's by {widest:E3}");
        }
        finally
        {
            File.Delete(path);
        }
    }

    /// <summary>On the CPU: the loader's axes are the file's (fastest first), the split reads them in that order, and each expert's view decodes to exactly the
    /// bytes written for it with its own output scale. A swapped axis fails here with the counts named.</summary>
    [Fact]
    public void TinyUnequalStacks_AreReadInTheFilesAxisOrder_AndEachExpertKeepsItsBytesAndScale()
    {
        string path = WriteTinyGguf();
        try
        {
            using GgufModelLoader.LoadedGgufModel handle = GgufModelLoader.Load(path);
            foreach ((string projection, StackDims dims) in new[]
            {
                ("gate", new StackDims(TinyExperts, TinyInter, TinyHidden)), ("up", new StackDims(TinyExperts, TinyInter, TinyHidden)),
                ("down", new StackDims(TinyExperts, TinyHidden, TinyInter)),
            })
            {
                string key = $"blk.0.ffn_{projection}_exps.weight";
                Tensor stack = handle.Weights[key];
                AssertAxes(stack, key, dims);
                Dictionary<string, Tensor> views = [];
                StackedExperts.Split(views, stack, "e{0}", dims.Experts, dims.Out, dims.In);
                StackedExperts.ScaleViews(views, "e{0}", handle.Weights[$"blk.0.ffn_{projection}_exps.scale"].AsReadOnlySpan<float>());
                for (int x = 0; x < dims.Experts; x++)
                {
                    using Tensor own = new(new TensorShape(dims.Out, dims.In), DType.NVFP4);
                    TinyBytes(projection, x, dims.Out, dims.In).CopyTo(own.AsSpan<byte>());
                    using Tensor want = GgufDequantizer.Dequantize(own, DType.F32);
                    using Tensor got = GgufDequantizer.Dequantize(views[$"e{x}"], DType.F32);
                    Assert.True(want.AsReadOnlySpan<float>().SequenceEqual(got.AsReadOnlySpan<float>()), $"{key} expert {x}: the view does not decode to its own bytes");
                    Assert.Equal(TinyScales[x], views[$"e{x}"].Fp8ScaleFactor);
                }
            }
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void AMixedUpAxisOrder_FailsWithTheCountsNamed()
    {
        using Tensor stack = new(new TensorShape(TinyHidden, TinyInter, TinyExperts), DType.NVFP4);   // the file's order, as the loader reports it
        AssertAxes(stack, "ok", new StackDims(TinyExperts, TinyInter, TinyHidden));
        Exception wrong = Assert.ThrowsAny<Exception>(() => AssertAxes(stack, "gate", new StackDims(TinyHidden, TinyInter, TinyExperts)));
        Assert.Contains("gate", wrong.Message, StringComparison.Ordinal);
        Assert.Contains("experts 3", wrong.Message, StringComparison.Ordinal);
    }

    /// <summary>The file's axes, fastest first, as <see cref="GgufModelLoader"/> reports a stacked tensor: input width, output rows, experts.</summary>
    private static StackDims AssertAxes(Tensor stack, string key, StackDims expected)
    {
        Assert.Equal(3, stack.Shape.Rank);
        StackDims got = new((int)stack.Shape[2], (int)stack.Shape[1], (int)stack.Shape[0]);
        Assert.True(got == expected, $"{key}: the file's axes read as experts {got.Experts}, out {got.Out}, in {got.In} (axis 0 is the input width, axis 2 the expert count), "
            + $"but the configuration gives experts {expected.Experts}, out {expected.Out}, in {expected.In}");
        return got;
    }

    private (int Views, double Widest) CheckStacks(IReadOnlyDictionary<string, Tensor> weights, CudaBackend backend, int[] layers, StackDims gateUp, StackDims down)
    {
        Assert.True(backend.SupportsResidentQuant(DType.NVFP4), "the NVFP4 dequant kernel did not load");
        double widest = 0;
        int viewsChecked = 0;
        foreach (int layer in layers)
        {
            foreach (string projection in new[] { "gate", "up", "down" })
            {
                string key = $"blk.{layer}.ffn_{projection}_exps.weight";
                if (!weights.TryGetValue(key, out Tensor? stack))
                {
                    continue;   // the layer's tensors may sit in the second part
                }
                Assert.Equal(DType.NVFP4, stack.DType);
                StackDims dims = AssertAxes(stack, key, projection == "down" ? down : gateUp);
                float[] scales = weights[$"blk.{layer}.ffn_{projection}_exps.scale"].AsReadOnlySpan<float>().ToArray();
                Assert.Equal(dims.Experts, scales.Length);
                Dictionary<string, Tensor> views = [];
                StackedExperts.Split(views, stack, "e{0}", dims.Experts, dims.Out, dims.In);
                StackedExperts.ScaleViews(views, "e{0}", scales);
                foreach (int expert in new[] { 0, dims.Experts / 2, dims.Experts - 1 }.Distinct())
                {
                    Tensor view = views[$"e{expert}"];
                    double expertWidest = DeviceAgainstHost(backend, view, dims.Out, dims.In);
                    output.WriteLine($"layer {layer} {projection} expert {expert}/{dims.Experts} [{dims.Out}x{dims.In}] scale {view.Fp8ScaleFactor:G6}: widest relative difference {expertWidest:E3}");
                    widest = Math.Max(widest, expertWidest);
                    viewsChecked++;
                }
            }
        }
        return (viewsChecked, widest);
    }

    /// <summary>The widest relative difference between the device's product of the identity with the view and the host decode times the view's output scale.</summary>
    private static double DeviceAgainstHost(CudaBackend backend, Tensor view, int outDim, int inDim)
    {
        using Tensor wide = GgufDequantizer.Dequantize(view, DType.F32);
        using Tensor identity = new(new TensorShape(1, inDim, inDim), DType.F32);
        identity.AsSpan<float>().Clear();
        for (int i = 0; i < inDim; i++) identity.AsSpan<float>()[i * inDim + i] = 1f;
        using Tensor product = new(new TensorShape(1, inDim, outDim), DType.F32);
        backend.Linear(product, identity, view, null);
        ReadOnlySpan<float> got = product.AsReadOnlySpan<float>(), want = wide.AsReadOnlySpan<float>();
        double widest = 0;
        for (int row = 0; row < outDim; row++)
        {
            for (int col = 0; col < inDim; col++)
            {
                double expected = want[row * inDim + col] * (double)view.Fp8ScaleFactor;
                double actual = got[col * outDim + row];
                widest = Math.Max(widest, Math.Abs(actual - expected) / Math.Max(Math.Abs(expected), 1e-12));
            }
        }
        return widest;
    }

    /// <summary>The packed bytes of one tiny expert: valid UE4M3 block scales and varying nibbles, different for every projection and expert.</summary>
    private static byte[] TinyBytes(string projection, int expert, int outDim, int inDim)
    {
        byte[] bytes = new byte[(long)outDim * inDim / Codec_NVFP4.BlockElems * Codec_NVFP4.BlockBytes];
        int seed = projection.Length * 31 + expert * 17;
        for (int block = 0; block < bytes.Length / Codec_NVFP4.BlockBytes; block++)
        {
            Span<byte> b = bytes.AsSpan(block * Codec_NVFP4.BlockBytes, Codec_NVFP4.BlockBytes);
            for (int s = 0; s < 4; s++) b[s] = (byte)(0x28 + ((block * 5 + s * 3 + seed) & 0x1F));
            for (int j = 4; j < b.Length; j++) b[j] = (byte)((block * 7 + j * 13 + seed * 3) & 0xFF);
        }
        return bytes;
    }

    /// <summary>A file with stacked NVFP4 experts of unequal sizes, each stack in the engine's <c>[experts, out, in]</c> order, which the writer reverses into the file's.</summary>
    private static string WriteTinyGguf()
    {
        string path = Path.Combine(Path.GetTempPath(), $"nvfp4-stacks-{Guid.NewGuid():N}.gguf");
        List<Tensor> keep = [];
        using (GgufWriter writer = new(path))
        {
            writer.SetMetadata("general.architecture", "qwen35moe");
            foreach ((string projection, int outDim, int inDim) in new[] { ("gate", TinyInter, TinyHidden), ("up", TinyInter, TinyHidden), ("down", TinyHidden, TinyInter) })
            {
                Tensor stack = new(new TensorShape(TinyExperts, outDim, inDim), DType.NVFP4);
                for (int x = 0; x < TinyExperts; x++)
                {
                    TinyBytes(projection, x, outDim, inDim).CopyTo(stack.AsSpan<byte>().Slice(x * (outDim * inDim / Codec_NVFP4.BlockElems * Codec_NVFP4.BlockBytes)));
                }
                Tensor scale = new(new TensorShape(TinyExperts), DType.F32);
                TinyScales.CopyTo(scale.AsSpan<float>());
                keep.Add(stack);
                keep.Add(scale);
                writer.AddTensor($"blk.0.ffn_{projection}_exps.weight", stack);
                writer.AddTensor($"blk.0.ffn_{projection}_exps.scale", scale);
            }
            writer.Flush();
        }
        foreach (Tensor t in keep) t.Dispose();
        return path;
    }
}
