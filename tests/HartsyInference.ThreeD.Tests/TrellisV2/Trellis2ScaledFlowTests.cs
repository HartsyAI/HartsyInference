using System.Text;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Quant;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.Pixal3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using Xunit;

namespace HartsyInference.ThreeD.Tests.TrellisV2;

/// <summary>Checks the flow converter and runtime together, including the projection branch and the original complex buffer.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class Trellis2ScaledFlowTests
{
    private const string Layer = "blocks.0.self_attn.to_qkv";
    private const string Weight = Layer + ".weight";
    private const string Scale = Layer + ".weight_scale";
    private const string Descriptor = Layer + ".comfy_quant";

    [Theory]
    [InlineData(QuantizationTargetKind.FlowBf16, true, false)]
    [InlineData(QuantizationTargetKind.FlowBf16, true, true)]
    [InlineData(QuantizationTargetKind.FlowFp8, true, false)]
    [InlineData(QuantizationTargetKind.FlowFp8, true, true)]
    [InlineData(QuantizationTargetKind.FlowFp8, false, false)]
    [InlineData(QuantizationTargetKind.FlowFp8, false, true)]
    public void ConvertedFlowRunsLikeItsExplicitWidening(QuantizationTargetKind format, bool projection, bool dense)
    {
        string directory = Directory.CreateTempSubdirectory("flow-precision-").FullName;
        try
        {
            string sidecar = Trellis2ProjectionFlowTests.TinyProjectionSidecar;
            if (!projection)
                sidecar = sidecar.Replace("\"proj\"", "\"cross\"", StringComparison.Ordinal);
            if (dense)
                sidecar = sidecar.Replace(Trellis2FlowConfig.ElasticSparseModelName, Trellis2FlowConfig.DenseModelName, StringComparison.Ordinal)
                    .Replace("\"resolution\": 8", "\"resolution\": 4", StringComparison.Ordinal);
            Trellis2FlowConfig config = Trellis2FlowConfig.FromJson(sidecar);
            Assert.Equal(projection, config.HasProjection);
            Assert.Equal(dense, config.Dense);
            string input = Trellis2ProjectionFlowTests.WriteCheckpoint(directory, config, "rope_phases", "C64", sidecar);
            string output = Path.Combine(directory, "converted.safetensors");
            File.WriteAllText(Path.ChangeExtension(output, ".json"), sidecar);
            CheckpointQuantizer.Quantize(new QuantizationJob { SourcePath = input, OutputPath = output, Target = new(format) });
            using SafeTensorsLoader checkpoint = new();
            checkpoint.Load(output);
            Assert.Equal(DType.C64, checkpoint.Descriptors["rope_phases"].DType);

            // ComfyUI drops the recomputable phases and prefixes each stage, including the FP8 companions.
            string pack = !projection ? "trellis2-fp8.safetensors"
                : format == QuantizationTargetKind.FlowFp8 ? "pixal3d-fp8.safetensors" : "pixal3d-bf16.safetensors";
            string prefix = dense ? "structure_model." : "img2shape_512.";
            string stage = dense ? Trellis2ModelFiles.StructureFlowFile : Trellis2ModelFiles.ShapeFlow512File;
            string selector = Path.Combine(directory, Path.ChangeExtension(stage, ".json"));
            File.WriteAllText(selector, sidecar);
            Dictionary<string, Tensor> grouped = checkpoint.Descriptors.Keys.Where(k => k != "rope_phases")
                .ToDictionary(k => prefix + k, checkpoint.GetTensor, StringComparer.Ordinal);
            grouped.Add("img2shape.input_layer.weight", grouped[prefix + "input_layer.weight"]);
            SafeTensorsWriter.Save(Path.Combine(directory, pack), grouped, checkpoint.Metadata);
            using IDisposable knobs = KnobProfile.Create("flow-storage").With(EngineKnobs.FlowF16Weights, false).Push();
            using Trellis2FlowWeights native = Trellis2FlowWeights.Load(selector);
            DType storage = format == QuantizationTargetKind.FlowFp8 ? DType.F8E4M3 : DType.BF16;
            Assert.Equal(Trellis2FlowKeyMap.Specs(config).Count, native.Tensors.Count);
            Assert.Equal(storage, native.Tensors[Weight].DType);
            Assert.Equal(storage, native.Tensors["blocks.1.mlp.mlp.2.weight"].DType);
            if (projection)
                Assert.Equal(storage, native.Tensors["blocks.1.cross_attn.proj_linear.weight"].DType);
            Assert.Equal(DType.F32, native.Tensors["blocks.0.norm2.weight"].DType);
            Assert.Equal(DType.F32, native.Tensors["input_layer.weight"].DType);
            Assert.False(native.Tensors[Weight].SkipNativeFp8Gemm);

            using IDisposable half = KnobProfile.Create("flow-half").With(EngineKnobs.FlowF16Weights, true).Push();
            using Trellis2FlowWeights overridden = Trellis2FlowWeights.Load(output);
            Assert.Equal(storage.IsFp8 ? storage : DType.F16, overridden.Tensors[Weight].DType);
            using Trellis2FlowWeights wide = Trellis2FlowWeights.Load(output, DType.F32);
            Assert.Equal(DType.F32, wide.Tensors[Weight].DType);
            using CpuBackend backend = new();
            float[] expected = Trellis2FlowWeightDTypeTests.Run(wide, new Random(71), backend);
            float[] actual = Trellis2FlowWeightDTypeTests.Run(native, new Random(71), backend);
            for (int i = 0; i < actual.Length; i++)
                Assert.InRange(Math.Abs(expected[i] - actual[i]), 0f, 2e-5f);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void PackSelectorsAreIsolatedFromSplitFilesAndOtherResolutions(bool pixal)
    {
        string root = Directory.CreateTempSubdirectory("packed-flows-").FullName;
        try
        {
            string dir = Directory.CreateDirectory(Path.Combine(root, "3D", "variant")).FullName;
            string dino = Directory.CreateDirectory(Path.Combine(root, "DINOv3")).FullName;
            File.WriteAllText(Path.Combine(dino, Trellis2ModelFiles.DinoFile), "");
            foreach (string file in new[] { Trellis2ModelFiles.PipelineFile, Trellis2ModelFiles.StructureDecoderFile,
                         Trellis2ModelFiles.ShapeDecoderFile, Trellis2ModelFiles.TextureDecoderFile, "naf_release.safetensors" })
                File.WriteAllText(Path.Combine(dir, file), "");

            string primary = Path.Combine(dir, pixal ? "pixal3d-fp8.safetensors" : "trellis2-fp8.safetensors");
            using Tensor sentinel = new(new TensorShape(1), DType.F32);
            Dictionary<string, Tensor> grouped = [];
            foreach ((string file, string prefix) in new[]
            {
                (Trellis2ModelFiles.StructureFlowFile, "structure_model."),
                (Trellis2ModelFiles.ShapeFlow512File, "img2shape_512."),
                (Trellis2ModelFiles.ShapeFlow1024File, "img2shape."),
                (Trellis2ModelFiles.TextureFlow1024File, "shape2txt."),
            })
            {
                File.WriteAllText(Path.Combine(dir, Path.ChangeExtension(file, ".json")), "{}");
                foreach (string key in new[] { "input_layer.weight", Weight, "out_layer.weight" })
                    grouped.Add(prefix + key, sentinel);
            }
            SafeTensorsWriter.Save(primary, grouped);
            string stale = Path.Combine(dir, Trellis2ModelFiles.ShapeFlow1024File);
            File.WriteAllText(stale, "");
            string selector = Path.ChangeExtension(stale, ".json");
            string texture = Path.Combine(dir, Path.ChangeExtension(Trellis2ModelFiles.TextureFlow1024File, ".json"));
            if (pixal)
            {
                Pixal3DModelFiles files = Pixal3DModelFiles.Resolve(primary);
                Assert.Equal(selector, files.ShapeFlow1024);
                Assert.Equal(texture, files.TextureFlow);
                string other = Path.Combine(dir, "pixal3d-bf16.safetensors");
                SafeTensorsWriter.Save(other, grouped);
                Assert.Throws<HartsyInferenceException>(() => Pixal3DModelFiles.Resolve(dir));
                File.Delete(other);
            }
            else
            {
                string small = Path.Combine(dir, "trellis2-fp8-tex512.safetensors");
                string config = Path.Combine(dir, Path.ChangeExtension(Trellis2ModelFiles.TextureFlow512File, ".json"));
                File.WriteAllText(config, "{}");
                Trellis2ModelFiles files = Trellis2ModelFiles.Resolve(primary);
                Assert.Equal(selector, files.ShapeFlow1024);
                Assert.Equal(texture, files.TextureFlow1024);
                Assert.Null(files.TextureFlow512);
                Dictionary<string, Tensor> head = grouped.Where(e => e.Key.StartsWith("shape2txt.", StringComparison.Ordinal))
                    .ToDictionary(e => e.Key, e => e.Value, StringComparer.Ordinal);
                SafeTensorsWriter.Save(small, head);
                Assert.Throws<HartsyInferenceException>(() => Trellis2ModelFiles.Resolve(dir));
                SafeTensorsWriter.Save(small, head, new Dictionary<string, string> { ["is_512"] = "1" });
                Assert.Equal(config, Trellis2ModelFiles.Resolve(dir).TextureFlow512);
                Assert.Equal((small, "shape2txt."), Trellis2FlowPack.Source(config, pixal: false));
            }

            grouped.Remove("img2shape." + Weight);
            SafeTensorsWriter.Save(primary, grouped);
            if (pixal)
                Assert.Throws<FileNotFoundException>(() => Pixal3DModelFiles.Resolve(dir));
            else
                Assert.Throws<FileNotFoundException>(() => Trellis2ModelFiles.Resolve(dir));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void BorrowedWeightRetainsItsOwnScaleAndGemmHint()
    {
        Trellis2FlowConfig config = Trellis2TestData.Tiny(dense: true);
        Dictionary<string, Tensor> tensors = ScaledWeights(config);
        try
        {
            Tensor original = tensors[Weight];
            using (Trellis2FlowWeights native = Trellis2FlowWeights.FromTensors(config, tensors))
            {
                Tensor view = native.Tensors[Weight];
                Assert.NotSame(original, view);
                Assert.True(view.SkipNativeFp8Gemm);
                Assert.Equal(0.125f, view.Fp8ScaleFactor);
                original.AsSpan<byte>()[0] = 0xC0; // -2.0 E4M3FN, over the same bytes.
                Assert.Equal(0xC0, view.AsReadOnlySpan<byte>()[0]);
            }

            Assert.Equal(1f, original.Fp8ScaleFactor);
            Assert.False(original.SkipNativeFp8Gemm);
            foreach (DType type in new[] { DType.F32, DType.F16, DType.BF16 })
            {
                using Trellis2FlowWeights cast = Trellis2FlowWeights.FromTensors(config, tensors, linearDType: type);
                Assert.Equal(type, cast.Tensors[Weight].DType);
                using Tensor decoded = cast.Tensors[Weight].CastTo(DType.F32);
                Assert.Equal(-0.25f, decoded.AsReadOnlySpan<float>()[0]);
            }
        }
        finally
        {
            Trellis2TestData.DisposeAll(tensors.Values);
        }
    }

    [Theory]
    [InlineData("BF16")]
    [InlineData("not-a-precision")]
    public void MarkerRequiresKnownPrecisionAndMatchingBlockMatrices(string hint)
    {
        string directory = Directory.CreateTempSubdirectory("flow-marker-").FullName;
        Dictionary<string, Tensor> tensors = Trellis2TestData.RandomWeights(Trellis2TestData.Tiny(false, 6), 73);
        try
        {
            string path = Path.Combine(directory, "flow.safetensors");
            File.WriteAllText(Path.ChangeExtension(path, ".json"), Trellis2ProjectionFlowTests.TinyProjectionSidecar);
            SafeTensorsWriter.Save(path, tensors, new Dictionary<string, string> { ["hartsy.flow_linear_dtype"] = hint });
            Assert.Throws<HartsyInferenceException>(() => Trellis2FlowWeights.Load(path));
        }
        finally
        {
            Trellis2TestData.DisposeAll(tensors.Values);
            Directory.Delete(directory, recursive: true);
        }
    }

    [Theory]
    [InlineData("missing scale")]
    [InlineData("missing descriptor")]
    [InlineData("vector scale")]
    [InlineData("rank 2 scale")]
    [InlineData("wrong scale type")]
    [InlineData("zero")]
    [InlineData("negative")]
    [InlineData("infinite")]
    [InlineData("nan")]
    [InlineData("wrong descriptor type")]
    [InlineData("invalid json")]
    [InlineData("wrong format")]
    [InlineData("bad flag")]
    [InlineData("per row")]
    [InlineData("duplicate format")]
    [InlineData("extra input scale")]
    [InlineData("e5m2")]
    [InlineData("shape")]
    [InlineData("outside block")]
    [InlineData("orphan scale")]
    [InlineData("orphan descriptor")]
    public void RejectsInvalidOrOrphanedCompanions(string fault)
    {
        Trellis2FlowConfig config = Trellis2TestData.Tiny(dense: false);
        Dictionary<string, Tensor> tensors = ScaledWeights(config);
        void Replace(string key, Tensor? value)
        {
            if (tensors.Remove(key, out Tensor? old))
                old.Dispose();
            if (value is not null)
                tensors.Add(key, value);
        }
        try
        {
            switch (fault)
            {
                case "missing scale": Replace(Scale, null); break;
                case "missing descriptor": Replace(Descriptor, null); break;
                case "vector scale": Replace(Scale, new Tensor(new TensorShape(2), DType.F32)); break;
                case "rank 2 scale": Replace(Scale, new Tensor(new TensorShape(1, 1), DType.F32)); break;
                case "wrong scale type": Replace(Scale, new Tensor(new TensorShape(1), DType.F16)); break;
                case "zero": tensors[Scale].AsSpan<float>()[0] = 0; break;
                case "negative": tensors[Scale].AsSpan<float>()[0] = -0.5f; break;
                case "infinite": tensors[Scale].AsSpan<float>()[0] = float.PositiveInfinity; break;
                case "nan": tensors[Scale].AsSpan<float>()[0] = float.NaN; break;
                case "wrong descriptor type": Replace(Descriptor, new Tensor(new TensorShape(1), DType.I8)); break;
                case "invalid json": Replace(Descriptor, Blob("{")); break;
                case "wrong format": Replace(Descriptor, Blob("""{"format":"float8_e5m2"}""")); break;
                case "bad flag": Replace(Descriptor, Blob("""{"format":"float8_e4m3fn","full_precision_matrix_mult":"true"}""")); break;
                case "per row": Replace(Descriptor, Blob("""{"format":"float8_e4m3fn","per_row":true}""")); break;
                case "duplicate format": Replace(Descriptor, Blob("""{"format":"nvfp4","format":"float8_e4m3fn"}""")); break;
                case "extra input scale": Replace(Layer + ".input_scale", tensors[Scale].CastTo(DType.F32)); break;
                case "e5m2": Replace(Weight, new Tensor(tensors[Weight].Shape, DType.F8E5M2)); break;
                case "shape": Replace(Weight, new Tensor(new TensorShape(2, 2), DType.F8E4M3)); break;
                case "outside block": Replace("input_layer.weight", tensors["input_layer.weight"].CastTo(DType.F8E4M3)); break;
                case "orphan scale": Replace("blocks.1.self_attn.to_qkv.weight_scale", tensors[Scale].CastTo(DType.F32)); break;
                case "orphan descriptor": Replace("input_layer.comfy_quant", Blob("""{"format":"float8_e4m3fn"}""")); break;
                default: throw new ArgumentException(fault);
            }
            Assert.Throws<HartsyInferenceException>(() => Trellis2FlowWeights.FromTensors(config, tensors));
        }
        finally
        {
            Trellis2TestData.DisposeAll(tensors.Values);
        }
    }

    private static Dictionary<string, Tensor> ScaledWeights(Trellis2FlowConfig config)
    {
        Dictionary<string, Tensor> tensors = Trellis2TestData.RandomWeights(config, 72);
        using Tensor source = tensors[Weight];
        tensors[Weight] = source.CastTo(DType.F8E4M3);
        tensors[Scale] = new Tensor(new TensorShape([]), DType.F32);
        tensors[Scale].AsSpan<float>()[0] = 0.125f;
        tensors[Descriptor] = Blob("""{"format":"float8_e4m3fn","full_precision_matrix_mult":true}""");
        return tensors;
    }

    private static Tensor Blob(string json)
    {
        byte[] bytes = Encoding.UTF8.GetBytes(json);
        Tensor descriptor = new(new TensorShape(bytes.Length), DType.U8);
        bytes.CopyTo(descriptor.AsSpan<byte>());
        return descriptor;
    }
}
