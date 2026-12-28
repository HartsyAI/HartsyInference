using System.IO.Compression;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.PyTorch;
using HartsyInference.ModelAssets.Tests.Duo;
using Xunit;

namespace HartsyInference.ModelAssets.Tests;

public sealed class SeedVr2CheckpointConverterTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory();

    public void Dispose() => _root.Delete(recursive: true);

    private static IEnumerable<string> Inventory()
    {
        foreach (string stem in new[] { "vid_in.proj", "txt_in", "emb_in.proj_in", "emb_in.proj_hid", "emb_in.proj_out", "vid_out.proj" })
        {
            yield return stem + ".weight";
            yield return stem + ".bias";
        }
        foreach (string branch in new[] { "vid", "txt" })
        {
            foreach (string parameter in new[] { "attn_shift", "attn_scale", "attn_gate", "mlp_shift", "mlp_scale", "mlp_gate" })
                yield return $"blocks.0.ada.{branch}.{parameter}";
            foreach (string part in new[] { "proj_qkv", "proj_out", "norm_q", "norm_k" })
                yield return $"blocks.0.attn.{part}.{branch}.weight";
            yield return $"blocks.0.attn.proj_out.{branch}.bias";
            foreach (string part in new[] { "proj_in", "proj_out" })
            {
                yield return $"blocks.0.mlp.{branch}.{part}.weight";
                yield return $"blocks.0.mlp.{branch}.{part}.bias";
            }
        }
    }

    private static readonly string[] Dropped = ["blocks.0.attn.rope.rope.freqs", "positive_conditioning", "negative_conditioning"];

    private string Checkpoint(string prefix = "", bool legacy = false, bool payload = true, string? extra = null)
    {
        string path = Path.Combine(_root.FullName, "official.pth");
        List<(Action<PickleBuilder>, Action<PickleBuilder>)> entries = [];
        IEnumerable<string> names = Inventory().Concat(Dropped);
        if (extra is not null) names = names.Append(extra);
        foreach (string name in names)
        {
            // One transposed view at offset two and many aliased row-major views. Dropped keys
            // reference a separate storage deliberately absent from the ZIP.
            bool transpose = name == "vid_in.proj.weight";
            string id = Dropped.Contains(name) ? "99" : name == "txt_in.weight" ? "10" : "2";
            entries.Add((b => b.Str(prefix + name), b => b.Global("torch._utils", "_rebuild_tensor_v2").Tuple(
                x => x.Tuple(y => y.Str("storage"), y => y.Global("torch", "FloatStorage"), y => y.Str(id),
                    y => y.Str("cpu"), y => y.Int(8)).Op((byte)'Q'),
                x => x.Int(transpose ? 2 : 0),
                x => x.Tuple(y => y.Int(2), y => y.Int(3)),
                x => x.Tuple(y => y.Int(transpose ? 1 : 3), y => y.Int(transpose ? 2 : 1)),
                x => x.Bool(false),
                x => x.Global("collections", "OrderedDict").Op((byte)')').Op((byte)'R')).Op((byte)'R')));
        }
        byte[] state = new PickleBuilder(false).Dict([(b => b.Str("state_dict"), b => b.Dict(entries))]).Finish();
        byte[] storage = Enumerable.Range(0, 8).SelectMany(i => BitConverter.GetBytes((float)i)).ToArray();
        using FileStream file = File.Create(path);
        if (legacy)
        {
            // The legacy container has three metadata pickles, a state dict, a storage list, then the data.
            for (int i = 0; i < 3; i++) file.Write(new PickleBuilder(false).Int(i).Finish());
            file.Write(state);
            file.Write(new PickleBuilder(false).List([b => b.Str("2"), b => b.Str("10"), b => b.Str("99")]).Finish());
            for (int i = 0; i < 3; i++)
            {
                file.Write(BitConverter.GetBytes(8L));
                file.Write(storage);
            }
            return path;
        }
        using ZipArchive zip = new(file, ZipArchiveMode.Create);
        using (Stream entry = zip.CreateEntry("archive/data.pkl").Open()) entry.Write(state);
        if (payload)
        {
            foreach (string id in new[] { "2", "10" })
            {
                using Stream entry = zip.CreateEntry("archive/data/" + id).Open();
                entry.Write(storage);
            }
        }
        return path;
    }

    [Theory]
    [InlineData("")]
    [InlineData("model.diffusion_model.")]
    [InlineData("model.")]
    [InlineData("module.")]
    public void InspectionAndConversionAgreeOnNamesOrderCopiesAndLifetime(string prefix)
    {
        string path = Checkpoint(prefix);
        IReadOnlyList<PytorchTensorDescriptor> descriptors = SeedVr2CheckpointConverter.InspectOfficialPth(path);
        Assert.Equal(Inventory().Order(StringComparer.Ordinal), descriptors.Select(d => d.Name).Order(StringComparer.Ordinal));
        Assert.All(Dropped, name => Assert.False(SeedVr2CheckpointConverter.RetainsTensor(name)));
        Assert.All(descriptors, d => Assert.Equal(DType.F32, d.DType));
        PytorchTensorDescriptor transposed = Assert.Single(descriptors, d => d.RequiresReorder);
        Assert.Equal("vid_in.proj.weight", transposed.Name);
        Assert.Equal("2", transposed.StorageKey);
        Assert.Equal(8L, transposed.StorageByteOffset);
        Assert.Same(transposed, descriptors[^2]);
        Assert.Equal("10", descriptors[^1].StorageKey);

        (Dictionary<string, Tensor> weights, IDisposable owner) = SeedVr2CheckpointConverter.LoadOfficialPthAndConvert(path);
        Tensor[] allocated = [.. weights.Values];
        using Tensor replacement = new(new TensorShape(1), DType.F16);
        using (owner)
        {
            Assert.Equal(descriptors.Select(d => d.Name), weights.Keys);
            Assert.All(allocated, tensor => Assert.Equal(DType.F16, tensor.DType));
            Assert.Equal(allocated.Length, allocated.Distinct(ReferenceEqualityComparer.Instance).Count());
            Assert.Equal(new Half[] { (Half)2, (Half)4, (Half)6, (Half)3, (Half)5, (Half)7 },
                weights[transposed.Name].AsSpan<Half>().ToArray());
            weights.Clear();
            weights["replacement"] = replacement;
        }
        owner.Dispose();
        foreach (Tensor tensor in allocated) AssertDisposed(tensor);
        Assert.Equal(1, replacement.AsSpan<Half>().Length);
    }

    [Fact]
    public void InspectionDoesNotTouchPayloadAndBadInventoryFailsBeforeRead()
    {
        string path = Checkpoint(payload: false);
        Assert.Equal(Inventory().Count(), SeedVr2CheckpointConverter.InspectOfficialPth(path).Count);
        Assert.Throws<InvalidOperationException>(() => SeedVr2CheckpointConverter.LoadOfficialPthAndConvert(path));
        path = Checkpoint(payload: false, extra: "unexpected.weight");
        Assert.Throws<HartsyInferenceException>(() => SeedVr2CheckpointConverter.InspectOfficialPth(path));
        Assert.Throws<HartsyInferenceException>(() => SeedVr2CheckpointConverter.LoadOfficialPthAndConvert(path));
        using FileStream exclusive = File.Open(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    [Fact]
    public void FailedReadReleasesAllPreviousHalfCopies()
    {
        IReadOnlyList<PytorchTensorDescriptor> descriptors = SeedVr2CheckpointConverter.InspectOfficialPth(Checkpoint(payload: false));
        List<Tensor> made = [];
        Assert.Throws<EndOfStreamException>(() => SeedVr2CheckpointConverter.ReadOfficialWeights(descriptors, _ =>
        {
            if (made.Count == 3) throw new EndOfStreamException();
            Tensor half = new(new TensorShape(1), DType.F16);
            half.AsSpan<Half>().Clear();
            made.Add(half);
            return half;
        }));
        Assert.Equal(3, made.Count);
        Assert.All(made, AssertDisposed);
    }

    [Fact]
    public void LegacyLoadsEagerlyButNeverForInspection()
    {
        string path = Checkpoint("module.", legacy: true);
        Assert.Throws<NotSupportedException>(() => SeedVr2CheckpointConverter.InspectOfficialPth(path));
        (Dictionary<string, Tensor> weights, IDisposable owner) = SeedVr2CheckpointConverter.LoadOfficialPthAndConvert(path);
        using (owner)
        {
            Assert.Equal(Inventory(), weights.Keys);
            Assert.Equal((Half)2, weights["vid_in.proj.weight"].AsSpan<Half>()[0]);
        }
        Assert.All(weights.Values, AssertDisposed);
    }

    private static void AssertDisposed(Tensor tensor) =>
        Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsSpan<Half>().Length; });
}
