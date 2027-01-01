using HartsyInference.Cli.Dispatch;
using HartsyInference.Cli.Infra;
using HartsyInference.Engine;
using HartsyInference.Engine.Registry;
using HartsyInference.Engine.Requests;
using Xunit;

namespace HartsyInference.Cli.Tests;

/// <summary>The 3D command's <c>--view side=path</c> and <c>--preprocess</c> values.</summary>
public sealed class MeshViewArgumentTests : IDisposable
{
    private readonly string _folder = Directory.CreateTempSubdirectory("hartsy-views-").FullName;

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private string Picture(string name)
    {
        string path = Path.Combine(_folder, name);
        File.WriteAllBytes(path, PngEncoder.Encode(new byte[2 * 2 * 3], [255, 0, 255, 0], 2, 2));
        return path;
    }

    [Fact]
    public void EachViewIsReadWithItsSideAndAlpha()
    {
        IReadOnlyList<MeshViewImage>? views = GenerationDispatch.LoadMeshViews($"left={Picture("l.png")}\nBACK=\"{Picture("b.png")}\"");

        Assert.Equal([MeshView.Left, MeshView.Back], views!.Select(v => v.View));
        Assert.Equal([255, 0, 255, 0], views![0].Image.Alpha);
        Assert.Null(GenerationDispatch.LoadMeshViews(null));
    }

    [Theory]
    [InlineData("trellis2", 512, 512)]
    [InlineData("trellis2", 0, 1024)]
    [InlineData("trellis2", 1024, 1024)]
    [InlineData("trellis2", 1536, 1024)]
    [InlineData("pixal3d", 1536, 1024)]
    public void GenerationAcquiresOnlyTheChosenTextureFlowAndSkipsMattingForCutouts(string id, int grid, int flow)
    {
        IReadOnlyList<ModelAsset> all = ModelCatalog.Find(id)!.Assets;
        ParamState parameters = new(Modality.Mesh);
        parameters.Put("grid", grid.ToString());
        string cutout = Picture("cutout.png");
        Assert.Same(all, ModelAcquisition.ForMeshRequest(id, all, null, null));
        IReadOnlyList<ModelAsset> shape = ModelAcquisition.ForMeshRequest(id, all, parameters, cutout);
        Assert.Equal(all.Where(a => !a.Role.Contains("optional")), shape);

        parameters.Put("texture", "true");
        string opaque = Path.Combine(_folder, "opaque.png");
        File.WriteAllBytes(opaque, PngEncoder.Encode(new byte[12], [255, 255, 255, 255], 2, 2));
        IReadOnlyList<ModelAsset> textured = ModelAcquisition.ForMeshRequest(id, all, parameters, opaque);
        string name = $"slat_flow_imgshape2tex_dit_1_3B_{flow}_bf16";
        Assert.Equal([name + ".json", name + ".safetensors", "tex_dec_next_dc_f16c32_fp16.safetensors"],
            textured.Where(a => a.Role.StartsWith("texture ")).Select(a => a.FileName).Order());
        Assert.Contains(textured, a => a.Role == "matting (optional)");
        Assert.Equal(shape.Count + 4, textured.Count);
    }

    [Theory]
    [InlineData("front=x.png")]
    [InlineData("1=x.png")]
    [InlineData("left")]
    public void AnEntryThatIsNotASideAndAPathIsRejected(string entry) =>
        Assert.Throws<ArgumentException>(() => GenerationDispatch.LoadMeshViews(entry));

    [Fact]
    public void AMissingFileIsNamed() =>
        Assert.Throws<FileNotFoundException>(() => GenerationDispatch.LoadMeshViews($"right={Path.Combine(_folder, "none.png")}"));

    [Fact]
    public void PreprocessIsNoneOrAuto()
    {
        Assert.Equal(MeshPreprocess.None, GenerationDispatch.ParseMeshPreprocess(null));
        Assert.Equal(MeshPreprocess.Auto, GenerationDispatch.ParseMeshPreprocess("AUTO"));
        Assert.Throws<ArgumentException>(() => GenerationDispatch.ParseMeshPreprocess("1"));
        Assert.Throws<ArgumentException>(() => GenerationDispatch.ParseMeshPreprocess("crop"));
    }
}
