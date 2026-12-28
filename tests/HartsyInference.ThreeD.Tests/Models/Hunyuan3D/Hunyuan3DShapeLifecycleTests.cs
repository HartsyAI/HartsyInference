using System.Reflection;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ThreeD.Models.Hunyuan3D;
using HartsyInference.ThreeD.Pipelines;
using HartsyInference.Vision.Dinov2;

namespace HartsyInference.ThreeD.Tests.Models.Hunyuan3D;

public sealed class Hunyuan3DShapeLifecycleTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("hartsy-shape-");
    private static Dinov2Preset Preset => Dinov2Preset.Large with { NumLayers = 0 };
    private static Hunyuan3DConfig Config => Hunyuan3DConfig.Hunyuan3D2 with
    {
        DepthDouble = 0, DepthSingle = 0, VaeDepth = 0, VaeWidth = 4, VaeNumHeads = 1, GeoLnPost = false,
    };

    public void Dispose() => _root.Delete(recursive: true);

    [Fact]
    public void ResolutionUsesTheFirstOrdinalShardAndRequiresBothFlashFiles()
    {
        string a = _root.CreateSubdirectory("A").FullName;
        string last = Path.Combine(_root.FullName, "b.safetensors");
        string first = Path.Combine(a, "c.safetensors");
        File.WriteAllBytes(last, [1]);
        File.WriteAllBytes(first, [1]);
        Hunyuan3DShapeFiles files = Hunyuan3DShapeFiles.Resolve(_root.FullName);
        Assert.Equal(new[] { first, last }, files.Files);
        Assert.Equal(Path.Combine(a, "config.yaml"), files.ConfigPath);
        Assert.Equal(Hunyuan3DConfig.Hunyuan3D2, files.ReadConfig());
        Assert.Null(files.VaeFile);
        Assert.Throws<FileNotFoundException>(() => Hunyuan3DShapeFiles.Resolve(first, a));
        File.WriteAllText(Path.Combine(a, "config.yaml"), "");
        Assert.Throws<FileNotFoundException>(() => Hunyuan3DShapeFiles.Resolve(first, a));
    }

    [Fact]
    public void ComponentPrefixesResolveBeforeStrippingTheOuterConditioner()
    {
        using Tensor dino = new(new TensorShape(1), DType.F32);
        using Tensor vae = new(new TensorShape(1), DType.F32);
        using Tensor dit = new(new TensorShape(1), DType.F32);
        Hunyuan3DCheckpointConverter.ConvertedWeights weights = Hunyuan3DCheckpointConverter.Convert(
            new Dictionary<string, Tensor>
            {
                ["conditioner.main_image_encoder.model.layer"] = dino,
                ["shape_model.layer"] = vae,
                ["layer"] = dit,
            });
        Assert.Same(dino, weights.Dinov2["layer"]);
        Assert.Same(vae, weights.ShapeVae["layer"]);
        Assert.Same(dit, weights.Dit["layer"]);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void MalformedShardReleasesItsMappingAndEveryEarlierMapping(bool flash)
    {
        string model = SaveModel();
        string broken = Path.Combine(_root.FullName, flash ? "model.fp16.safetensors" : "z.safetensors");
        File.WriteAllBytes(broken, [1, 2, 3]);
        if (flash) File.WriteAllText(Path.Combine(_root.FullName, "config.yaml"), "");
        using CpuBackend backend = new();
        HartsyInferenceException failure = Assert.Throws<HartsyInferenceException>(() =>
            Hunyuan3DShapePipeline.LoadFromPath(backend, flash ? model : _root.FullName, Config, Preset, flash ? _root.FullName : null));
        Assert.Contains("too small", failure.Message);
        using FileStream one = File.Open(model, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
        using FileStream two = File.Open(broken, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    [Fact]
    public void OnlyTheCastAndSplitCopiesAreOwnedAndReleased()
    {
        string model = SaveModel();
        Hunyuan3DShapeFiles selected = Hunyuan3DShapeFiles.Resolve(_root.FullName);
        File.WriteAllBytes(Path.Combine(_root.FullName, "later.safetensors"), [1]);
        using CpuBackend backend = new();
        using Hunyuan3DShapePipeline pipeline = Hunyuan3DShapePipeline.LoadFromFiles(backend, selected, Config, Preset);
        Tensor[] copies = [.. pipeline.OwnedWeights()];
        // DINO, Flux and VAE each read a half scalar. The unused half keys and the mapped F32
        // tensors need no copy. Only the two split KV destinations remain from the half matrix.
        Assert.Equal(5, copies.Length);
        Assert.Equal(35L, copies.Sum(t => t.ElementCount));
        Assert.All(copies, tensor => Assert.Equal(DType.F32, tensor.DType));
        pipeline.Dispose();
        Assert.Empty(pipeline.OwnedWeights());
        Assert.All(copies, tensor => Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsReadOnlySpan<float>()[0]; }));
        using FileStream exclusive = File.Open(model, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    [Fact]
    public void MissingFluxBiasAfterFirstMlpCastKeepsOriginalErrorAndReleasesMapping()
    {
        string model = SaveModel(partialBlock: true);
        using CpuBackend backend = new();
        KeyNotFoundException failure = Assert.Throws<KeyNotFoundException>(() =>
            Hunyuan3DShapePipeline.LoadFromPath(backend, model, Config with { DepthDouble = 1 }, Preset));
        Assert.Contains("double_blocks.0.img_mlp.0.bias", failure.Message);
        using FileStream exclusive = File.Open(model, FileMode.Open, FileAccess.ReadWrite, FileShare.None);
    }

    public class FailingBackend : DispatchProxy
    {
        public int Releases { get; private set; }
        public Action<string, object?[]?>? OnCall { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            string method = targetMethod!.Name;
            if (method == nameof(IBackend.FreeWeights)) Releases++;
            if (OnCall is not null) OnCall(method, args);
            else
            {
                if (method == nameof(IBackend.PreloadWeights)) throw new InvalidOperationException("preload failed");
                if (method == nameof(IBackend.FreeWeights)) throw new InvalidOperationException("cleanup failed");
            }
            return targetMethod.ReturnType == typeof(void) || !targetMethod.ReturnType.IsValueType
                ? null : Activator.CreateInstance(targetMethod.ReturnType);
        }
    }

    private sealed class RecordingDit : IHunyuan3DDenoiser
    {
        internal Tensor? Latents { get; private set; }
        internal List<Tensor> Velocities { get; } = [];
        internal bool Invalidated { get; private set; }
        internal bool FailReset { get; init; }

        public IEnumerable<Tensor> EnumerateWeights() => [];
        public Tensor Forward(IBackend backend, Tensor latent, Tensor cond, float timestep, float? guidance = null)
        {
            Latents = latent;
            Tensor velocity = new(latent.Shape, DType.F32);
            Velocities.Add(velocity);
            return velocity;
        }

        public void InvalidateStepGraph(IBackend backend)
        {
            Invalidated = true;
            if (FailReset) throw new InvalidOperationException("graph reset failed");
        }
    }

    private static void AssertDisposed(Tensor tensor) =>
        Assert.Throws<ObjectDisposedException>(() => { _ = tensor.AsReadOnlySpan<float>(); });

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void DenoiserCleanupAttemptsEveryReleaseAndPreservesTheFirstFailure(bool cancel)
    {
        IBackend backend = DispatchProxy.Create<IBackend, FailingBackend>();
        FailingBackend calls = (FailingBackend)backend;
        using CancellationTokenSource stop = new();
        RecordingDit dit = new() { FailReset = true };
        calls.OnCall = (method, _) =>
        {
            if (method == nameof(IBackend.Sync) && stop.IsCancellationRequested) throw new InvalidOperationException("sync failed");
            if (method == nameof(IBackend.FreeWeights)) throw new InvalidOperationException("free failed");
        };
        using Hunyuan3DShapePipeline pipeline = new(backend, new Dinov2VisionEncoder(Preset), dit, new Hunyuan3DShapeVae(Config), Config);
        Tensor cond = new(new TensorShape(1, 1, 4), DType.F32), uncond = new(cond.Shape, DType.F32);
        if (cancel) cond.SetGpuBinding(1, () => { }, () => throw new InvalidOperationException("condition cleanup failed"));
        void Run() => pipeline.SampleConditioned(() => new(cond, uncond), 42, 2, 1, 8, 0,
            _ => { if (cancel) stop.Cancel(); }, stop.Token);

        if (cancel) Assert.Equal(stop.Token, Assert.Throws<OperationCanceledException>(Run).CancellationToken);
        else Assert.Equal("graph reset failed", Assert.Throws<InvalidOperationException>(Run).Message);
        Assert.True(dit.Invalidated);
        Assert.Equal(1, calls.Releases);
        AssertDisposed(cond);
        AssertDisposed(uncond);
        AssertDisposed(dit.Latents!);
        Assert.All(dit.Velocities, AssertDisposed);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void FailedScaleOrVaePreloadReleasesBothLatents(bool failScale)
    {
        IBackend backend = DispatchProxy.Create<IBackend, FailingBackend>();
        FailingBackend calls = (FailingBackend)backend;
        RecordingDit dit = new();
        Tensor? scaled = null;
        calls.OnCall = (method, args) =>
        {
            if (method == nameof(IBackend.Scale))
            {
                scaled = (Tensor)args![0]!;
                if (failScale) throw new InvalidOperationException("scale failed");
            }
            if (scaled is not null && method == nameof(IBackend.PreloadWeights)) throw new InvalidOperationException("VAE preload failed");
            if (scaled is not null && method == nameof(IBackend.FreeWeights)) throw new InvalidOperationException("VAE cleanup failed");
        };
        using Hunyuan3DShapePipeline pipeline = new(backend, new Dinov2VisionEncoder(Preset), dit, new Hunyuan3DShapeVae(Config), Config);
        Tensor cond = new(new TensorShape(1, 1, 4), DType.F32);
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            pipeline.SampleConditioned(() => new(cond, null), 42, 1, 1, 8, 0, null));
        Assert.Equal(failScale ? "scale failed" : "VAE preload failed", error.Message);
        Assert.Equal(failScale ? 1 : 2, calls.Releases);
        AssertDisposed(cond);
        AssertDisposed(dit.Latents!);
        AssertDisposed(scaled!);
    }

    [Fact]
    public void FailedEulerStepDisposesBothVelocitiesWithoutHidingTheFailure()
    {
        IBackend backend = DispatchProxy.Create<IBackend, FailingBackend>();
        ((FailingBackend)backend).OnCall = (method, _) =>
        {
            if (method == nameof(IBackend.GuidedEulerStep)) throw new InvalidOperationException("Euler step failed");
        };
        using Tensor latents = new(new TensorShape(1), DType.F32);
        Tensor cond = new(latents.Shape, DType.F32), uncond = new(latents.Shape, DType.F32);
        cond.SetGpuBinding(1, () => { }, () => throw new InvalidOperationException("velocity cleanup failed"));
        InvalidOperationException error = Assert.Throws<InvalidOperationException>(() =>
            Hunyuan3DShapePipeline.Integrate(backend, latents, [0f, 1f], (_, _) => cond, (_, _) => uncond, 1));
        Assert.Equal("Euler step failed", error.Message);
        AssertDisposed(cond);
        AssertDisposed(uncond);
    }

    [Fact]
    public void FailedDinoPreloadReleasesDeviceWeightsAndPreservesInjectedWeights()
    {
        IBackend backend = DispatchProxy.Create<IBackend, FailingBackend>();
        using Tensor supplied = new(new TensorShape(1), DType.F32);
        Dinov2VisionEncoder dino = new(Preset);
        dino.LoadWeights(DinoKeys.ToDictionary(key => key, _ => supplied));
        using Hunyuan3DShapePipeline pipeline = new(backend, dino, new Hunyuan3DDit(Config), new Hunyuan3DShapeVae(Config), Config);
        InvalidOperationException failure = Assert.Throws<InvalidOperationException>(() =>
            pipeline.Generate(new() { ImageRgb = [0, 0, 0], Width = 1, Height = 1, Seed = 42 }));
        Assert.Equal("preload failed", failure.Message);
        Assert.Equal(1, ((FailingBackend)backend).Releases);
        pipeline.Dispose();
        supplied.AsSpan<float>()[0] = 1f;
    }

    private static readonly string[] DinoKeys = ["embeddings.cls_token", "embeddings.position_embeddings",
        "embeddings.patch_embeddings.projection.weight", "embeddings.patch_embeddings.projection.bias", "layernorm.weight", "layernorm.bias"];

    // Load only, no forward pass. The geo decoder splits its real [2 * width, width] KV matrix.
    private string SaveModel(bool partialBlock = false)
    {
        using Tensor scalar = new(new TensorShape(1), DType.F32);
        using Tensor half = new(new TensorShape(1), DType.F16);
        using Tensor kv = new(new TensorShape(8, 4), DType.F16);
        Dictionary<string, Tensor> weights = DinoKeys.ToDictionary(name => "dino." + name, _ => scalar);
        weights["dino.embeddings.cls_token"] = half;
        const string cross = "vae.geo_decoder.cross_attn_decoder.";
        string[] pairs = ["latent_in", "cond_in", "time_in.in_layer", "time_in.out_layer", "final_layer.adaLN_modulation.1",
            "final_layer.linear", "vae.post_kl", "vae.geo_decoder.query_proj", "vae.geo_decoder.output_proj",
            cross + "ln_1", cross + "ln_2", cross + "ln_3", cross + "attn.c_proj", cross + "mlp.c_fc", cross + "mlp.c_proj"];
        foreach (string key in pairs) weights[key + ".weight"] = weights[key + ".bias"] = scalar;
        weights["latent_in.weight"] = weights["vae.post_kl.bias"] = half;
        weights["dino.unused"] = weights["unused"] = half;
        if (partialBlock)
        {
            foreach (string stream in new[] { "double_blocks.0.img", "double_blocks.0.txt" })
            {
                foreach (string suffix in new[] { "_mod.lin", "_attn.qkv", "_attn.proj" })
                    weights[stream + suffix + ".weight"] = weights[stream + suffix + ".bias"] = scalar;
                weights[stream + "_attn.norm.query_norm.scale"] = weights[stream + "_attn.norm.key_norm.scale"] = scalar;
            }
            weights["double_blocks.0.img_mlp.0.weight"] = half;
        }
        weights[cross + "attn.c_q.weight"] = scalar;
        weights[cross + "attn.c_kv.weight"] = kv;
        string model = Path.Combine(_root.FullName, "a.safetensors");
        SafeTensorsWriter.Save(model, weights);
        return model;
    }
}
