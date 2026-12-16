using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Requests;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines.Requests;
using HartsyInference.ThreeD.Pipelines.Stages;
using HartsyInference.ThreeD.Sampling;
using HartsyInference.Vision.VggtOmega;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>Grog3D: unposed photos of a scene to one mesh. VGGT-Omega predicts each photo's depth and camera, the points are packed per voxel of the two flows' lattices, DINOv3 tokens
/// condition both flows, the structure flow and its decoder pick the occupied cells, the geometry flow fills them with a shape latent that the shape decoder turns into a dual grid and
/// a mesh, and the repair closes and simplifies it. The release's single-cube run: no gravity frame, no point filters, no chunks, no texture.
/// <para>The stages load one after another and free the device between them, so the peak is the largest stage, not their sum (see <see cref="Grog3DMemoryPlan"/>). With a
/// <see cref="Grog3DOptions.Store"/> every stage keeps its result and a later run starts at the first stage without one.</para>
/// <para>Non-commercial: Grog3D and VGGT-Omega are released under research-only licences; this code is for research use, not for a hosted service.</para></summary>
public sealed class Grog3DPipeline
{
    private const int DinoResolution = 512;
    private const double Gib = 1024.0 * 1024 * 1024;

    private readonly IBackend _backend;
    private readonly Grog3DModelFiles _files;

    /// <summary>A pipeline over the model files; nothing is read until <see cref="Reconstruct"/>.</summary>
    public Grog3DPipeline(IBackend backend, Grog3DModelFiles files)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _files = files ?? throw new ArgumentNullException(nameof(files));
    }

    /// <summary>A pipeline over a Grog3D model folder, or any file in it.</summary>
    public static Grog3DPipeline LoadFromPath(IBackend backend, string path) => new(backend, Grog3DModelFiles.Resolve(path));

    /// <summary>Reconstructs the scene of <paramref name="photos"/> (the first is the reference view). A stage whose result is in <see cref="Grog3DOptions.Store"/> is read, not run.</summary>
    /// <exception cref="ArgumentException">No photos, photos of different sizes, or no confident pixel; a stored structure of another seed.</exception>
    /// <exception cref="HartsyInferenceException">The sampled structure or the decoded shape is empty, a stage file is missing or damaged, or a shape-decoder level needs more memory than the device has left.</exception>
    public Grog3DResult Reconstruct(
        IReadOnlyList<Grog3DPhoto> photos, Grog3DOptions? options = null, Action<GenerationProgress>? onProgress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(photos);
        options ??= new Grog3DOptions();
        Grog3DStageStore? store = options.Store;
        FlowSamplerParams structureParams = options.StructureSampler(), geometryParams = options.GeometrySampler();

        bool haveGeometry = store?.Has(Grog3DStageStore.Geometry) == true;
        bool haveStructure = store?.Has(Grog3DStageStore.Structure) == true;
        bool haveScene = store is not null && store.Has(Grog3DStageStore.Scene) && store.Has(Grog3DStageStore.Tokens) && store.Has(Grog3DStageStore.Meta);
        bool runGeometry = !haveGeometry, runStructure = runGeometry && !haveStructure, computeScene = runGeometry && !haveScene;
        if (store is not null && !computeScene && !store.Has(Grog3DStageStore.Meta))
        {
            throw new HartsyInferenceException($"The stage store '{store.Folder}' holds a later stage but not the scene's meta file; start from the photos in an empty folder.");
        }

        if (computeScene)
        {
            ValidatePhotos(photos);
            if (haveStructure)
            {
                throw new HartsyInferenceException($"The stage store '{store!.Folder}' holds a sampled structure but no scene: it belongs to another run; use an empty folder.");
            }
        }

        int total = (computeScene ? 2 : 0) + (runStructure ? structureParams.Steps + 1 : 0) + (runGeometry ? geometryParams.Steps : 0) + 2 + (options.Repair ? 1 : 0);
        int done = 0;
        long started = MonotonicClock.NowNs();
        string stage = MeshStageNames.SceneGeometry;
        int stageStep = 0, stageSteps = 1;

        void Begin(string name, int steps)
        {
            stage = name;
            stageStep = 0;
            stageSteps = steps;
        }

        void Tick()
        {
            done++;
            stageStep++;
            onProgress?.Invoke(new GenerationProgress(done, total, (MonotonicClock.NowNs() - started) / 1e6) { Stage = stage, StageStep = stageStep, StageSteps = stageSteps });
        }

        Grog3DSceneNoise noise = new(options.Seed);
        Grog3DSceneMeta meta;
        int[] cells = [];
        SparseTensor latent;
        if (runGeometry)
        {
            Tensor tokens, camera;
            Grog3DPackedPoints structurePoints, geometryPoints;
            if (computeScene)
            {
                Begin(MeshStageNames.SceneGeometry, 1);
                (Grog3DScenePoints points, float[] cameraTokens) = SceneGeometry(photos, cancellationToken);
                Tick();
                Trellis2DeviceMemory.ReleaseAll(_backend);

                Begin(MeshStageNames.ImageConditioning, 1);
                tokens = DinoTokens(photos, cancellationToken);
                camera = CameraTensor(cameraTokens, photos.Count);
                Tick();
                meta = new Grog3DSceneMeta(points.Cube, photos.Count, points.ConfidentPoints, options.Seed);
                structurePoints = points.Structure;
                geometryPoints = points.Geometry;
                store?.SaveScene(meta, points, cameraTokens, tokens);
            }
            else
            {
                (meta, structurePoints, geometryPoints, tokens, camera) = store!.LoadScene();
                options.Log?.Invoke($"scene, DINOv3 tokens and camera tokens taken from {store!.Folder}");
            }

            using Tensor tokensOwner = tokens, cameraOwner = camera;
            if (haveStructure && meta.Seed != options.Seed)
            {
                throw new ArgumentException($"The stored structure was sampled with seed {meta.Seed}, not {options.Seed}; use an empty folder or the same seed.", nameof(options));
            }

            Trellis2DeviceMemory.ReleaseAll(_backend, tokens, camera);
            Grog3DSceneInput scene = new(tokens, camera, structurePoints, geometryPoints);
            if (runStructure)
            {
                Begin(MeshStageNames.StructureFlow, structureParams.Steps);
                float[]? sampled = null;
                using (Grog3DStructureStage structure = Grog3DStructureStage.Load(_files.StructureFlow, _files.StructureDecoder))
                {
                    cells = structure.Sample(_backend, scene, noise, structureParams, _ => Tick(), cancellationToken, onLatent: latentTensor => sampled = latentTensor.AsReadOnlySpan<float>().ToArray());
                }

                store?.SaveStructure(sampled!, cells);
                Begin(MeshStageNames.StructureDecode, 1);
                Tick();
                Trellis2DeviceMemory.ReleaseAll(_backend, tokens, camera);
            }
            else
            {
                cells = store!.LoadCells();
                options.Log?.Invoke($"structure ({cells.Length / 4} occupied cells) taken from {store!.Folder}");
            }

            Begin(MeshStageNames.ShapeFlow512, geometryParams.Steps);
            latent = new Grog3DGeometryStage(_files.GeometryFlow).Sample(_backend, scene, cells, noise, geometryParams, _ => Tick(), cancellationToken);
            Trellis2DeviceMemory.ReleaseAll(_backend);
            store?.SaveGeometry(latent);
        }
        else
        {
            meta = store!.LoadMeta();
            latent = store!.LoadGeometry();
            options.Log?.Invoke($"shape latent ({latent.Count} cells) taken from {store!.Folder}");
        }

        int geometryCells = latent.Count;
        Begin(MeshStageNames.ShapeDecode, 1);
        DualGridField field;
        List<IDisposable> owned = [];
        try
        {
            using ShapeVaeDecoderStage decoder = ShapeVaeDecoderStage.LoadNextDcF16C32(_files.ShapeDecoder, owned);
            try
            {
                LogDecodeProjection(options, geometryCells);
                field = decoder.Decode(_backend, latent, level => CheckLevel(level, options));
            }
            finally
            {
                latent.Feats.Dispose();
            }
        }
        finally
        {
            foreach (IDisposable loader in owned)
            {
                loader.Dispose();
            }
        }

        Tick();
        Trellis2DeviceMemory.ReleaseAll(_backend);
        cancellationToken.ThrowIfCancellationRequested();

        Begin(MeshStageNames.MeshExtraction, 1);
        SceneGrid grid = new() { Resolution = Grog3DRelease.MeshResolution, Origin = new System.Numerics.Vector3(-0.5f), VoxelSize = 1f / Grog3DRelease.MeshResolution };
        Mesh decoded = new DualGridMesherStage().Extract(field, grid);
        if (decoded.TriangleCount == 0)
        {
            throw new HartsyInferenceException("The decoded shape holds no surface. Try another seed or photos with more overlap.");
        }

        Tick();
        Mesh result = decoded;
        if (options.Repair)
        {
            Begin(MeshStageNames.MeshRepair, 1);
            result = Grog3DMeshRepair.Repair(decoded, Grog3DRelease.MeshResolution, options.TargetFaces, cancellationToken: cancellationToken);
            Tick();
        }

        Mesh raw = ToScene(decoded, meta.Cube);
        return new Grog3DResult(ReferenceEquals(result, decoded) ? raw : ToScene(result, meta.Cube), raw, meta.Cube, meta.Views, meta.ConfidentPoints, geometryCells);
    }

    // The projection of the decoder's later levels from the cells of the first: a surface grows 4x per doubling of the grid, a volume 8x. Measured counts replace it level by level in CheckLevel.
    private static void LogDecodeProjection(Grog3DOptions options, int cells)
    {
        if (options.Log is null)
        {
            return;
        }

        ShapeVaeDecoderConfig config = ShapeVaeConfig.NextDcF16C32.Decoder;
        options.Log($"shape decoder over {cells} cells of the {Grog3DRelease.GeometryResolution}^3 lattice, projected if each level holds 4x (surface) the voxels of the one before:\n"
            + ShapeVaeMemory.Describe(ShapeVaeMemory.Project(config, cells, Grog3DRelease.GeometryResolution, 4)));
        options.Log("and 8x (volume, the hard bound):\n" + ShapeVaeMemory.Describe(ShapeVaeMemory.Project(config, cells, Grog3DRelease.GeometryResolution, 8)));
    }

    // Before a level runs its voxels are known: print them with the level's bound and the memory the device has left, and stop with a message when the bound does not fit.
    private void CheckLevel(ShapeVaeLevel level, Grog3DOptions options)
    {
        long bound = ShapeVaeMemory.LevelUpperBound(level);
        long available = _backend.GetDeviceMemoryUsage().AvailableBytes;
        options.Log?.Invoke($"shape decoder level {level.Level}: {level.Resolution}^3 grid, {level.Voxels} voxels x {level.Channels} channels, {level.Blocks} blocks, upper bound {bound / Gib:F2} GB, "
            + (available > 0 ? $"{available / Gib:F2} GB available" : "device memory not reported"));
        if (options.CheckDecodeMemory && !ShapeVaeMemory.Fits(level, available))
        {
            string keep = options.Store is null ? "" : $" The stage files in '{options.Store.Folder}' hold everything before the decode, so a card with more memory can start at this stage.";
            throw new HartsyInferenceException(
                $"The shape decoder's level {level.Level} ({level.Resolution}^3 grid, {level.Voxels} voxels of {level.Channels} channels) needs up to {bound / Gib:F1} GB and the device has {available / Gib:F1} GB available; "
                + $"this scene is larger than this card's decoder can take.{keep}");
        }
    }

    private (Grog3DScenePoints Points, float[] CameraTokens) SceneGeometry(IReadOnlyList<Grog3DPhoto> photos, CancellationToken cancellationToken)
    {
        int width = VggtOmegaPixels.ResizedWidth(photos[0].Width, photos[0].Height), height = VggtOmegaPixels.Height;
        float[] pixels = new float[(long)photos.Count * 3 * height * width];
        for (int v = 0; v < photos.Count; v++)
        {
            VggtOmegaPixels.Prepare(photos[v].Rgb, photos[v].Width, photos[v].Height).CopyTo(pixels, (long)v * 3 * height * width);
        }

        using Tensor input = new(new TensorShape(photos.Count, 3, height, width), DType.F32);
        pixels.CopyTo(input.AsSpan<float>());
        VggtOmegaPrediction prediction;
        using (VggtOmegaModel model = VggtOmegaModel.Load(_files.Vggt))
        {
            prediction = model.Predict(_backend, input, cancellationToken);
        }

        return (Grog3DScenePoints.Build(prediction, pixels, cancellationToken), prediction.CameraTokens);
    }

    private Tensor DinoTokens(IReadOnlyList<Grog3DPhoto> photos, CancellationToken cancellationToken)
    {
        int width = VggtOmegaPixels.ResizedWidth(photos[0].Width, photos[0].Height), height = VggtOmegaPixels.Height;
        using Dinov3ImageConditioner dino = Dinov3ImageConditioner.Load(_files.Dino, DinoResolution);
        Tensor[] weights = [.. dino.EnumerateWeights()];
        _backend.PreloadWeights(weights);
        Tensor? result = null;
        try
        {
            for (int v = 0; v < photos.Count; v++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                using Tensor view = dino.EncodeView(_backend, photos[v].Rgb, photos[v].Width, photos[v].Height, width, height);
                result ??= new Tensor(new TensorShape(photos.Count, view.Shape[1], view.Shape[2]), DType.F32);
                view.AsReadOnlySpan<float>().CopyTo(result.AsSpan<float>().Slice(v * (int)view.Shape[1] * (int)view.Shape[2]));
            }

            return result!;
        }
        catch
        {
            result?.Dispose();
            throw;
        }
        finally
        {
            _backend.FreeWeights(weights);
        }
    }

    internal static Tensor CameraTensor(float[] cameraTokens, int views)
    {
        Tensor camera = new(new TensorShape(views, cameraTokens.Length / views), DType.F32);
        cameraTokens.CopyTo(camera.AsSpan<float>());
        return camera;
    }

    // The decoder's vertices are in [-0.5, 0.5]^3 of the cube; the scene's are in the first camera's frame.
    private static Mesh ToScene(Mesh mesh, PaddedCube cube)
    {
        float[] vertices = new float[mesh.Vertices.Length];
        for (int i = 0; i < vertices.Length; i++)
        {
            vertices[i] = (float)((mesh.Vertices[i] + 0.5) * cube.Side + cube.Lo(i % 3));
        }

        return new Mesh { Vertices = vertices, Indices = mesh.Indices };
    }

    private static void ValidatePhotos(IReadOnlyList<Grog3DPhoto> photos)
    {
        ArgumentNullException.ThrowIfNull(photos);
        if (photos.Count == 0)
        {
            throw new ArgumentException("Grog3D needs at least one photo.", nameof(photos));
        }

        foreach (Grog3DPhoto photo in photos)
        {
            if (photo.Width <= 0 || photo.Height <= 0 || photo.Rgb is null || photo.Rgb.Length != photo.Width * photo.Height * 3)
            {
                throw new ArgumentException("Every photo needs RGB24 pixels that fit its size.", nameof(photos));
            }

            if (photo.Width != photos[0].Width || photo.Height != photos[0].Height)
            {
                throw new ArgumentException("All photos of a scene must have the same size.", nameof(photos));
            }
        }
    }
}
