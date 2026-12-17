using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Runtime;
using HartsyInference.Core.Sparse;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Requests;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Geometry.Ops;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;
using HartsyInference.ThreeD.Pipelines.Requests;
using HartsyInference.ThreeD.Pipelines.Stages;
using HartsyInference.ThreeD.Sampling;

namespace HartsyInference.ThreeD.Pipelines;

/// <summary>Grog3D texture, opt-in: a reconstructed scene's mesh and its photos to a PBR-textured mesh. The mesh is voxelised in its own cube and encoded to a shape latent, the texture flow samples a
/// PBR latent over it, the shape decoder's subdivisions guide the PBR decoder, and the decoded voxels are baked onto the simplified, UV-unwrapped mesh (the release's <c>texture.py</c> and <c>bake.py</c>,
/// single cube). Stages load one after another and free the device between them.
/// <para>Non-commercial: Grog3D and VGGT-Omega are released under research-only licences; this code is for research use, not for a hosted service.</para></summary>
/// <remarks>The scene is read again from the photos (VGGT-Omega and DINOv3 at 512 x 512), not from a stage store: the points must be packed over the mesh's cube, not the scene's.</remarks>
public sealed class Grog3DTexturePipeline
{
    private readonly IBackend _backend;
    private readonly Grog3DModelFiles _files;
    private readonly Grog3DPipeline _scene;

    /// <exception cref="HartsyInferenceException">The folder has no texture flow, shape encoder or PBR decoder.</exception>
    public Grog3DTexturePipeline(IBackend backend, Grog3DModelFiles files)
    {
        _backend = backend ?? throw new ArgumentNullException(nameof(backend));
        _files = files ?? throw new ArgumentNullException(nameof(files));
        if (!files.HasTexture)
        {
            throw new HartsyInferenceException(
                $"The Grog3D folder has no texture: it needs {Grog3DModelFiles.TextureFlowFile}, {Grog3DModelFiles.ShapeEncoderFile} and the PBR decoder next to the geometry files.");
        }

        _scene = new Grog3DPipeline(backend, files);
    }

    /// <summary>A texture pipeline over a Grog3D model folder, or any file in it.</summary>
    public static Grog3DTexturePipeline LoadFromPath(IBackend backend, string path) => new(backend, Grog3DModelFiles.Resolve(path));

    /// <summary>Textures <paramref name="scene"/>'s repaired mesh with the colours of <paramref name="photos"/> (the same photos, in the same order, it was reconstructed from).</summary>
    /// <exception cref="ArgumentException">No photos, photos of different sizes, or a mesh without triangles.</exception>
    /// <exception cref="HartsyInferenceException">A stage fails, or the decoders disagree on the voxels.</exception>
    public Grog3DTextureResult Texture(
        IReadOnlyList<Grog3DPhoto> photos, Grog3DResult scene, Grog3DTextureOptions? options = null, Action<GenerationProgress>? onProgress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(photos);
        ArgumentNullException.ThrowIfNull(scene);
        options ??= new Grog3DTextureOptions();
        options.Validate();
        Grog3DPipeline.ValidatePhotos(photos);
        Mesh mesh = scene.Mesh;
        if (mesh.TriangleCount == 0)
        {
            throw new ArgumentException("The mesh has no triangles to texture.", nameof(scene));
        }

        cancellationToken.ThrowIfCancellationRequested();
        FlowSamplerParams sampler = options.Sampler();
        // One tick per packed set of points, per flow step, after the decode and after the bake (the conditioning stage does not tick).
        int total = sampler.Steps + 3;
        int done = 0, stageStep = 0, stageSteps = 1;
        string stage = MeshStageNames.TextureConditioning;
        long started = MonotonicClock.NowNs();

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

        SparseTensor? shape = null, pbr = null, voxels = null;
        Tensor? tokens = null, camera = null;
        try
        {
            // 1. the mesh's shape latent, in its own cube
            Begin(MeshStageNames.TextureConditioning, 1);
            OVoxelGrid grid;
            List<IDisposable> owned = [];
            try
            {
                using ShapeVaeEncoderStage encoder = ShapeVaeEncoderStage.LoadNextDcF16C32(_files.ShapeEncoder!, owned);
                Grog3DShapeCondition condition = new Grog3DShapeConditionStage(encoder).Encode(_backend, mesh.Vertices, mesh.Indices, cancellationToken);
                shape = condition.Latent;
                grid = condition.Grid;
            }
            finally
            {
                foreach (IDisposable loader in owned)
                {
                    loader.Dispose();
                }
            }

            options.Log?.Invoke($"shape latent over {shape.Count} cells of the {shape.Resolution}^3 lattice; mesh cube side {grid.Side:G6} at ({grid.Origin.X:G6}, {grid.Origin.Y:G6}, {grid.Origin.Z:G6})");
            Trellis2DeviceMemory.ReleaseAll(_backend);

            // 2. the photos again: camera tokens, square DINOv3 tokens, points packed over that cube
            (Grog3DScenePoints points, float[] cameraTokens) = _scene.SceneGeometry(photos, cancellationToken);
            Grog3DUnprojectedPoints raw = points.Unprojected ?? throw new HartsyInferenceException("The scene's points were not kept for packing.");
            Trellis2DeviceMemory.ReleaseAll(_backend);
            tokens = _scene.DinoTokens(photos, cancellationToken, square: true);
            camera = Grog3DPipeline.CameraTensor(cameraTokens, photos.Count);
            PaddedCube cube = new(grid.Origin.X, grid.Origin.Y, grid.Origin.Z, grid.Side);
            Grog3DPackedPoints packed = Grog3DPointPacker.Pack(raw.Points, raw.Confidence, raw.Rgb, cube, Grog3DRelease.GeometryResolution, cancellationToken: cancellationToken);
            Tick();
            Trellis2DeviceMemory.ReleaseAll(_backend, tokens, camera);

            // 3. the texture flow
            Begin(MeshStageNames.TextureFlow, sampler.Steps);
            pbr = new Grog3DTextureStage(_files.TextureFlow!).Sample(_backend, shape, tokens, camera, packed, options.Seed, sampler, _ => Tick(), cancellationToken);
            Trellis2DeviceMemory.ReleaseAll(_backend);

            // 4. the shape decoder's subdivisions guide the PBR decoder
            Begin(MeshStageNames.TextureDecode, 1);
            voxels = DecodePbr(shape, pbr, options, cancellationToken);
            Tick();
            Trellis2DeviceMemory.ReleaseAll(_backend);

            // 5. bake onto the simplified, unwrapped mesh in the unit cube
            Begin(MeshStageNames.TextureBake, 1);
            SparseAttributeVolume volume = Trellis2ImageTo3DPipeline.BuildVolume(voxels, Grog3DRelease.MeshResolution);
            Mesh unit = ToUnit(mesh, grid);
            PbrPostProcessOptions post = new()
            {
                TextureSize = options.TextureSize,
                DecimationTarget = options.BakeFaces,
                OpeningWidthRatio = 0,
                ChartConeHalfAngleDegrees = 90.0,
            };
            PbrPostProcessResult baked = PbrMeshPostProcessor.Process(unit, volume, PbrAttributeLayout.Default, post, cancellationToken);
            Tick();
            return new Grog3DTextureResult(FromUnit(baked.Mesh, grid), baked.Material, baked.CoveredTexels, baked.Warnings);
        }
        finally
        {
            shape?.Feats.Dispose();
            pbr?.Feats.Dispose();
            voxels?.Feats.Dispose();
            tokens?.Dispose();
            camera?.Dispose();
        }
    }

    // The shape latent de-standardised goes through the shape decoder, which records its subdivisions; the PBR decoder follows them on the PBR latent's cells.
    private SparseTensor DecodePbr(SparseTensor shape, SparseTensor pbr, Grog3DTextureOptions options, CancellationToken cancellationToken)
    {
        using ShapeVaeSubdivisions guides = new();
        using (Tensor feats = new(shape.Feats.Shape, DType.F32))
        {
            shape.Feats.AsReadOnlySpan<float>().CopyTo(feats.AsSpan<float>());
            Trellis2LatentNormalization.Denormalize(feats, Grog3DRelease.ShapeLatentMean, Grog3DRelease.ShapeLatentStd);
            SparseTensor latent = new(feats, shape.Coords, shape.Resolution);
            List<IDisposable> owned = [];
            try
            {
                using ShapeVaeDecoderStage decoder = ShapeVaeDecoderStage.LoadNextDcF16C32(_files.ShapeDecoder, owned);
                options.Log?.Invoke($"shape decoder over {latent.Count} cells, recording its subdivisions for the PBR decoder");
                _ = decoder.Decode(_backend, latent, guides);
            }
            finally
            {
                foreach (IDisposable loader in owned)
                {
                    loader.Dispose();
                }
            }
        }

        cancellationToken.ThrowIfCancellationRequested();
        for (int level = 0; level < guides.Count; level++)
        {
            _backend.OffloadActivation(guides.Level(level));
        }

        Trellis2DeviceMemory.ReleaseAll(_backend);
        using Trellis2TextureDecoderStage pbrDecoder = new(_files.TextureDecoder!);
        return pbrDecoder.Decode(_backend, pbr, guides);
    }

    // The scene mesh to the unit cube the volume lives in: the same scale and shift the release applies, so a vertex of the O-Voxel's cube lands in [-0.5, 0.5].
    internal static Mesh ToUnit(Mesh mesh, OVoxelGrid grid)
    {
        float[] vertices = new float[mesh.Vertices.Length];
        for (int i = 0; i < vertices.Length; i++)
        {
            vertices[i] = ((mesh.Vertices[i] - Origin(grid, i % 3)) / grid.Side) - 0.5f;
        }

        return new Mesh { Vertices = vertices, Indices = mesh.Indices };
    }

    // The baked mesh back to the scene's frame; a uniform scale and a shift leave the unit normals and the UVs as they are.
    internal static Mesh FromUnit(Mesh mesh, OVoxelGrid grid)
    {
        float[] vertices = new float[mesh.Vertices.Length];
        for (int i = 0; i < vertices.Length; i++)
        {
            vertices[i] = ((mesh.Vertices[i] + 0.5f) * grid.Side) + Origin(grid, i % 3);
        }

        return new Mesh { Vertices = vertices, Indices = mesh.Indices, Normals = mesh.Normals, Uvs = mesh.Uvs };
    }

    private static float Origin(OVoxelGrid grid, int axis) => axis == 0 ? grid.Origin.X : axis == 1 ? grid.Origin.Y : grid.Origin.Z;
}
