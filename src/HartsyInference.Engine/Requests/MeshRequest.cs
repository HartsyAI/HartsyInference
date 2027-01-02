using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;

namespace HartsyInference.Engine.Requests;

/// <summary>Native 3D-mesh request: text- or image-to-3D.</summary>
public sealed record MeshRequest
{
    /// <summary>The text prompt; may be empty for pure image-to-3D.</summary>
    public string Prompt { get; init; } = "";

    /// <summary>Input image for image-to-3D; null for text-to-3D and for scene models.</summary>
    public ImageData? Image { get; init; }

    /// <summary>Extra pictures of the subject from its left, back and right, each side at most once, alongside the front picture in <see cref="Image"/>.
    /// Hunyuan3D-2mv (<c>hunyuan3d-mv</c>) builds the shape from all of them; Hunyuan3D Paint bakes each onto the surfaces its camera sees. Null or empty
    /// for one picture; every other model rejects them.</summary>
    public IReadOnlyList<MeshViewImage>? Views { get; init; }

    /// <summary>Input triangle scene for scene-decomposition models (cola3d); null for image models.</summary>
    public SceneMeshData? SceneMesh { get; init; }

    /// <summary>Objects to extract from <see cref="SceneMesh"/>; null runs free queries. Scene models only.</summary>
    public SceneMeshPrompt? ScenePrompt { get; init; }

    /// <summary>Hunyuan3D-Omni: the control signal that goes with <see cref="Image"/> (a point cloud, voxels, a bounding box or a skeleton). Required by that model and rejected by every other.</summary>
    public MeshControl? Control { get; init; }

    /// <summary>Number of generation steps; 0 uses the model default.</summary>
    public int Steps { get; init; }

    /// <summary>Grid / voxel resolution; 0 uses the model default (cola3d: 256, or 1024 for a point prompt; trellis2: the final dual-grid resolution, 512, 1024 or 1536, default 1024; pixal3d: the same without 512; any other value is rejected before a checkpoint loads).</summary>
    public int GridResolution { get; init; }

    /// <summary>pixal3d: the photo's horizontal field of view in radians, in (0, pi/2); null uses upstream's default of 0.8576 (about 49 degrees).
    /// Upstream estimates it with MoGe, which is not ported, so a photo with strong perspective needs it set. Other models reject a value.</summary>
    public double? FieldOfViewRadians { get; init; }

    /// <summary>RNG seed; negative means a random seed.</summary>
    public long Seed { get; init; } = -1;

    /// <summary>Number of samples (seeds Seed, Seed + 1, ...). Only HairDeck reads it; other models reject any value but 1.</summary>
    public int Samples { get; init; } = 1;

    /// <summary>HairDeck: colour the cards with the colour model. Null keeps the model default; other models reject a value.</summary>
    public bool? Colors { get; init; }

    /// <summary>HairDeck: also generate spring-bone chains. Null keeps the model default; other models reject a value.</summary>
    public bool? Chains { get; init; }

    /// <summary>HairDeck: rigged output, skinned to the spring chains with head-motion clips; needs chains (the default). Other models reject it.</summary>
    public bool Rigged { get; init; }

    /// <summary>TRELLIS.2: also generate the PBR texture (base color, metallic, roughness) and return a textured GLB. It needs the texture
    /// checkpoints beside the shape ones; without them the request fails before any stage runs. Other models reject it.</summary>
    public bool Texture { get; init; }

    /// <summary>TRELLIS.2 with <see cref="Texture"/>: baked texture edge in texels, 16 to 8192; 0 uses 2048. Other models reject a value.</summary>
    public int TextureSize { get; init; }

    /// <summary>Target face count before texture baking in TRELLIS.2 and Pixal3D.
    /// Zero uses the pipeline default. A positive value requires <see cref="Texture"/>.</summary>
    public int DecimationTarget { get; init; }

    /// <summary>TRELLIS.2 and Pixal3D with <see cref="Texture"/>: rebuild the surface as a closed shell on the final grid before the texture is baked (upstream's <c>remesh=True</c>, narrow-band dual contouring on the CPU). It closes the holes and folds of the raw surface, so the atlas holds far fewer charts; it costs about 10 seconds and 3.6 GiB of host memory at 512 (more at 1024), thickens thin features by a voxel, and needs a grid of 512 or 1024. Null (the default) takes the model's choice: on for a textured TRELLIS.2 or Pixal3D request at a grid of 512 or 1024, off at 1536 and for shape-only output; false turns it off, true forces it (and fails at 1536 or without <see cref="Texture"/>). Other models reject true.</summary>
    public bool? Remesh { get; init; }

    /// <summary>SAM 3D Objects: return a triangle mesh (a geometry-only GLB, from the mesh decoder and FlexiCubes at the 256 grid; the decoder's vertex colours are noisy, so they are not written) instead of Gaussian splats (a PLY). It needs <c>slat_decoder_mesh.safetensors</c> beside the other checkpoints. Other models reject it.</summary>
    public bool Mesh { get; init; }

    /// <summary>Idol: classifier-free guidance strength <c>w</c> of the sampler (<c>(1 + w)·v(cond) − w·v(zeros)</c>); null takes the model's 3, 0 runs the conditional pass alone. Other models reject a value.</summary>
    public double? Guidance { get; init; }

    /// <summary>Budget3D: the fraction of Idol's 8192 latent tokens the denoiser runs on, 0.0625 to 1 (1 is Idol's dense layout, smaller is faster and coarser); null takes 1. Snapped to a token count the octree can realise. Other models reject a value.</summary>
    public double? TokenBudget { get; init; }

    /// <summary>Idol: Gaussians to write, 32,768 to 1,048,576 in multiples of 32; 0 takes 262,144. Other models reject a value.</summary>
    public int SplatCount { get; init; }

    /// <summary>Idol: how tightly the picture is cropped around the object, <see cref="MeshFraming.Object"/> (default) for renders and generated pictures, <see cref="MeshFraming.Photo"/> for photographs. Other models reject <see cref="MeshFraming.Photo"/>.</summary>
    public MeshFraming Framing { get; init; }

    /// <summary>Input image preparation: <see cref="MeshPreprocess.None"/> (default) uses the image as given, <see cref="MeshPreprocess.Auto"/> mattes and frames it for the model. Models that prepare their own input ignore it.</summary>
    public MeshPreprocess Preprocess { get; init; }

    /// <summary>Also return <see cref="MeshResult.Preview"/>, a copy decimated to about this many triangles for a viewer; 0 (default) returns none. Glb results only.</summary>
    public int PreviewTriangles { get; init; }

    /// <summary>The frame to return a glb in: <see cref="MeshFrame.Native"/> (default) keeps the model's own, <see cref="MeshFrame.GltfYUpMetres"/> normalises it. Splat results are not changed.</summary>
    public MeshFrame Frame { get; init; }

    /// <summary>A named bundle of quality settings: <see cref="MeshQuality.Default"/> keeps the model's defaults, <see cref="MeshQuality.High"/> and <see cref="MeshQuality.Max"/> fill <see cref="Steps"/>, <see cref="GridResolution"/> and <see cref="TextureSize"/> where the request leaves them at 0 (the model's descriptor lists the values). A model with no preset rejects both.</summary>
    public MeshQuality Quality { get; init; }

    /// <summary>Per-request admission limits within the engine policy.</summary>
    public Planning.Memory.MemoryPolicy? Memory { get; init; }

    /// <summary>Per-request VRAM lever overrides; null follows the backend's policy.</summary>
    public VramOverrides? Vram { get; init; }

    /// <summary>Per-request engine settings (profile + individual overrides); null keeps the machine's configuration.</summary>
    public RequestSettings? Settings { get; init; }
}
