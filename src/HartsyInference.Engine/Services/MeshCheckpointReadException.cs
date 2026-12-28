using HartsyInference.Core.Exceptions;

namespace HartsyInference.Engine.Services;

/// <summary>Keeps checkpoint paths and raw config values out of client-facing mesh diagnostics.</summary>
internal sealed class MeshCheckpointReadException(Exception cause, bool p3Sam = false, bool idol = false) : HartsyInferenceException(
    idol ? "Cannot read the Idol conditioning checkpoint. Check the DINOv3 and FLUX.2 VAE files."
        : p3Sam ? "Cannot read the P3-SAM checkpoint. Check that p3sam.safetensors is readable, complete and supported."
        : "Cannot read the Hunyuan3D checkpoint. Check that its safetensors files and config.yaml are readable, complete and supported.", cause);
