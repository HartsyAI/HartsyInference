using HartsyInference.Core.Exceptions;

namespace HartsyInference.Engine.Services;

/// <summary>Keeps checkpoint paths and raw config values out of client-facing mesh diagnostics.</summary>
internal sealed class MeshCheckpointReadException(Exception cause, bool p3Sam = false) : HartsyInferenceException(
    p3Sam ? "Cannot read the P3-SAM checkpoint. Check that p3sam.safetensors is readable, complete and supported."
        : "Cannot read the Hunyuan3D checkpoint. Check that its safetensors files and config.yaml are readable, complete and supported.", cause);
