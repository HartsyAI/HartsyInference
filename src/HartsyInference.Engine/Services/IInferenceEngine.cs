using HartsyInference.Engine.Catalog;

namespace HartsyInference.Engine.Services;

/// <summary>The single in-process entry point for running inference: owns the compute backend and the loaded-model cache, and exposes one typed service per capability. A consumer (CLI, HTTP API, SwarmUI extension, direct library use) constructs one, calls the service it needs, and disposes it.</summary>
public interface IInferenceEngine : IDisposable
{
    /// <summary>The active backend selector (auto/cpu/cuda/vulkan).</summary>
    string BackendSelector { get; }

    /// <summary>Human-readable description of what the selector resolves to.</summary>
    string BackendDescription { get; }

    /// <summary>Switches the compute backend, disposing every loaded model bound to the old device.</summary>
    /// <exception cref="RecipeInUseException">An image or video pipeline is in use. The engine keeps its current backend.</exception>
    void SetBackend(string selector);

    /// <summary>Drops every loaded model across all modalities and returns their device memory, leaving the engine usable — the next request reloads. For a host's "free memory" control; <see cref="IDisposable.Dispose"/> is the full teardown that also releases the backend.</summary>
    void FreeMemory();

    /// <summary>Whether a handler is wired for <paramref name="modality"/>.</summary>
    bool IsSupported(Modality modality);

    /// <summary>Cache keys of every image/video recipe pipeline currently constructed and resident. Keys are the internal cache identity (checkpoint path + composition signature), not catalog ids — good enough to answer "what's loaded" for ops, not to look a model back up by name. Text/audio/vision loaded-state isn't tracked centrally yet; each of those services owns its loaded-model bookkeeping internally.</summary>
    IReadOnlyCollection<string> LoadedPipelineKeys { get; }

    /// <summary>Image generation (all diffusion families + composition features).</summary>
    IImagesService Images { get; }

    /// <summary>Video generation.</summary>
    IVideoService Video { get; }

    /// <summary>Checkpoint-aware video preflight; defaults to the video service when an external engine implementation has not exposed a separate planner.</summary>
    IVideoPlanningService VideoPlanning => Video as IVideoPlanningService
        ?? throw new NotSupportedException("This inference-engine implementation does not expose video planning.");

    /// <summary>Side-effect-free recipe queries: what each family defaults to and can do, for hosts that must not re-declare it.</summary>
    IRecipeCatalog Recipes { get; }

    /// <summary>Header-only VRAM estimation and per-device fit, for hosts that route requests across GPUs.</summary>
    IMemoryEstimationService MemoryEstimation =>
        throw new NotSupportedException("This inference-engine implementation does not expose memory estimation.");

    /// <summary>Chat / text generation, including the multimodal VLM path.</summary>
    ITextService Text { get; }

    /// <summary>Text-to-music generation.</summary>
    IMusicService Music { get; }

    /// <summary>The CPU score tools for the two-voice ABC dialect; they load no model.</summary>
    IScoreService Score => new ScoreService();

    /// <summary>Text-to-speech synthesis.</summary>
    ISpeechService Speech { get; }

    /// <summary>Speech-to-text transcription.</summary>
    ITranscribeService Transcribe { get; }

    /// <summary>Voice conversion.</summary>
    IVoiceConversionService VoiceConversion { get; }

    /// <summary>Audio effects: stem separation and enhancement.</summary>
    IFxService Fx { get; }

    /// <summary>Downloads a model's weights ahead of first use, for installers.</summary>
    IModelPrefetchService ModelPrefetch { get; }

    /// <summary>Vision: embed / detect / segment.</summary>
    IVisionService Vision { get; }

    /// <summary>Video/image restoration (SeedVR2).</summary>
    IRestoreService Restore { get; }

    /// <summary>3D mesh generation.</summary>
    IMeshService Mesh { get; }

    /// <summary>The files a 3D model needs and which are on disk; fetch them through <see cref="ModelPrefetch"/>.</summary>
    IMeshAssetService MeshAssets =>
        throw new NotSupportedException("This inference-engine implementation does not expose mesh asset status.");

    /// <summary>Which 3D pipelines are resident, and freeing them (a 3D model does not unload on its own).</summary>
    IMeshLifecycleService MeshLifecycle =>
        throw new NotSupportedException("This inference-engine implementation does not expose 3D lifecycle control.");

    /// <summary>The input preparation a 3D model applies (matte, framing, compositing), as an image a host can show.</summary>
    IMeshPreparationService MeshPreparation =>
        throw new NotSupportedException("This inference-engine implementation does not expose mesh image preparation.");

    /// <summary>Converting a 3D model file (glb, obj) to another format (glb, obj with its MTL and images, ply, stl), whichever model made it.</summary>
    IMeshConversionService MeshConversion =>
        throw new NotSupportedException("This inference-engine implementation does not expose mesh conversion.");

    /// <summary>Editing a 3D model file (decimate, fill holes, remove floaters, smooth, normals, recentre, rescale), whichever model made it.</summary>
    IMeshOperationService MeshOperations =>
        throw new NotSupportedException("This inference-engine implementation does not expose mesh operations.");

    /// <summary>A server-drawn picture of a model file (glb, obj, ply or splat ply), with no GPU, whichever model made it.</summary>
    IMeshThumbnailService MeshThumbnails =>
        throw new NotSupportedException("This inference-engine implementation does not expose mesh thumbnails.");

    /// <summary>3D preflight: what each 3D model accepts, and whether one request would run, without loading weights.</summary>
    IMeshPlanningService MeshPlanning =>
        throw new NotSupportedException("This inference-engine implementation does not expose mesh planning.");

    /// <summary>Duo conversations (talking-avatar video and audio replies to user turns).</summary>
    IDuoConversationService DuoConversations => throw new NotSupportedException("This inference-engine implementation does not host Duo conversations.");

    /// <summary>Interactive world sessions.</summary>
    IWorldService World { get; }

    /// <summary>Text-to-vector embeddings (RAG/semantic-search style dense sentence vectors).</summary>
    IEmbeddingService Embeddings { get; }

    /// <summary>Typed decisions over a state and a schema of questions (Cloudflare Clef).</summary>
    IDecisionService Decisions { get; }

    /// <summary>Brain-signal encoders: a recording to tokens (Universal Brain, EEG).</summary>
    ISignalService Signals { get; }

    /// <summary>Live music streams that take style changes while they run (Magenta RT).</summary>
    ILiveMusicService LiveMusic { get; }
}
