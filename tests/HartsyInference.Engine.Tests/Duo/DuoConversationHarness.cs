using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Duo;
using HartsyInference.Diffusion.Models.Vae;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Features.DuoIntent;
using HartsyInference.Engine.Recipes;
using HartsyInference.Engine.Recipes.Video;
using HartsyInference.Engine.Requests;
using HartsyInference.Engine.Services;
using HartsyInference.ModelAssets.Duo;

namespace HartsyInference.Engine.Tests.Duo;

/// <summary>Opens conversations on the tiny synthetic release for tests: a stand-in Intent whose decisions follow a script, the real tiny DiT with
/// its history, fake stream decoders (which can be made to fail), an optional recogniser and an optional memory-tracking device. Shared by the
/// session tests, the live-session tests and the live route's tests.</summary>
internal sealed class DuoConversationHarness : IDisposable
{
    public const int Width = DuoReleaseFixture.TextDim;

    public DuoReleaseFixture Release { get; } = new();

    public DuoReleaseFixture Distilled { get; } = new(distilled: true);

    public CpuBackend Cpu { get; } = new();

    public void Dispose()
    {
        Cpu.Dispose();
        Release.Dispose();
        Distilled.Dispose();
    }

    /// <param name="keep">Takes the pipeline instead of the session owning it, as the engine's cache keeps it past a conversation.</param>
    public DuoTestConversation Open(Func<int, int[]> script, IDuoUserSpeechTranscriber? asr = null, DuoTrackingDevice? device = null,
        Action<DuoRecipePipeline>? keep = null, bool distilled = false, int windowFrames = 51, (Tensor Video, Tensor Audio)? codecWeights = null,
        Func<CancellationToken, IDisposable>? acquire = null)
    {
        IBackend backend = device?.Backend ?? Cpu;
        DuoDecodeFailure failure = new();
        DuoCodecs codecs = DuoReleaseFixture.Codecs(DuoReleaseFixture.ReferenceEncoder());
        if (codecWeights is { } weights)
        {
            codecs = codecs with { VideoWeights = () => [weights.Video], AudioWeights = () => [weights.Audio] };
        }
        DuoRecipePipeline pipeline = new DuoRecipe(distilled).Build(
            new RecipeContext { CheckpointPath = (distilled ? Distilled : Release).Release, Backend = backend },
            (_, _) => codecs with
            {
                Video = b => new DuoVideoStreamDecoder(b,
                    window => failure.Fail ? throw new InvalidOperationException("injected decode failure") : Decoded(window)),
            });
        try
        {
            DuoConversationForward forward = new(Width) { Script = script };
            DuoIntentTokens tokens = DuoConversationFakes.Tokens();
            DuoIntentStream stream = new(forward, tokens, "<chunk_708>", "A tiny test assistant.", new DuoIntentStreamOptions(MaxNewTokens: 16));
            IDuoRealization realization = pipeline.OpenConversation(new DuoRealizationOptions
            {
                Width = DuoReleaseFixture.Size, Height = DuoReleaseFixture.Size,
                Steps = distilled ? DuoReleaseFixture.DistilledSteps : DuoReleaseFixture.Steps,
                WindowFrames = windowFrames,
                Seed = 11, MaxBodyRows = 16,
                Portrait = new ImageData { Rgb = DuoReleaseFixture.Portrait(48, 80, 5), Width = 48, Height = 80 },
            });
            DuoConversationSession session = DuoConversationSession.Open(stream, tokens, new DuoIntentVisual(9, 4, 4, 2), realization, asr,
                owned: keep is null ? [pipeline] : [], acquireDevices: acquire);
            keep?.Invoke(pipeline);
            return new DuoTestConversation(session, forward, failure);
        }
        catch
        {
            pipeline.Dispose();
            throw;
        }
    }

    /// <summary>A fake decode at the window's frame count and size whose pixels follow the window's mean, so frames show which latents they came
    /// from.</summary>
    private static Tensor Decoded(Tensor window)
    {
        int frames = DuoVideoDecodePlan.RawFramesFor((int)window.Shape[2]);
        double sum = 0;
        foreach (float v in window.AsSpan<float>())
        {
            sum += v;
        }
        float mean = (float)(sum / window.ElementCount);
        Tensor decoded = new(new TensorShape(new long[] { 1, 3, frames, window.Shape[3] * 16, window.Shape[4] * 16 }), DType.F32);
        Span<float> o = decoded.AsSpan<float>();
        for (int i = 0; i < o.Length; i++)
        {
            o[i] = MathF.Tanh((mean * 8f) + (i % 997 * 0.001f));
        }
        return decoded;
    }
}

/// <summary>Whether the harness's fake video decoder throws.</summary>
internal sealed class DuoDecodeFailure
{
    public bool Fail { get; set; }
}

/// <summary>An open test conversation with its scripted Intent and its decode switch.</summary>
internal sealed record DuoTestConversation(DuoConversationSession Session, DuoConversationForward Forward, DuoDecodeFailure Failure) : IDisposable
{
    public bool FailDecode
    {
        set => Failure.Fail = value;
    }

    public void Dispose() => Session.Dispose();
}
