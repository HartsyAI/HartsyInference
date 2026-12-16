using HartsyInference.Core.Backends;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Logging;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.Models.DeepseekOcr;
using HartsyInference.LLM.OutputParsing;
using HartsyInference.LLM.Sampling;

namespace HartsyInference.Engine.Services;

/// <summary>Unlimited-SVG (a DeepSeek-OCR-family model) in the text service: an image goes in and SVG text comes out. The model has its own loader and one
/// fixed prompt, so it takes neither the GGUF language-model path nor a scheduler: a request runs on the pipeline route through <see cref="DeepseekOcrRuntime"/>.</summary>
public sealed partial class TextService
{
    /// <summary>The reply limit the model card uses for a page of SVG; a request that does not set one gets it.</summary>
    internal const int DeepseekOcrDefaultMaxTokens = 30_000;

    /// <summary>True when the checkpoint folder at <paramref name="localPath"/> is an image-to-SVG model: its reply is an SVG document, rebuilt from an
    /// allow-list, and a request that sets no token limit gets the model's own (<see cref="DeepseekOcrDefaultMaxTokens"/>). Reads the folder's
    /// <c>config.json</c> only.</summary>
    public static bool ReturnsSvg(string? localPath) =>
        !string.IsNullOrWhiteSpace(localPath) && Directory.Exists(localPath) && DeepseekOcrRuntime.IsUnlimitedSvg(localPath);

    /// <summary>Refuses, before anything is loaded, a request the image-to-SVG model cannot honour: the model reads one image and answers one fixed prompt, so
    /// a request that asks for more is refused by name rather than answered as if it had not.</summary>
    /// <exception cref="HartsyInferenceException">The folder is a DeepSeek-OCR checkpoint but not Unlimited-SVG.</exception>
    /// <exception cref="ArgumentException">The request carries something the model does not use, or lacks its image: the caller's to fix.</exception>
    internal static void RefuseUnsupportedBeforeLoad(ModelSpec spec, TextRequest request)
    {
        string? path = spec.LocalPath;
        if (string.IsNullOrWhiteSpace(path) || !Directory.Exists(path) || !DeepseekOcrRuntime.Recognizes(path))
            return;
        if (!DeepseekOcrRuntime.IsUnlimitedSvg(path))
            throw new HartsyInferenceException($"'{path}' is a DeepSeek-OCR checkpoint but not Unlimited-SVG; only Unlimited-SVG is served, with its image-to-SVG prompt.");
        RefuseUnsupportedSvgRequest(request);
    }

    /// <summary>The request checks of <see cref="RefuseUnsupportedBeforeLoad"/>, apart from the model's folder.</summary>
    internal static void RefuseUnsupportedSvgRequest(TextRequest request)
    {
        const string Model = "Unlimited-SVG";
        if (request.SystemPrompt is { Length: > 0 })
            throw new ArgumentException($"{Model} takes no system prompt: it answers one fixed prompt about the image.");
        if (request.Tools is { Count: > 0 } || request.ForceToolId is not null)
            throw new ArgumentException($"{Model} takes no tools.");
        if (request.RawTokenIds is not null)
            throw new ArgumentException($"{Model} takes no pre-tokenized prompt.");
        if (request.ForcedTokenIds is not null || request.ReturnTokenScores)
            throw new ArgumentException($"Teacher forcing and token scores are not served for {Model}.");
        if (request.StopSequences is { Count: > 0 })
            throw new ArgumentException($"{Model} takes no stop strings: its reply ends with the document.");
        // Only a value that would change the decode is refused: many clients send the neutral ones (0 penalties, 1.0 repetition) with every request.
        if (request.MinP is > 0 || request.RepetitionPenalty is not (null or 1.0) || request.PresencePenalty is not (null or 0.0)
            || request.FrequencyPenalty is not (null or 0.0))
            throw new ArgumentException($"{Model} decodes greedily or with temperature, top-p and top-k only: min_p and the repetition, presence and frequency penalties are not used.");
        if (request.Messages.Count != 1 || request.Messages[0].Role != TextRole.User)
            throw new ArgumentException($"{Model} takes one user message holding one image: no system message, history or earlier turns.");
        TextMessage message = request.Messages[0];
        if (message.Video is not null || message.VideoFrames is { Count: > 0 })
            throw new ArgumentException($"{Model} takes an image, not a video.");
        if (message.Images is not { Count: > 0 })
            throw new ArgumentException($"{Model} turns an image into SVG: attach an image to the user message.");
        if (message.Images.Count > 1)
            throw new ArgumentException($"{Model} reads one image per request; this request has {message.Images.Count}.");
        if (!string.IsNullOrWhiteSpace(message.Content))
            throw new ArgumentException($"{Model} answers one fixed prompt ('{DeepseekOcrRuntime.Prompt}') and uses no message text: send the image alone.");
    }

    /// <summary>Loads a DeepSeek-OCR-family checkpoint folder onto <paramref name="slot"/>. Caller has already unloaded what the slot held.</summary>
    private void LoadDeepseekOcr(TextDeviceSlot slot, string deviceKey, string path, TextRequest request)
    {
        IBackend backend = BackendForSingleDeviceLoad(slot, ref deviceKey, request, "Unlimited-SVG");
        // The CPU keeps every projection as F32, twice the BF16 shards; the model is 6.7 GB on disk.
        if (backend is Core.Backends.Cpu.CpuBackend)
            EnsureRamHeadroomForWidenedShardsOnCpu(path, ReadAvailableMemoryKb(), "Unlimited-SVG", widen: 2, "Use a GPU device.");
        try
        {
            slot.DeepseekOcr = DeepseekOcrRuntime.Load(path, backend);
        }
        catch
        {
            FreeAfterFailedLoad(backend, "Unlimited-SVG");
            throw;
        }

        MarkSingleDeviceModelLoaded(slot, path);
        Logs.Info($"[TextService] Loaded Unlimited-SVG '{Path.GetFileName(path.TrimEnd(Path.DirectorySeparatorChar))}' (vision tower and decoder) on {deviceKey}.");
    }

    /// <summary>Reads the request's image and writes its SVG. The reply is rebuilt from the model's text by <see cref="SvgOutput"/>: only allow-listed elements
    /// and attributes remain, and what was removed is returned beside the reply as written. A reply that stopped at its token limit is closed when that gives
    /// a well-formed document; one that cannot be used raises <see cref="UnusableReplyException"/> carrying the reply. Streamed and one-shot requests return
    /// the same text: the cleaned document comes once, at the end, with progress statuses before it.</summary>
    private static GenOutcome RunDeepseekOcr(TextDeviceSlot slot, TextRequest request, Action<TextChunk>? sink, CancellationToken cancel)
    {
        RefuseUnsupportedSvgRequest(request);
        ImageData image = request.Messages[0].Images![0];
        int maxTokens = ReplyLimit(request);
        // Greedy, as the model card decodes it, unless the caller asks for a temperature.
        SamplingOptions sampling = request.Temperature is > 0
            ? SamplingOptions.Default with { Temperature = (float)request.Temperature.Value, TopP = (float)(request.TopP ?? 1.0), TopK = Math.Max(0, request.TopK ?? 0), Seed = request.Seed >= 0 ? (ulong)request.Seed : 0UL }
            : SamplingOptions.GreedyPreset;
        DeepseekOcrGeneration run = slot.DeepseekOcr!.Generate(image, maxTokens, sampling, onDelta: null,
            tokens =>
            {
                Logs.Info($"[TextService] Unlimited-SVG: {tokens} reply tokens so far.");
                sink?.Invoke(new TextChunk { Kind = TextChunkKind.Status, Status = new TextStatus("generating") });
            }, cancel);
        bool reachedLimit = !run.Reply.StoppedOnToken;
        (SvgExtraction svg, StopReason stop) = FinishSvgReply(run.Reply.Text, reachedLimit, maxTokens, run.Reply.Tokens);
        Logs.Info($"[TextService] Unlimited-SVG: {run.Reply.PromptTokens} prompt tokens, {run.Reply.Tokens} reply tokens in {run.TotalSeconds:F1} s "
            + $"(tower {run.TowerSeconds:F1} s), {(reachedLimit ? "stopped at the token limit" : "ended on its own")}.");
        foreach (string note in svg.Removed)
            Logs.Warning($"[TextService] Unlimited-SVG's document was changed before it was returned: {note}.");
        sink?.Invoke(new TextChunk { Kind = TextChunkKind.Chunk, Text = svg.Svg });
        return new GenOutcome(svg.Svg!, stop, run.Reply.PromptTokens, run.Reply.Tokens,
            PrefillMilliseconds: run.Reply.PrefillMilliseconds + run.TowerSeconds * 1000, DecodeMilliseconds: run.Reply.DecodeMilliseconds,
            RawText: run.Reply.Text, Removed: svg.Removed);
    }

    /// <summary>The reply limit of a request: the caller's, or the model card's for a page of SVG when none was set.</summary>
    internal static int ReplyLimit(TextRequest request) => request.HasMaxTokens ? request.MaxTokens : DeepseekOcrDefaultMaxTokens;

    /// <summary>Turns the model's reply into its SVG document and the reason the generation stopped. <see cref="StopReason.Length"/> only when the token limit
    /// was reached; a reply the limit cut is closed when that gives a well-formed document.</summary>
    /// <exception cref="UnusableReplyException">The reply holds no document that can be used: after a normal end it is not well-formed (a fault of the
    /// model's, not a length one), and after the limit it cannot be closed.</exception>
    internal static (SvgExtraction Svg, StopReason Stop) FinishSvgReply(string reply, bool reachedLimit, int maxTokens, int completionTokens)
    {
        StopReason stop = reachedLimit ? StopReason.Length : StopReason.Stop;
        SvgExtraction svg = SvgOutput.Extract(reply, stoppedAtLimit: reachedLimit);
        if (svg.IsValid)
            return (svg, stop);
        string reason = reachedLimit
            ? $"The reply reached the {maxTokens}-token limit and holds no SVG document that can be closed: {svg.Failure}"
            : $"The model ended its reply but it holds no usable SVG document: {svg.Failure}";
        throw new UnusableReplyException(reason, reply, stop, completionTokens);
    }
}
