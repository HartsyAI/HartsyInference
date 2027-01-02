using System.Diagnostics;
using HartsyInference.Core.Logging;
using HartsyInference.Core.Tensors;
using HartsyInference.Engine.Requests;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Inkling2;
using HartsyInference.LLM.Multimodal;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.ModelAssets.Tokenizers;

namespace HartsyInference.Engine.Services;

public sealed partial class TextService
{
    private static bool HasInklingVisionWeights(string directory) =>
        HfCheckpointDirectory.WeightFiles(directory).Any(path =>
            SafeTensorHeaderReader.Read(path).Tensors.ContainsKey("model.visual.proj_in.weight"));

    private static bool IsInklingProjector(string path, int width)
    {
        try
        {
            using Inkling2VisionEncoder vision = Inkling2VisionEncoder.Load(path);
            return vision.Projection == width;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            Logs.Debug($"[TextService] Could not check Inkling 2 projector '{path}': {ex.Message}");
            return false;
        }
    }

    private GenOutcome RunInklingVision(TextDeviceSlot slot, TextRequest request, Action<TextChunk>? sink,
        long diagnosticId, CancellationToken cancel)
    {
        Inkling2LanguageModel model = slot.Inkling2!;
        if (slot.SpliceVision is not Inkling2VisionEncoder vision || vision.Projection != model.Config.HiddenSize)
            throw new NotSupportedException("Inkling 2 image input needs a compatible inkling2v mmproj GGUF next to the model "
                + "or a checkpoint with built-in vision weights.");
        using GenerationRequestWiring run = BeginText(slot, request, sink, diagnosticId, cancel, scheduled: false);
        (GenerationRequest prompt, List<ImageData> images) = InklingImageMessages(request, run.Request);
        int imageId = model.Tokenizer.AddedTokenId("<|unused_200054|>")
            ?? throw new InvalidDataException("Inkling 2 tokenizer is missing its image placeholder.");
        // The Base processor expands an image placeholder directly, without chat control tokens.
        IChatTemplate template = model.Template is RawCompletionTemplate raw ? raw.WithImageToken(imageId) : model.Template;
        int[] rendered = PromptBuilder.BuildPromptIds(prompt, model.Tokenizer, template);
        int[] counts = [.. images.Select(image => vision.TokenCount(image.Width, image.Height))];
        long total = rendered.Length - (long)counts.Length + counts.Sum(count => (long)count) + request.MaxTokens;
        if (total > model.Config.MaxContext)
            throw new ArgumentException("Inkling 2 image prompt and requested reply exceed the model context.", nameof(request));
        int[] ids = ExpandInklingImages(rendered, imageId, counts);

        long started = Stopwatch.GetTimestamp();
        using Tensor embeds = new(new TensorShape(1, ids.Length, model.Config.HiddenSize), DType.F32);
        List<Tensor> features = new(images.Count);
        try
        {
            foreach (ImageData image in images)
            {
                cancel.ThrowIfCancellationRequested();
                using Tensor pixels = vision.PreprocessImage(image.Rgb, image.Width, image.Height, image.Alpha);
                features.Add(vision.Encode(slot.Backend!, pixels, cancel));
            }
            // The decoder normalizes text embedding rows at lookup. The adapter already returns decoder-space features.
            model.Transformer.EmbedLookup(embeds, ids);
            VisionTokenSplice.Apply(embeds, ids, imageId, features);
        }
        finally
        {
            foreach (Tensor feature in features) feature.Dispose();
        }
        double encodeMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        run.Request = prompt with { RawTokenIds = ids, PromptEmbeddings = embeds };
        try
        {
            GenerationResult result = slot.Pipeline!.Generate(run.Request, run.OnToken, run.Generation);
            return run.Finish(result with { PrefillMilliseconds = result.PrefillMilliseconds + encodeMs });
        }
        catch (OperationCanceledException) when (run.Halted && !cancel.IsCancellationRequested)
        {
            return run.HaltedOutcome(null);
        }
    }

    /// <summary>Enriches the already prepared chat turns without losing tool calls, system directives or reasoning.</summary>
    internal static (GenerationRequest Prompt, List<ImageData> Images) InklingImageMessages(TextRequest request, GenerationRequest prompt)
    {
        if (prompt.RawTokenIds is not null || prompt.Messages is null || prompt.Messages.Count != request.Messages.Count)
            throw new NotSupportedException("Inkling 2 image input requires messages with image attachments.");
        ChatMessage[] messages = [.. prompt.Messages];
        List<ImageData> images = [];
        for (int i = 0; i < messages.Length; i++)
        {
            if (request.Messages[i].Images is not { Count: > 0 } attachments) continue;
            if (request.Messages[i].Role is not (TextRole.User or TextRole.Tool))
                throw new NotSupportedException("Inkling 2 accepts images attached to user or tool messages.");
            IReadOnlyList<int>? offsets = request.Messages[i].ImageTextOffsets;
            if (offsets is not null && offsets.Count != attachments.Count)
                throw new ArgumentException("Expected one text offset per attached image.", nameof(request));
            int start = 0;
            string text = messages[i].Content;
            List<ContentBlock> blocks = [];
            for (int j = 0; j < attachments.Count; j++)
            {
                int offset = offsets?[j] ?? 0;
                if (offset < start || offset > text.Length)
                    throw new ArgumentException("Image text offsets must be ordered within the message.", nameof(request));
                if (offset > start) blocks.Add(new TextBlock(text[start..offset]));
                start = offset;
                ImageData image = attachments[j];
                blocks.Add(new ImageBlock(images.Count) { Width = image.Width, Height = image.Height });
                images.Add(image);
            }
            if (text.Length > start) blocks.Add(new TextBlock(text[start..]));
            messages[i] = messages[i] with { Blocks = blocks };
        }
        return (prompt with { Messages = messages }, images);
    }

    /// <summary>Expands one marker per image to the exact number of projected patch rows in turn order.</summary>
    internal static int[] ExpandInklingImages(int[] tokens, int imageId, int[] counts)
    {
        if (tokens.AsSpan().Count(imageId) != counts.Length || counts.Any(count => count <= 0))
            throw new ArgumentException("The Inkling 2 prompt must contain one placeholder per attached image.");
        int[] result = new int[checked(tokens.Length - counts.Length + counts.Sum())];
        int cursor = 0, image = 0;
        foreach (int token in tokens)
        {
            int length = token == imageId ? counts[image++] : 1;
            result.AsSpan(cursor, length).Fill(token);
            cursor += length;
        }
        return result;
    }
}
