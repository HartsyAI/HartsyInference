using System.Diagnostics;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Tensors;
using HartsyInference.LLM.ChatTemplates;
using HartsyInference.LLM.Generation;
using HartsyInference.LLM.Hy4Flash;
using HartsyInference.LLM.Transformer;
using HartsyInference.ModelAssets.SafeTensors;
using Xunit.Abstractions;

namespace HartsyInference.LLM.Tests.Hy4Flash;

/// <summary>The Hy4 Flash Text path: the text model loaded from a directory, its generation adapter against the Hugging Face dump, and the chat template against jinja2 renders.
/// The directory is a synthetic checkpoint: the tiny-config weights and config of the dump, a byte-level tokenizer whose special tokens are the template's own literals, and the
/// checkpoint's chat template.</summary>
public sealed class Hy4FlashTextModelTests(ITestOutputHelper output)
{
    private static string RepoDir
    {
        get
        {
            string? dir = AppContext.BaseDirectory;
            while (dir is not null && !Directory.Exists(Path.Combine(dir, "tests", "python-reference", "hy4_flash", "data"))) dir = Path.GetDirectoryName(dir);
            return dir ?? throw new DirectoryNotFoundException("tests/python-reference/hy4_flash/data not found.");
        }
    }

    private static string Reference(string name) => Path.Combine(RepoDir, "tests", "python-reference", "hy4_flash", "data", name);

    // Byte-level alphabet for printable ASCII, space, tab and newline; every literal the chat template names gets its own id after them.
    private static string Synthetic()
    {
        string template = File.ReadAllText(Path.Combine(RepoDir, "tests", "python-reference", "hy4_flash", "chat_template.jinja"));
        // The template builds its control tokens as '<...{}...>'.format(HYTK) with HYTK = ':opensource'; expand them the same way.
        List<string> literals = [.. Regex.Matches(template, @"'(<[^']*\{\}[^']*>)'").Select(static m => m.Groups[1].Value.Replace("{}", ":opensource")).Distinct()];
        Dictionary<string, int> vocab = new(StringComparer.Ordinal);
        for (int c = 33; c <= 126; c++) vocab[((char)c).ToString()] = vocab.Count + 3;
        vocab["Ġ"] = vocab.Count + 3;
        vocab["Ċ"] = vocab.Count + 3;
        vocab["ĉ"] = vocab.Count + 3;
        // one merge the templates never produce ("zq"), so the loader accepts a BPE model that still encodes text character by character
        vocab["zq"] = vocab.Count + 3;
        int next = vocab.Count + 3;
        List<object> added = [new { id = 1, content = "<｜hy_start:opensource｜>", special = true }, new { id = 2, content = "<｜hy_end:opensource｜>", special = true }];
        foreach (string literal in literals)
        {
            if (literal is "<｜hy_start:opensource｜>" or "<｜hy_end:opensource｜>") continue;
            // The image literals take the tiny config's image ids (250, 251, 252): the model reads image runs by those ids, and the loader checks them.
            int id = literal switch
            {
                Hy4FlashChatTemplate.ImagePadLiteral => 250,
                Hy4FlashChatTemplate.ImageStartLiteral => 251,
                Hy4FlashChatTemplate.ImageEndLiteral => 252,
                _ => next++,
            };
            added.Add(new { id, content = literal, special = true });
        }
        if (next > 256) throw new InvalidOperationException($"The synthetic vocabulary needs {next} ids; the tiny config has 256.");
        return JsonSerializer.Serialize(new
        {
            version = "1.0",
            added_tokens = added,
            pre_tokenizer = new { type = "ByteLevel", add_prefix_space = false, trim_offsets = true, use_regex = true },
            post_processor = (object?)null,
            decoder = new { type = "ByteLevel" },
            model = new { type = "BPE", vocab, merges = new[] { "z q" }, ignore_merges = false },
        });
    }

    // A checkpoint directory the Text path loads: the dump's config and weights, the synthetic tokenizer and the template.
    private static string SyntheticCheckpoint()
    {
        string dir = Directory.CreateTempSubdirectory("hy4-text").FullName;
        File.Copy(Reference("config.json"), Path.Combine(dir, "config.json"));
        File.Copy(Reference("weights.safetensors"), Path.Combine(dir, "weights.safetensors"));
        File.Copy(Path.Combine(RepoDir, "tests", "python-reference", "hy4_flash", "chat_template.jinja"), Path.Combine(dir, "chat_template.jinja"));
        File.WriteAllText(Path.Combine(dir, "tokenizer.json"), Synthetic());
        File.WriteAllText(Path.Combine(dir, "tokenizer_config.json"), JsonSerializer.Serialize(new { bos_token = "<｜hy_start:opensource｜>", eos_token = "<｜hy_end:opensource｜>" }));
        File.WriteAllText(Path.Combine(dir, "generation_config.json"), "{\"eos_token_id\": 2}");
        return dir;
    }

    [Theory]
    [InlineData(1, false)]
    [InlineData(2, false)]
    [InlineData(3, true)]
    public void StreamedEagerDecode_SkipsOnlyTheUnusedLogitsRow(int outputs, bool forced)
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using CpuBackend backend = new();
            using Hy4FlashTextModel resident = Hy4FlashTextModel.Load(backend, dir, 16);
            using Hy4FlashTextModel streamed = Hy4FlashTextModel.LoadStreamed(backend, dir, 16, 1L << 30);
            Assert.False(streamed.Generation.OutputBackend.Device.IsGpu);
            List<float[]> baseline = [], actual = [];
            resident.Model.Trace = (name, values) => { if (name == "logits") baseline.Add(values); };
            streamed.Model.Trace = (name, values) => { if (name == "logits") actual.Add(values); };
            GenerationRequest request = new()
            {
                RawTokenIds = [1],
                MaxTokens = outputs,
                ForcedTokenIds = forced ? [5, 2, 82] : null,
                RecordTokenScores = true,
                Sampling = new() { Greedy = true },
            };
            TextGenerationPipeline reference = new(resident.Generation, resident.Tokenizer, resident.Template);
            TextGenerationPipeline pipeline = new(streamed.Generation, streamed.Tokenizer, streamed.Template);
            List<int> emitted = [];
            GenerationResult expected = reference.Generate(request);
            GenerationResult result = pipeline.Generate(request, emitted.Add);
            Assert.Equal(outputs, emitted.Count);
            Assert.Equal(expected.TokenIds, emitted);
            Assert.Equal(expected.TokenIds, result.TokenIds);
            Assert.Equal(expected.Text, result.Text);
            Assert.Equal(expected.TokenScores, result.TokenScores);
            Assert.Equal(outputs + 1, baseline.Count);
            Assert.Equal(outputs, actual.Count);
            for (int i = 0; i < outputs; i++) Assert.Equal(baseline[i], actual[i]);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void StreamedEagerDecode_RetainsTheFinalTokenAndOnlyCommittedTokensOnCancellation()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using CpuBackend backend = new();
            using Hy4FlashTextModel streamed = Hy4FlashTextModel.LoadStreamed(backend, dir, 16, 1L << 30);
            StreamedDecodeChecks.CheckCapacity(streamed);
            TextGenerationPipeline pipeline = new(streamed.Generation, streamed.Tokenizer, streamed.Template);
            using RetainedSequence retained = new();
            GenerationRequest request = new()
            {
                RawTokenIds = [1],
                ForcedTokenIds = [5, 82],
                PrefixCacheCapacityHint = 16,
                PrefixCacheHeadroomTokens = 16,
                PrefixCacheMaxBytes = 1L << 30,
            };
            pipeline.Generate(request, retained);
            Assert.Equal([1, 5, 82], retained.TokenIds);
            Assert.Equal(3, retained.Cache!.Length);

            GenerationRequest extended = request with { RawTokenIds = [1, 5, 82, 31] };
            GenerationResult continued = pipeline.Generate(extended, retained);
            Assert.Equal(3, continued.ReusedPromptTokens);
            Assert.Equal([1, 5, 82, 31, 5, 82], retained.TokenIds);
            Assert.Equal(pipeline.Generate(extended).TokenScores, continued.TokenScores);

            using CancellationTokenSource cancel = new();
            void Stop(int id)
            {
                if (id != 82) return;
                cancel.Cancel();
                cancel.Token.ThrowIfCancellationRequested();
            }
            Assert.Throws<OperationCanceledException>(() => pipeline.Generate(request, retained, Stop, cancel.Token));
            Assert.Equal([1, 5], retained.TokenIds);
            Assert.Equal(2, retained.Cache!.Length);
            Assert.Throws<OperationCanceledException>(() => pipeline.Generate(request, ct: cancel.Token));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    private static float MaxRelative(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual)
    {
        float scale = 1e-30f, worst = 0f;
        foreach (float v in expected) scale = MathF.Max(scale, MathF.Abs(v));
        for (int i = 0; i < expected.Length; i++) worst = MathF.Max(worst, MathF.Abs(expected[i] - actual[i]) / scale);
        return worst;
    }

    private static float[] Npy(string name) => NpyReader.ReadFloat32(Reference(name)).Data;

    // Same dense values for both checkpoints. The packed expert rows use exact multiples of a binary scale,
    // and the attention projection uses the existing torch-generated FP8 fixture.
    private static void WriteMixedTwins(string mixed, string twin)
    {
        string configPath = Path.Combine(mixed, "config.json");
        JsonNode config = JsonNode.Parse(File.ReadAllText(configPath))!;
        string profilePath = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Hy4Flash", "v41-int4.config.json");
        config["quantization_config"] = JsonNode.Parse(File.ReadAllText(profilePath))!["quantization_config"]!.DeepClone();
        File.WriteAllText(configPath, config.ToJsonString());
        using Hy4FlashCheckpoint dense = Hy4FlashCheckpoint.Open(Reference("."));
        using Hy4FlashCheckpoint fp8 = Hy4FlashCheckpoint.Open(Reference("fp8"));
        Dictionary<string, Tensor> packed = [], decoded = [];
        try
        {
            foreach (string name in dense.Names)
            {
                if (Hy4FlashWeightMap.Classify(name) == Hy4FlashWeightClass.RoutedExperts)
                {
                    Tensor values = decoded[name] = dense.Read(name);
                    TensorShape shape = values.Shape;
                    int columns = (int)shape[2];
                    Tensor codes = packed[name + "_packed"] = new Tensor(new TensorShape(shape[0], shape[1], columns / 8), DType.I32);
                    Tensor factors = packed[name + "_scale"] = new Tensor(new TensorShape(shape[0], shape[1], 1), DType.BF16);
                    Span<int> words = codes.AsSpan<int>();
                    Span<float> weights = values.AsSpan<float>();
                    for (int row = 0; row < factors.ElementCount; row++)
                    {
                        float scale = (1 + row % 7) / 1024f;
                        factors.AsSpan<ushort>()[row] = TensorCasts.F32ToBf16Bits(scale);
                        for (int col = 0; col < columns; col += 8)
                        {
                            int word = 0;
                            for (int j = 0; j < 8; j++)
                            {
                                int idx = row * columns + col + j;
                                int value = Math.Clamp((int)MathF.Round(weights[idx] / scale), -8, 7);
                                word |= (value + 8) << (4 * j);
                                weights[idx] = value * scale;
                            }
                            words[(row * columns + col) / 8] = word;
                        }
                    }
                }
                else if (name == "model.layers.1.self_attn.q_b_proj.weight")
                {
                    packed[name] = fp8.Set.ReadTensor(name);
                    packed[name + "_scale"] = fp8.Set.ReadTensor(name + "_scale_inv");
                    decoded[name] = fp8.Read(name);
                }
                else packed[name] = decoded[name] = dense.Read(name);
            }
            SafeTensorsWriter.Save(Path.Combine(mixed, "weights.safetensors"), packed);
            SafeTensorsWriter.Save(Path.Combine(twin, "weights.safetensors"), decoded);
        }
        finally
        {
            foreach (Tensor tensor in packed.Values.Union(decoded.Values)) tensor.Dispose();
        }
    }

    [Fact]
    public void ChatTemplate_PrefersStandaloneThenTokenizerConfigThenCompletion()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            string path = Path.Combine(dir, "chat_template.jinja");
            string config = Path.Combine(dir, "tokenizer_config.json");
            string source = File.ReadAllText(path);
            Dictionary<string, object> fields = JsonSerializer.Deserialize<Dictionary<string, object>>(File.ReadAllText(config))!;
            fields["chat_template"] = false;
            File.WriteAllText(config, JsonSerializer.Serialize(fields));
            Assert.Equal(source, Hy4FlashTextModel.ReadPromptAssets(dir).Template.Source);
            File.Delete(path);
            Assert.Throws<HartsyInferenceException>(() => Hy4FlashTextModel.ReadPromptAssets(dir));
            fields["chat_template"] = source;
            File.WriteAllText(config, JsonSerializer.Serialize(fields));
            Hy4FlashChatTemplate template = Assert.IsType<Hy4FlashChatTemplate>(Hy4FlashTextModel.ReadPromptAssets(dir).Template);
            Assert.Equal(source, template.Source);
            fields.Remove("chat_template");
            File.WriteAllText(config, JsonSerializer.Serialize(fields));
            Assert.IsType<RawCompletionTemplate>(Hy4FlashTextModel.ReadPromptAssets(dir).Template);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Theory]
    [InlineData("model.safetensors")]
    [InlineData("hy41-flash-int4.safetensors")]
    public void ConsolidatedInt4_MatchesIndexedWeightsForAdmissionAndGeneration(string name)
    {
        string single = SyntheticCheckpoint(), indexed = SyntheticCheckpoint();
        try
        {
            WriteMixedTwins(single, indexed);
            string file = Path.Combine(single, name);
            File.Move(Path.Combine(single, "weights.safetensors"), file);
            File.Copy(Path.Combine(single, "config.json"), Path.Combine(indexed, "config.json"), overwrite: true);
            File.Delete(Path.Combine(indexed, "weights.safetensors"));
            using (Hy4FlashCheckpoint source = Hy4FlashCheckpoint.Open(single))
            {
                Assert.Single(source.Set.Shards);
                Assert.Equal(0, source.Set.MappedShardCount);
                WriteTwoShards(indexed, source.Set);
            }

            Hy4FlashStreamingProfile profile = Hy4FlashStreamingProfile.Inspect(single, 64);
            Assert.Equal(Hy4FlashStreamingProfile.Inspect(indexed, 64), profile);
            using CpuBackend backend = new();
            using Hy4FlashTextModel a = Hy4FlashTextModel.LoadStreamed(backend, single, 64, profile.WorkingSetBytes);
            using Hy4FlashTextModel b = Hy4FlashTextModel.LoadStreamed(backend, indexed, 64, profile.WorkingSetBytes);
            Assert.True(a.Model.Config.IsMixedInt4);
            using Hy4FlashSequenceState left = a.Model.CreateState(), right = b.Model.CreateState();
            int[] prompt = [1, 5, 10];
            Assert.Equal(b.Model.Forward(prompt, right, allRows: true), a.Model.Forward(prompt, left, allRows: true));
            Assert.Equal(b.Model.Forward([7], right), a.Model.Forward([7], left));
        }
        finally
        {
            Directory.Delete(single, recursive: true);
            Directory.Delete(indexed, recursive: true);
        }
    }

    // Split the tiny packed fixture, with weights and their scales deliberately in different files.
    private static void WriteTwoShards(string directory, ShardedSafeTensorSet source)
    {
        Dictionary<string, string> map = new(StringComparer.Ordinal);
        foreach (IGrouping<bool, string> group in source.Inventory.Keys.GroupBy(static key => key.EndsWith("_scale", StringComparison.Ordinal)))
        {
            string file = group.Key ? "model-00002-of-00002.safetensors" : "model-00001-of-00002.safetensors";
            Dictionary<string, Tensor> tensors = new(StringComparer.Ordinal);
            try
            {
                foreach (string key in group)
                {
                    map.Add(key, file);
                    tensors.Add(key, source.GetTensor(key));
                }
                SafeTensorsWriter.Save(Path.Combine(directory, file), tensors);
            }
            finally
            {
                foreach (Tensor tensor in tensors.Values) tensor.Dispose();
            }
        }
        Assert.Equal(2, map.Values.Distinct().Count());
        string json = JsonSerializer.Serialize(new { metadata = new { total_size = source.TotalTensorBytes }, weight_map = map });
        File.WriteAllText(Path.Combine(directory, "model.safetensors.index.json"), json);
    }

    [Fact]
    public void IndexedWeightBudget_CountsEveryFileNamedByTheIndex()
    {
        string directory = SyntheticCheckpoint();
        try
        {
            string weights = Path.Combine(directory, "weights.safetensors");
            Dictionary<string, string> map = SafeTensorHeaderReader.Read(weights).Tensors.Keys.ToDictionary(key => key, _ => "data.bin");
            string index = Path.Combine(directory, "model.safetensors.index.json");
            File.WriteAllText(index, JsonSerializer.Serialize(new { weight_map = map }));
            string file = Path.Combine(directory, "data.bin");
            File.Move(weights, file);
            long bytes = new FileInfo(file).Length;
            Hy4FlashTextModel.RequireLoadable(directory, bytes);
            Assert.Throws<HartsyInferenceException>(() => Hy4FlashTextModel.RequireLoadable(directory, bytes - 1));
            File.Copy(file, Path.Combine(directory, "model.safetensors"));
            Assert.Throws<HartsyInferenceException>(() => Hy4FlashTextModel.RequireLoadable(directory));
            Assert.Throws<HartsyInferenceException>(() => Hy4FlashStreamingProfile.Inspect(directory, 64));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void StreamedMixedExperts_MatchTheDenseTwinThroughPrefillAndGreedyDecode()
    {
        string mixed = SyntheticCheckpoint(), twin = SyntheticCheckpoint();
        try
        {
            WriteMixedTwins(mixed, twin);
            using Hy4FlashCheckpoint checkpoint = Hy4FlashCheckpoint.Open(mixed);
            const string key = "model.layers.1.mlp.experts.gate_up_proj";
            Assert.Contains(key, checkpoint.Names);
            Assert.DoesNotContain(key + "_scale", checkpoint.Names);
            Assert.Contains("model.hc_head.hc_head_scale", checkpoint.Names);
            using Tensor all = checkpoint.Read(key), last = checkpoint.ReadExpert(key, 3);
            Assert.True(last.AsReadOnlySpan<float>().SequenceEqual(all.AsReadOnlySpan<float>()[(int)(3 * last.ElementCount)..]));
            Assert.Throws<ArgumentOutOfRangeException>(() => checkpoint.ReadExpert(key, 4));
            using Hy4FlashTextModel actual = Hy4FlashTextModel.Load(new CpuBackend(), mixed, 64);
            using Hy4FlashTextModel expected = Hy4FlashTextModel.Load(new CpuBackend(), twin, 64);
            using ISequenceState a = actual.Generation.CreateSequenceState(new SequenceStateOptions { MaxSequenceTokens = 64 });
            using ISequenceState b = expected.Generation.CreateSequenceState(new SequenceStateOptions { MaxSequenceTokens = 64 });
            int[] ids = [56, 240, 38, 240, 135, 255, 160, 87];
            int token = 0;
            for (int step = 0; step < 5; step++)
            {
                int rows = step == 0 ? ids.Length : 1;
                Stopwatch timer = Stopwatch.StartNew();
                using Tensor got = step == 0 ? actual.Generation.Prefill(new PrefillChunk(ids, 0), a) : actual.Generation.DecodeBatch([token], [a]);
                using Tensor logits = actual.Generation.ProjectLogits(got, rows);
                timer.Stop();
                using Tensor want = step == 0
                    ? expected.Generation.Prefill(new PrefillChunk(ids, 0), b)
                    : expected.Generation.DecodeBatch([token], [b]);
                using Tensor reference = expected.Generation.ProjectLogits(want, rows);
                ReadOnlySpan<float> values = logits.AsReadOnlySpan<float>();
                Assert.True(values.SequenceEqual(reference.AsReadOnlySpan<float>()));
                ReadOnlySpan<float> final = values[^256..];
                token = final.IndexOf(final.ToArray().Max());
                output.WriteLine($"Mixed checkpoint step {step}, {rows} inputs, next id {token}, {timer.Elapsed.TotalMilliseconds:F2} ms.");
            }
        }
        finally
        {
            Directory.Delete(mixed, recursive: true);
            Directory.Delete(twin, recursive: true);
        }
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void StreamedLayers_PreserveSequenceStateAndLogits(bool packed)
    {
        string dir = SyntheticCheckpoint(), twin = SyntheticCheckpoint();
        try
        {
            if (packed) WriteMixedTwins(dir, twin);
            using CpuBackend backend = new();
            Hy4FlashStreamingProfile profile = Hy4FlashStreamingProfile.Inspect(dir, 128);
            Assert.Throws<InvalidOperationException>(() => Hy4FlashTextModel.LoadStreamed(backend, dir, 128, profile.WorkingSetBytes - 1));
            using Hy4FlashTextModel streamed = Hy4FlashTextModel.LoadStreamed(backend, dir, 128, profile.WorkingSetBytes);
            using Hy4FlashTextModel dense = Hy4FlashTextModel.Load(backend, twin, 128);
            Assert.Throws<NotSupportedException>(() => streamed.Vision);
            Assert.False(streamed.Generation.Capabilities.SupportsBatchDecode);
            using Hy4FlashSequenceState shortState = streamed.Model.CreateState(7);
            Assert.All(shortState.Layers, layer => Assert.Equal(7, layer.Capacity));
            using ISequenceState a = streamed.Generation.CreateSequenceState(new SequenceStateOptions { MaxSequenceTokens = 128 });
            using ISequenceState b = dense.Generation.CreateSequenceState(new SequenceStateOptions { MaxSequenceTokens = 128 });
            int[] ids = [.. Enumerable.Range(0, 75).Select(static i => 2 + i * 37 % 220)];
            Stopwatch timer = Stopwatch.StartNew();
            using Tensor actual = streamed.Generation.Prefill(new PrefillChunk(ids, 0), a);
            using Tensor logits = streamed.Generation.ProjectLogits(actual, ids.Length);
            timer.Stop();
            using Tensor expected = dense.Generation.Prefill(new PrefillChunk(ids, 0), b);
            using Tensor reference = dense.Generation.ProjectLogits(expected, ids.Length);
            float worst = MaxRelative(reference.AsReadOnlySpan<float>(), logits.AsReadOnlySpan<float>());
            output.WriteLine($"Streaming packed={packed}: prefill and projection {timer.Elapsed.TotalMilliseconds:F2} ms, max relative {worst:E3}.");
            Assert.True(worst < 1e-5f, $"{worst:E3}");
            a.Truncate(31);
            b.Truncate(31);
            foreach (int token in new[] { 22, 33, 44 })
            {
                using Tensor step = streamed.Generation.DecodeBatch([token], [a]);
                using Tensor compare = dense.Generation.DecodeBatch([token], [b]);
                Assert.True(MaxRelative(compare.AsReadOnlySpan<float>(), step.AsReadOnlySpan<float>()) < 1e-5f);
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
            Directory.Delete(twin, recursive: true);
        }
    }

    [Fact]
    public void Load_ReadsTheSyntheticCheckpointAndItsSpecialIds()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using Hy4FlashTextModel model = Hy4FlashTextModel.Load(new CpuBackend(), dir, 64);
            Assert.Equal(1, model.Tokenizer.BosId);
            Assert.Equal(2, model.Tokenizer.EosId);
            Assert.IsType<Hy4FlashChatTemplate>(model.Template);
            Assert.Equal(256, model.Generation.Info.VocabSize);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Prefill_ThroughTheGenerationAdapter_MatchesTheHfDumpLogits()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using Hy4FlashTextModel model = Hy4FlashTextModel.Load(new CpuBackend(), dir, 64);
            using JsonDocument document = JsonDocument.Parse(File.ReadAllText(Reference("inputs_text.json")));
            int[] ids = [.. document.RootElement.GetProperty("input_ids").EnumerateArray().Select(static e => e.GetInt32())];
            using ISequenceState state = model.Generation.CreateSequenceState(new SequenceStateOptions { MaxSequenceTokens = 64 });
            using Tensor hidden = model.Generation.Prefill(new PrefillChunk(ids.AsMemory(), 0), state);
            using Tensor logits = model.Generation.ProjectLogits(hidden, ids.Length);
            float worst = MaxRelative(Npy("text__logits.npy"), logits.AsReadOnlySpan<float>());
            output.WriteLine($"generation adapter vs HF dump logits: max relative difference {worst:E2}");
            Assert.True(worst < 1e-5f, $"{worst:E2}");
            Assert.Equal(ids.Length, state.Length);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void RenderedChat_MatchesJinja2ForEveryCase()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using Hy4FlashTextModel model = Hy4FlashTextModel.Load(new CpuBackend(), dir, 64);
            using JsonDocument cases = JsonDocument.Parse(File.ReadAllText(Reference("chat_renders.json")));
            Regex literal = new("<｜[^｜<>]+｜>|</?[a-z_]+:opensource>");
            foreach (JsonElement c in cases.RootElement.EnumerateArray())
            {
                List<ChatMessage> messages = [.. c.GetProperty("messages").EnumerateArray()
                    .Select(static m => new ChatMessage(m.GetProperty("role").GetString()!, m.GetProperty("content").GetString()!))];
                bool add = c.GetProperty("add_generation_prompt").GetBoolean();
                string? effort = c.GetProperty("reasoning_effort").ValueKind == JsonValueKind.String ? c.GetProperty("reasoning_effort").GetString() : null;
                int? reasoning = effort == "no_think" ? 1 : null;
                int[] ids = model.Template.Encode(model.Tokenizer, messages, add, null, null, reasoning);
                string decoded = model.Tokenizer.Decode(ids);
                string expected = literal.Replace(c.GetProperty("text").GetString()!, string.Empty);
                Assert.Equal(expected, decoded);
            }
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void NoThinkVariant_IsSelectedByThinkingOffOrALowEffort_AndTheDefaultIsHigh()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using Hy4FlashTextModel model = Hy4FlashTextModel.Load(new CpuBackend(), dir, 64);
            List<ChatMessage> messages = [new("user", "hello")];
            int[] defaults = model.Template.Encode(model.Tokenizer, messages, true, null, null, null);
            int[] high = model.Template.Encode(model.Tokenizer, messages, true, null, null, 75);
            int[] thinkingOn = model.Template.Encode(model.Tokenizer, messages, true, true, null, 75);
            int[] noThinkLow = model.Template.Encode(model.Tokenizer, messages, true, null, null, 50);
            int[] noThinkMin = model.Template.Encode(model.Tokenizer, messages, true, null, null, 1);
            int[] thinkingOff = model.Template.Encode(model.Tokenizer, messages, true, false, null, null);
            int[] thinkingOffHighEffort = model.Template.Encode(model.Tokenizer, messages, true, false, null, 100);

            Assert.NotEqual(defaults, noThinkLow);
            Assert.Equal(defaults, high);
            Assert.Equal(defaults, thinkingOn);
            Assert.Equal(noThinkLow, noThinkMin);
            Assert.Equal(noThinkLow, thinkingOff);
            Assert.Equal(noThinkLow, thinkingOffHighEffort);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void EncodeWithImages_ExpandsEachPadToItsFeatureRows_BetweenTheStartAndEnd()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using Hy4FlashTextModel model = Hy4FlashTextModel.Load(new CpuBackend(), dir, 64);
            Hy4FlashChatTemplate template = Assert.IsType<Hy4FlashChatTemplate>(model.Template);
            ChatMessage user = new("user", "look") { Blocks = [new TextBlock("look"), new ImageBlock(0)] };
            int pad = model.Tokenizer.SpecialId(Hy4FlashChatTemplate.ImagePadLiteral) ?? throw new InvalidOperationException("no pad id");
            int start = model.Tokenizer.SpecialId(Hy4FlashChatTemplate.ImageStartLiteral) ?? throw new InvalidOperationException("no start id");
            int end = model.Tokenizer.SpecialId(Hy4FlashChatTemplate.ImageEndLiteral) ?? throw new InvalidOperationException("no end id");
            Hy4FlashConfig config = Hy4FlashConfig.Load(Path.Combine(dir, "config.json"));
            Assert.Equal(config.ImageTokenId, pad);
            Assert.Equal(config.ImageStartTokenId, start);
            Assert.Equal(config.ImageEndTokenId, end);

            // A 4 x 6 patch grid with merge 2: 2 merged rows of 3 columns each plus a newline, so 2 * 4 = 8 feature tokens.
            int[] ids = template.EncodeWithImages(model.Tokenizer, [user], true, null, null, null, [(4, 6)], 2);
            int[] padRun = [.. ids.Select((id, i) => (id, i)).Where(p => p.id == pad).Select(p => p.i)];
            Assert.Equal(8, padRun.Length);
            Assert.Equal(padRun[0], Array.IndexOf(ids, pad));
            Assert.Equal(padRun[^1] - padRun[0] + 1, padRun.Length);
            Assert.Equal(start, ids[padRun[0] - 1]);
            Assert.Equal(end, ids[padRun[^1] + 1]);

            // Text-only turns encode exactly as Encode does.
            List<ChatMessage> text = [new("user", "hello")];
            Assert.Equal(template.Encode(model.Tokenizer, text, true, null, null, null), template.EncodeWithImages(model.Tokenizer, text, true, null, null, null, [], 2));

            // A grid that does not match the pads is refused.
            Assert.Throws<ArgumentException>(() => template.EncodeWithImages(model.Tokenizer, [user], true, null, null, null, [], 2));
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void ReasoningState_OpensOnThinkingAndCloses_OnTheHy4Markers()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using Hy4FlashTextModel model = Hy4FlashTextModel.Load(new CpuBackend(), dir, 64);
            List<ChatMessage> messages = [new("user", "hello")];
            Assert.NotNull(model.Tokenizer.SpecialId(Hy4FlashChatTemplate.ReasoningMarkers[0]));
            Assert.NotNull(model.Tokenizer.SpecialId(Hy4FlashChatTemplate.ReasoningMarkers[1]));

            // The default prompt prefills the think block the template does not close, so the completion starts inside it.
            Hy4FlashChatTemplate template = Assert.IsType<Hy4FlashChatTemplate>(model.Template);
            Assert.True(template.ResolveParserState(model.Tokenizer, messages, null, null, null).ReasoningOpen);
            Assert.True(template.ResolveParserState(model.Tokenizer, messages, true, null, 75).ReasoningOpen);
            // The no_think variant writes the empty pair, so nothing is left open.
            Assert.False(template.ResolveParserState(model.Tokenizer, messages, false, null, null).ReasoningOpen);
            Assert.False(template.ResolveParserState(model.Tokenizer, messages, null, null, 50).ReasoningOpen);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void Reset_ClearsTheImageRunFlagAndTheCounters()
    {
        using Hy4FlashSequenceState state = new([], new Hy4FlashMropeRows(2, 8, 10000.0, [2, 0, 0]), new Hy4FlashMropeRows(2, 8, 10000.0, [2, 0, 0])) { EndsInImageRun = true, NextPosition = 5, ImagesUsed = 1 };
        state.Reset();
        Assert.False(state.EndsInImageRun);
        Assert.Equal(0, state.NextPosition);
        Assert.Equal(0, state.ImagesUsed);
    }

    [Fact]
    public void WeightsOverTheLimit_AreRefusedByName()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            HartsyInferenceException ex = Assert.Throws<HartsyInferenceException>(() => Hy4FlashTextModel.Load(new CpuBackend(), dir, 64, maxWeightBytes: 1000));
            Assert.Contains("host reference", ex.Message, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }

    [Fact]
    public void EmbeddingsPrefill_IsRefused()
    {
        string dir = SyntheticCheckpoint();
        try
        {
            using Hy4FlashTextModel model = Hy4FlashTextModel.Load(new CpuBackend(), dir, 64);
            using ISequenceState state = model.Generation.CreateSequenceState(new SequenceStateOptions { MaxSequenceTokens = 64 });
            using Tensor embeds = new(new TensorShape(1, 1, 48), DType.F32);
            Assert.Throws<NotSupportedException>(() =>
            {
                model.Generation.Prefill(new PrefillChunk(new[] { 3 }.AsMemory(), 0, Embeds: embeds), state);
            });
        }
        finally
        {
            Directory.Delete(dir, recursive: true);
        }
    }
}
