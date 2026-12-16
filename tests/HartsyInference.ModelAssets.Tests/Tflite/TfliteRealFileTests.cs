using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using HartsyInference.ModelAssets.Tflite;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.ModelAssets.Tests.Tflite;

/// <summary>Parses the five MusicCoCa graphs of google/magenta-realtime-3 (revision d432ee58) and checks every subgraph
/// against what LiteRT reported for the same files in the hartsy-ref:magenta image (tools/magenta, fixture
/// <c>Fixtures/Tflite/musiccoca_litert_structure.json</c>): tensor and operator counts, graph inputs and outputs, the
/// constant buffers, and sha256 digests of the full tensor listing and of the operator-code sequence.</summary>
[Trait("Category", "Integration")]
public sealed class TfliteRealFileTests
{
    private const string Directory = @"E:\Models\magenta-realtime-3\resources\musiccoca\";

    [PresentFileFact(Directory + "text_encoder.tflite")]
    public void TextEncoder_MatchesLiteRt() => AssertMatchesLiteRt("text_encoder.tflite");

    [PresentFileFact(Directory + "mapper.tflite")]
    public void Mapper_MatchesLiteRt() => AssertMatchesLiteRt("mapper.tflite");

    [PresentFileFact(Directory + "music_encoder.tflite")]
    public void MusicEncoder_MatchesLiteRt() => AssertMatchesLiteRt("music_encoder.tflite");

    [PresentFileFact(Directory + "audio_preprocessor.tflite")]
    public void AudioPreprocessor_MatchesLiteRt() => AssertMatchesLiteRt("audio_preprocessor.tflite");

    [PresentFileFact(Directory + "pretrained_vector_quantizer.tflite")]
    public void VectorQuantizer_MatchesLiteRt() => AssertMatchesLiteRt("pretrained_vector_quantizer.tflite");

    private static void AssertMatchesLiteRt(string fileName)
    {
        string fixturePath = Path.Combine(AppContext.BaseDirectory, "Fixtures", "Tflite",
            "musiccoca_litert_structure.json");
        using JsonDocument fixture = JsonDocument.Parse(File.ReadAllText(fixturePath));
        JsonElement expected = fixture.RootElement.GetProperty("files").GetProperty(fileName);
        using TfliteModel model = TfliteModel.Open(Directory + fileName);

        Assert.Equal(expected.GetProperty("version").GetUInt32(), model.SchemaVersion);
        Assert.Equal(expected.GetProperty("buffer_count").GetInt32(), model.Buffers.Count);
        JsonElement[] subgraphs = [.. expected.GetProperty("subgraphs").EnumerateArray()];
        Assert.Equal(subgraphs.Length, model.Subgraphs.Count);
        for (int s = 0; s < subgraphs.Length; s++)
        {
            JsonElement want = subgraphs[s];
            TfliteSubgraph got = model.Subgraphs[s];
            Assert.Equal(want.GetProperty("name").GetString(), got.Name);
            Assert.Equal(want.GetProperty("tensor_count").GetInt32(), got.Tensors.Count);
            Assert.Equal(want.GetProperty("op_count").GetInt32(), got.Operators.Count);
            Assert.Equal(Ints(want.GetProperty("inputs")), got.Inputs);
            Assert.Equal(Ints(want.GetProperty("outputs")), got.Outputs);

            int constants = 0;
            long constantBytes = 0;
            StringBuilder listing = new();
            foreach (TfliteTensor tensor in got.Tensors)
            {
                long bytes = model.Buffers[tensor.BufferIndex].Length;
                if (bytes > 0)
                {
                    constants++;
                    constantBytes += model.GetConstantBytes(tensor).Length;
                }
                listing.Append(tensor.Index).Append('|').Append(tensor.Name).Append('|')
                    .Append(tensor.Type.ToString().ToUpperInvariant()).Append('|')
                    .Append(string.Join(',', tensor.Shape)).Append('|').Append(bytes).Append('\n');
            }
            Assert.Equal(want.GetProperty("constant_count").GetInt32(), constants);
            Assert.Equal(want.GetProperty("constant_bytes").GetInt64(), constantBytes);
            Assert.Equal(want.GetProperty("listing_sha256").GetString(), Sha256(listing.ToString()));
            string codes = string.Join(',', got.Operators.Select(o => (int)o.BuiltinCode));
            Assert.Equal(want.GetProperty("op_codes_sha256").GetString(), Sha256(codes));

            foreach (JsonElement loop in want.GetProperty("while_ops").EnumerateArray())
            {
                TfliteOperator op = got.Operators[loop[0].GetInt32()];
                Assert.Equal(TfliteBuiltinOperator.While, op.BuiltinCode);
                Assert.Equal(Ints(loop[1]), op.Inputs);
                Assert.Equal(Ints(loop[2]), op.Outputs);
                int cond = op.BuiltinOptions.GetInt32(0);
                int body = op.BuiltinOptions.GetInt32(1);
                Assert.InRange(cond, 1, model.Subgraphs.Count - 1);
                Assert.InRange(body, 1, model.Subgraphs.Count - 1);
                Assert.NotEqual(cond, body);
            }
        }

        TfliteSubgraph main = model.Subgraphs[0];
        foreach (JsonElement input in expected.GetProperty("interpreter_inputs").EnumerateArray())
        {
            TfliteTensor tensor = main.Tensors[input.GetProperty("index").GetInt32()];
            Assert.Equal(input.GetProperty("name").GetString(), tensor.Name);
            Assert.Equal(Ints(input.GetProperty("shape")), tensor.Shape);
        }
    }

    private static int[] Ints(JsonElement array) => [.. array.EnumerateArray().Select(e => e.GetInt32())];

    private static string Sha256(string text) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
}
