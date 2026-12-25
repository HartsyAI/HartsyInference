using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Core.Exceptions;
using HartsyInference.ThreeD.Geometry;
using HartsyInference.ThreeD.Io;

namespace HartsyInference.ThreeD.Tests.Io;

public sealed class VrmGlbWriterTests
{
    private static (byte[] Glb, VrmAvatar Avatar) Fixture()
    {
        Mesh mesh = new() { Vertices = [0, 0, 0, 1, 0, 0, 0, 2, 0], Indices = [0, 1, 2] };
        int[] parents = [-1, 0, 1, 0, 3, 4, 0, 6, 7, 1, 9, 10, 1, 12, 13];
        SkinnedBone[] bones = parents.Select((parent, i) => new SkinnedBone($"bone_{i}", parent, (0, i, 0), (0, i + 1, 0))).ToArray();
        byte[] glb = SkinnedGlbWriter.Write(mesh, bones, new int[12], [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]);
        JsonObject doc = Parse(glb);
        JsonArray joints = doc["skins"]![0]!["joints"]!.AsArray();
        Dictionary<string, int> mapping = [];
        for (int i = 0; i < parents.Length; i++)
            mapping.Add(VrmGlbWriter.BoneNames[i], joints[i]!.GetValue<int>());
        return (glb, new VrmAvatar { Name = "Test", Authors = ["Author"], Bones = mapping });
    }

    private static JsonObject Parse(byte[] glb) => JsonNode.Parse(GlbContainer.Split(glb).Json)!.AsObject();

    private static byte[] Modify(byte[] glb, Action<JsonObject> edit)
    {
        JsonObject root = Parse(glb);
        edit(root);
        return GlbContainer.ReplaceJson(glb, JsonSerializer.SerializeToUtf8Bytes(root));
    }

    [Fact]
    public void PreservesSkinAndBufferAndSetsAuthorOnlyMetadata()
    {
        (byte[] source, VrmAvatar avatar) = Fixture();
        byte[] result = VrmGlbWriter.Write(source, avatar);
        JsonObject root = Parse(result);
        JsonNode vrm = root["extensions"]!["VRMC_vrm"]!;
        Assert.Equal("1.0", vrm["specVersion"]!.GetValue<string>());
        Assert.Equal("Author", vrm["meta"]!["authors"]![0]!.GetValue<string>());
        Assert.Equal("onlyAuthor", vrm["meta"]!["avatarPermission"]!.GetValue<string>());
        Assert.False(vrm["meta"]!["allowRedistribution"]!.GetValue<bool>());
        Assert.Null(vrm["expressions"]);
        Assert.Equal(15, vrm["humanoid"]!["humanBones"]!.AsObject().Count);
        foreach ((string slot, int node) in avatar.Bones)
            Assert.Equal(node, vrm["humanoid"]!["humanBones"]![slot]!["node"]!.GetValue<int>());
        Assert.True(JsonNode.DeepEquals(Parse(source)["skins"], root["skins"]));
        Assert.Equal(source[GlbContainer.Split(source).BinOffset..], result[GlbContainer.Split(result).BinOffset..]);
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(result, avatar));
    }

    [Fact]
    public void MapsMorphWeightsAndOmitsUnsupportedSceneState()
    {
        (byte[] source, VrmAvatar avatar) = Fixture();
        int mesh = Parse(source)["nodes"]!.AsArray().TakeWhile(node => node!["mesh"] is null).Count();
        byte[] input = Modify(source, root =>
        {
            root["animations"] = new JsonArray();
            root["cameras"] = new JsonArray();
            root["nodes"]![mesh]!["camera"] = 0;
            root["meshes"]![0]!["primitives"]![0]!["targets"] = new JsonArray(new JsonObject { ["POSITION"] = 0, ["TANGENT"] = 1 });
        });
        VrmMorphBinding blink = new("blink", mesh, 0, 0.75f);
        JsonObject result = Parse(VrmGlbWriter.Write(input, avatar with { Expressions = [blink] }));
        JsonNode presets = result["extensions"]!["VRMC_vrm"]!["expressions"]!["preset"]!;
        Assert.Equal(0.75f, presets["blink"]!["morphTargetBinds"]![0]!["weight"]!.GetValue<float>());
        Assert.Null(result["animations"]);
        Assert.Null(result["cameras"]);
        Assert.Null(result["nodes"]![mesh]!["camera"]);
        Assert.Null(result["meshes"]![0]!["primitives"]![0]!["targets"]![0]!["TANGENT"]);
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(input, avatar with { Expressions = [blink, blink] }));
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(source, avatar with { Expressions = [blink] }));
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(input, avatar with { Expressions = [blink with { Weight = float.NaN }] }));
    }

    [Fact]
    public void RejectsAmbiguousIncompleteAndCrossedAssignments()
    {
        (byte[] glb, VrmAvatar avatar) = Fixture();
        Dictionary<string, int> slots = new(avatar.Bones);
        VrmAvatar changed = avatar with { Bones = slots };
        (slots["leftFoot"], slots["rightFoot"]) = (slots["rightFoot"], slots["leftFoot"]);
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(glb, changed));
        slots["leftFoot"] = slots["rightFoot"];
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(glb, changed));
        slots.Remove("rightFoot");
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(glb, changed));
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(glb, avatar with { Authors = [" "] }));
    }

    [Theory]
    [InlineData("scale")]
    [InlineData("cycle")]
    [InlineData("external")]
    [InlineData("legacy")]
    public void RejectsInvalidSkeletonsAndUnsafeConversions(string kind)
    {
        (byte[] source, VrmAvatar avatar) = Fixture();
        int head = avatar.Bones["head"];
        byte[] input = Modify(source, root =>
        {
            if (kind == "scale") root["nodes"]![head]!["scale"] = new JsonArray(1, 0, 1);
            if (kind == "cycle") root["nodes"]![head]!["children"] = new JsonArray(avatar.Bones["hips"]);
            if (kind == "external") root["buffers"]![0]!["uri"] = "external.bin";
            if (kind == "legacy") root["extensions"] = new JsonObject { ["VRM"] = new JsonObject() };
        });
        Assert.Throws<HartsyInferenceException>(() => VrmGlbWriter.Write(input, avatar));
    }
}
