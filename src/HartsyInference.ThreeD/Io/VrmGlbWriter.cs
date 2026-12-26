using System.Text.Json;
using System.Text.Json.Nodes;
using HartsyInference.Core.Exceptions;

namespace HartsyInference.ThreeD.Io;

/// <summary>Converts a self-contained rigged GLB in a metric humanoid rest pose to an author-only VRM 1.0.
/// The caller verifies orientation, pose, rights and anatomical labels. No skinning or pose is inferred.</summary>
public static class VrmGlbWriter
{
    private const string Extension = "VRMC_vrm";
    private static readonly (string Slot, string? Parent)[] Required =
    [
        ("hips", null), ("spine", "hips"), ("head", "spine"),
        ("leftUpperLeg", "hips"), ("leftLowerLeg", "leftUpperLeg"), ("leftFoot", "leftLowerLeg"),
        ("rightUpperLeg", "hips"), ("rightLowerLeg", "rightUpperLeg"), ("rightFoot", "rightLowerLeg"),
        ("leftUpperArm", "spine"), ("leftLowerArm", "leftUpperArm"), ("leftHand", "leftLowerArm"),
        ("rightUpperArm", "spine"), ("rightLowerArm", "rightUpperArm"), ("rightHand", "rightLowerArm")
    ];

    private static readonly HashSet<string> Presets = new(StringComparer.Ordinal)
    {
        "happy", "angry", "sad", "relaxed", "surprised", "aa", "ih", "ou", "ee", "oh", "blink", "blinkLeft", "blinkRight",
        "lookUp", "lookDown", "lookLeft", "lookRight", "neutral"
    };

    /// <summary>The fifteen mandatory humanoid slots supported by this writer, in parent-first order.</summary>
    public static IReadOnlyList<string> BoneNames { get; } = Array.AsReadOnly(Required.Select(item => item.Slot).ToArray());

    /// <summary>Supported expression names, in ordinal order.</summary>
    public static IReadOnlyList<string> ExpressionNames { get; } = Array.AsReadOnly(Presets.Order(StringComparer.Ordinal).ToArray());

    /// <summary>Writes the VRM extension and retains the binary chunk. Clips, cameras and tangents are omitted.
    /// Uses the VRM 1.0 license defaults, including author-only use and no redistribution.</summary>
    public static byte[] Write(byte[] glb, VrmAvatar avatar)
    {
        ArgumentNullException.ThrowIfNull(avatar);
        if (string.IsNullOrWhiteSpace(avatar.Name) || avatar.Authors is not { Count: > 0 } || avatar.Authors.Any(string.IsNullOrWhiteSpace))
            throw new HartsyInferenceException("Provide an avatar name and at least one author.");
        try
        {
            GlbContainer.Chunks chunks = GlbContainer.Split(glb);
            JsonObject root = JsonNode.Parse(chunks.Json)?.AsObject() ?? throw new HartsyInferenceException("Missing GLB document.");
            if (root["asset"]?["version"]?.GetValue<string>() != "2.0" || root["buffers"] is not JsonArray { Count: 1 } buffers
                || buffers[0]?["uri"] is not null || chunks.BinLength == 0
                || (root["images"] is JsonArray images && images.Any(image => image?["bufferView"] is null || image["uri"] is not null)))
                throw new HartsyInferenceException("Export needs a GLB 2.0 with embedded geometry and images.");
            JsonObject extensions = (root["extensions"] ??= new JsonObject()).AsObject();
            JsonArray used = (root["extensionsUsed"] ??= new JsonArray()).AsArray();
            if (extensions.ContainsKey(Extension) || extensions.ContainsKey("VRM") || used.Any(name => name?.GetValue<string>() is Extension or "VRM"))
                throw new HartsyInferenceException("This file already declares VRM metadata. Keep its original author and license.");
            JsonArray nodes = root["nodes"]?.AsArray() ?? throw new HartsyInferenceException("Missing GLB nodes.");
            JsonArray meshes = root["meshes"]?.AsArray() ?? throw new HartsyInferenceException("Missing GLB meshes.");
            int[] parents = SceneParents(root, nodes);
            JsonObject bones = HumanBones(root, nodes, parents, avatar.Bones);
            JsonObject vrm = new()
            {
                ["specVersion"] = "1.0",
                ["meta"] = new JsonObject
                {
                    ["name"] = avatar.Name.Trim(), ["authors"] = JsonSerializer.SerializeToNode(avatar.Authors.Select(name => name.Trim()).ToArray()),
                    ["licenseUrl"] = "https://vrm.dev/licenses/1.0/", ["avatarPermission"] = "onlyAuthor", ["allowRedistribution"] = false
                },
                ["humanoid"] = new JsonObject { ["humanBones"] = bones }
            };
            if (avatar.Expressions is { Count: > 0 })
                vrm["expressions"] = Expressions(avatar.Expressions, nodes, meshes, parents);
            extensions[Extension] = vrm;
            used.Add(Extension);
            RemoveUnused(root, nodes, meshes);
            return GlbContainer.ReplaceJson(glb, JsonSerializer.SerializeToUtf8Bytes(root));
        }
        catch (Exception ex) when (ex is JsonException or InvalidOperationException or ArgumentException or FormatException or OverflowException)
        {
            throw new HartsyInferenceException("Invalid GLB structure for VRM export.", ex);
        }
    }

    // -2 means outside the selected scene, -1 is a scene root. Iterate to bound stack use on deep files.
    private static int[] SceneParents(JsonObject root, JsonArray nodes)
    {
        int scene = root["scene"]?.GetValue<int>() ?? 0;
        if (root["scenes"]?[scene]?["nodes"] is not JsonArray roots)
            throw new HartsyInferenceException("Missing GLB scene.");
        int[] parents = new int[nodes.Count];
        Array.Fill(parents, -2);
        Queue<int> pending = new();
        AddChildren(roots, -1);
        while (pending.TryDequeue(out int index))
        {
            if (nodes[index]?["children"] is JsonArray children) AddChildren(children, index);
        }
        return parents;

        void AddChildren(JsonArray children, int parent)
        {
            foreach (JsonNode? child in children)
            {
                int id = child?.GetValue<int>() ?? -1;
                if ((uint)id >= nodes.Count || parents[id] != -2 || nodes[id] is not JsonObject)
                    throw new HartsyInferenceException("The GLB scene has a missing, repeated or cyclic node.");
                parents[id] = parent;
                pending.Enqueue(id);
            }
        }
    }

    private static JsonObject HumanBones(JsonObject root, JsonArray nodes, int[] parents, IReadOnlyDictionary<string, int> mapping)
    {
        if (mapping is null || mapping.Count != Required.Length || mapping.Keys.Any(key => !BoneNames.Contains(key)))
            throw new HartsyInferenceException("Map exactly the fifteen required VRM bones.");
        HashSet<int> joints = [];
        for (int i = 0; i < nodes.Count; i++)
        {
            if (parents[i] == -2 || nodes[i]?["mesh"] is null || nodes[i]?["skin"] is not JsonNode skin) continue;
            if (root["skins"]?[skin.GetValue<int>()]?["joints"] is JsonArray list)
                foreach (JsonNode? joint in list) joints.Add(joint?.GetValue<int>() ?? -1);
        }
        JsonObject result = [];
        HashSet<int> mapped = [.. mapping.Values];
        if (mapped.Count != Required.Length)
            throw new HartsyInferenceException("Each humanoid slot needs its own joint.");
        foreach ((string slot, string? parent) in Required)
        {
            int id = mapping[slot];
            if ((uint)id >= nodes.Count || parents[id] == -2 || !joints.Contains(id))
                throw new HartsyInferenceException($"The {slot} node must be a joint of a visible skin.");
            JsonNode node = nodes[id]!;
            if (node["matrix"] is not null || node["scale"] is JsonNode scale && (scale is not JsonArray { Count: 3 } values
                || values.Any(value => value?.GetValue<float>() is not (> 0 and <= float.MaxValue))))
                throw new HartsyInferenceException($"The {slot} joint needs a positive scale and separate transforms.");
            int ancestor = parents[id];
            while (ancestor >= 0 && !mapped.Contains(ancestor)) ancestor = parents[ancestor];
            if (ancestor != (parent is null ? -1 : mapping[parent]))
                throw new HartsyInferenceException($"Check the {slot} hierarchy. Expected nearest mapped parent: {parent ?? "none"}.");
            result[slot] = new JsonObject { ["node"] = id };
        }
        return result;
    }

    private static JsonObject Expressions(IReadOnlyList<VrmMorphBinding> bindings, JsonArray nodes, JsonArray meshes, int[] parents)
    {
        JsonObject preset = [];
        HashSet<(string, int, int)> seen = [];
        foreach (VrmMorphBinding bind in bindings)
        {
            if (!Presets.Contains(bind.Preset) || !seen.Add((bind.Preset, bind.Node, bind.Index)) || !(bind.Weight >= 0 && bind.Weight <= 1)
                || (uint)bind.Node >= nodes.Count || parents[bind.Node] == -2 || nodes[bind.Node]?["mesh"] is not JsonNode mesh
                || meshes[mesh.GetValue<int>()]?["primitives"] is not JsonArray { Count: > 0 } primitives
                || primitives.Any(p => p?["targets"] is not JsonArray targets || (uint)bind.Index >= targets.Count))
                throw new HartsyInferenceException($"Invalid or duplicate expression binding for '{bind.Preset}'.");
            JsonNode expression = preset[bind.Preset] ??= new JsonObject { ["morphTargetBinds"] = new JsonArray() };
            expression["morphTargetBinds"]!.AsArray().Add(new JsonObject { ["node"] = bind.Node, ["index"] = bind.Index, ["weight"] = bind.Weight });
        }
        return new JsonObject { ["preset"] = preset };
    }

    private static void RemoveUnused(JsonObject root, JsonArray nodes, JsonArray meshes)
    {
        root.Remove("animations");
        root.Remove("cameras");
        foreach (JsonNode? node in nodes) node?.AsObject().Remove("camera");
        foreach (JsonNode? mesh in meshes)
        {
            if (mesh?["primitives"] is not JsonArray primitives) continue;
            foreach (JsonNode? primitive in primitives)
            {
                primitive?["attributes"]?.AsObject().Remove("TANGENT");
                if (primitive?["targets"] is JsonArray targets)
                    foreach (JsonNode? target in targets) target?.AsObject().Remove("TANGENT");
            }
        }
    }
}
