using System.Buffers.Binary;
using System.Text.Json;
using HartsyInference.ThreeD.Document;
using HartsyInference.ThreeD.Geometry;

namespace HartsyInference.ThreeD.Io;

/// <summary>Writes a <see cref="MeshDocument"/> as a binary glTF 2.0: one node holding one mesh with a primitive per document primitive (POSITION, NORMAL, TEXCOORD_0, COLOR_0, 32-bit indices), the materials with their images embedded as they came, and the document's <c>asset.extras</c>. The document is static. A new skin can be supplied by <see cref="SkinnedGlbWriter"/>.</summary>
public static class MeshDocumentGlbWriter
{
    /// <summary>Serializes <paramref name="document"/>.</summary>
    public static byte[] Write(MeshDocument document) => Write(document, null);

    internal static byte[] Write(MeshDocument document, SkinnedGlbWriter.Binding? skin)
    {
        ArgumentNullException.ThrowIfNull(document);
        if (document.Primitives.Count == 0)
            throw new ArgumentException("The document has no primitives to write.", nameof(document));

        BufferBuilder bin = new();
        List<AccessorInfo> accessors = [];
        List<int[]> primitiveAccessors = [];
        int influenceOffset = 0;
        foreach (MeshPrimitive primitive in document.Primitives)
        {
            Mesh g = primitive.Geometry;
            int position = AddAccessor(bin, accessors, FloatBytes(g.Vertices), 5126, g.VertexCount, "VEC3", 34962, Bounds(g.Vertices));
            int normal = g.Normals?.Length != 3 * g.VertexCount ? -1 : AddAccessor(bin, accessors, FloatBytes(g.Normals), 5126, g.VertexCount, "VEC3", 34962, null);
            int uv = g.Uvs?.Length != 2 * g.VertexCount ? -1 : AddAccessor(bin, accessors, FloatBytes(g.Uvs), 5126, g.VertexCount, "VEC2", 34962, null);
            int colour = g.VertexColors?.Length != 3 * g.VertexCount ? -1 : AddAccessor(bin, accessors, FloatBytes(g.VertexColors), 5126, g.VertexCount, "VEC3", 34962, null);
            int index = AddAccessor(bin, accessors, IntBytes(g.Indices), 5125, g.Indices.Length, "SCALAR", 34963, null);
            int joints = -1, weights = -1;
            if (skin is not null)
            {
                int count = checked(g.VertexCount * SkinnedGlbWriter.Influences);
                ReadOnlySpan<float> influenceWeights = skin.Weights.AsSpan(influenceOffset, count);
                joints = AddAccessor(bin, accessors, SkinnedGlbWriter.JointBytes(skin.Joints.AsSpan(influenceOffset, count), influenceWeights),
                    5123, g.VertexCount, "VEC4", 34962, null);
                weights = AddAccessor(bin, accessors, FloatBytes(influenceWeights), 5126, g.VertexCount, "VEC4", 34962, null);
                influenceOffset += count;
            }
            primitiveAccessors.Add([position, normal, uv, colour, index, joints, weights]);
        }

        int bind = skin is null ? -1 : AddAccessor(bin, accessors, FloatBytes(SkinnedGlbWriter.InverseBind(skin.Bones)),
            5126, skin.Bones.Count, "MAT4", null, null);

        // glTF textures pair an image with a sampler. Store shared image bytes only once.
        Dictionary<MeshImage, int> textureIndex = [];
        Dictionary<byte[], int> imageIndex = [];
        List<(MeshImage Image, int View)> images = [];
        List<(int Source, int Sampler)> textures = [];
        List<MeshSampler> samplers = [];
        foreach (MeshImage image in document.Materials.SelectMany(m => m.Images))
        {
            if (!textureIndex.TryAdd(image, textures.Count))
                continue;
            if (imageIndex.TryAdd(image.Data, images.Count))
                images.Add((image, bin.AddView(image.Data, null)));
            int sampler = -1;
            if (image.Sampler != default && (sampler = samplers.IndexOf(image.Sampler)) < 0)
            {
                sampler = samplers.Count;
                samplers.Add(image.Sampler);
            }
            textures.Add((imageIndex[image.Data], sampler));
        }

        using MemoryStream stream = new();
        using (Utf8JsonWriter w = new(stream))
        {
            w.WriteStartObject();
            w.WriteStartObject("asset");
            w.WriteString("version", "2.0");
            w.WriteString("generator", "HartsyInference");
            if (document.AssetExtrasJson is not null)
            {
                w.WritePropertyName("extras");
                using JsonDocument extras = JsonDocument.Parse(document.AssetExtrasJson);
                extras.RootElement.WriteTo(w);
            }
            w.WriteEndObject();
            if (skin is not null)
                SkinnedGlbWriter.WriteNodes(w, skin.Bones, bind);
            else
            {
                w.WriteNumber("scene", 0);
                w.WriteStartArray("scenes");
                w.WriteStartObject();
                w.WriteStartArray("nodes");
                w.WriteNumberValue(0);
                w.WriteEndArray();
                w.WriteEndObject();
                w.WriteEndArray();
                w.WriteStartArray("nodes");
                w.WriteStartObject();
                w.WriteNumber("mesh", 0);
                w.WriteEndObject();
                w.WriteEndArray();
            }

            w.WriteStartArray("meshes");
            w.WriteStartObject();
            w.WriteStartArray("primitives");
            for (int p = 0; p < document.Primitives.Count; p++)
            {
                int[] a = primitiveAccessors[p];
                w.WriteStartObject();
                w.WriteStartObject("attributes");
                w.WriteNumber("POSITION", a[0]);
                if (a[1] >= 0) w.WriteNumber("NORMAL", a[1]);
                if (a[2] >= 0) w.WriteNumber("TEXCOORD_0", a[2]);
                if (a[3] >= 0) w.WriteNumber("COLOR_0", a[3]);
                if (skin is not null)
                {
                    w.WriteNumber("JOINTS_0", a[5]);
                    w.WriteNumber("WEIGHTS_0", a[6]);
                }
                w.WriteEndObject();
                w.WriteNumber("indices", a[4]);
                if ((uint)document.Primitives[p].Material < (uint)document.Materials.Count)
                    w.WriteNumber("material", document.Primitives[p].Material);
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WriteEndObject();
            w.WriteEndArray();

            if (document.Materials.Count > 0)
                WriteMaterials(w, document, textureIndex);
            if (images.Count > 0)
            {
                w.WriteStartArray("images");
                foreach ((MeshImage image, int view) in images)
                {
                    w.WriteStartObject();
                    w.WriteString("mimeType", image.MimeType);
                    w.WriteNumber("bufferView", view);
                    w.WriteEndObject();
                }
                w.WriteEndArray();
                w.WriteStartArray("textures");
                foreach ((int source, int sampler) in textures)
                {
                    w.WriteStartObject();
                    w.WriteNumber("source", source);
                    if (sampler >= 0) w.WriteNumber("sampler", sampler);
                    w.WriteEndObject();
                }
                w.WriteEndArray();
            }
            if (samplers.Count > 0)
            {
                w.WriteStartArray("samplers");
                foreach (MeshSampler sampler in samplers)
                {
                    w.WriteStartObject();
                    if (sampler.MagFilter is int mag) w.WriteNumber("magFilter", mag);
                    if (sampler.MinFilter is int min) w.WriteNumber("minFilter", min);
                    if (sampler.WrapS is int s) w.WriteNumber("wrapS", s);
                    if (sampler.WrapT is int t) w.WriteNumber("wrapT", t);
                    w.WriteEndObject();
                }
                w.WriteEndArray();
            }

            w.WriteStartArray("accessors");
            foreach (AccessorInfo a in accessors)
            {
                w.WriteStartObject();
                w.WriteNumber("bufferView", a.View);
                w.WriteNumber("componentType", a.ComponentType);
                w.WriteNumber("count", a.Count);
                w.WriteString("type", a.Type);
                if (a.Bounds is { } bounds)
                {
                    w.WriteStartArray("min");
                    foreach (float v in bounds.Min) w.WriteNumberValue(v);
                    w.WriteEndArray();
                    w.WriteStartArray("max");
                    foreach (float v in bounds.Max) w.WriteNumberValue(v);
                    w.WriteEndArray();
                }
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WriteStartArray("bufferViews");
            foreach (BufferView view in bin.Views)
            {
                w.WriteStartObject();
                w.WriteNumber("buffer", 0);
                w.WriteNumber("byteOffset", view.Offset);
                w.WriteNumber("byteLength", view.Length);
                if (view.Target is int target)
                    w.WriteNumber("target", target);
                w.WriteEndObject();
            }
            w.WriteEndArray();
            w.WriteStartArray("buffers");
            w.WriteStartObject();
            w.WriteNumber("byteLength", bin.Length);
            w.WriteEndObject();
            w.WriteEndArray();
            w.WriteEndObject();
        }
        return GlbContainer.Assemble(stream.ToArray(), bin.ToArray());
    }

    private static void WriteMaterials(Utf8JsonWriter w, MeshDocument document, Dictionary<MeshImage, int> textureIndex)
    {
        w.WriteStartArray("materials");
        foreach (MeshMaterial m in document.Materials)
        {
            w.WriteStartObject();
            if (m.Name.Length > 0)
                w.WriteString("name", m.Name);
            w.WriteStartObject("pbrMetallicRoughness");
            WriteFloats(w, "baseColorFactor", m.BaseColorFactor);
            if (m.BaseColor is not null)
                Texture(w, "baseColorTexture", textureIndex[m.BaseColor]);
            w.WriteNumber("metallicFactor", m.Metallic);
            w.WriteNumber("roughnessFactor", m.Roughness);
            if (m.MetallicRoughness is not null)
                Texture(w, "metallicRoughnessTexture", textureIndex[m.MetallicRoughness]);
            w.WriteEndObject();
            if (m.Normal is not null)
                Texture(w, "normalTexture", textureIndex[m.Normal]);
            if (m.Occlusion is not null)
                Texture(w, "occlusionTexture", textureIndex[m.Occlusion]);
            if (m.EmissiveFactor.Any(v => v != 0))
                WriteFloats(w, "emissiveFactor", m.EmissiveFactor);
            if (m.Emissive is not null)
                Texture(w, "emissiveTexture", textureIndex[m.Emissive]);
            if (m.AlphaMode != MeshAlphaMode.Opaque)
                w.WriteString("alphaMode", m.AlphaMode == MeshAlphaMode.Mask ? "MASK" : "BLEND");
            if (m.AlphaMode == MeshAlphaMode.Mask)
                w.WriteNumber("alphaCutoff", m.AlphaCutoff);
            if (m.DoubleSided)
                w.WriteBoolean("doubleSided", true);
            w.WriteEndObject();
        }
        w.WriteEndArray();
    }

    private static void Texture(Utf8JsonWriter w, string name, int texture)
    {
        w.WriteStartObject(name);
        w.WriteNumber("index", texture);
        w.WriteEndObject();
    }

    private static void WriteFloats(Utf8JsonWriter w, string name, float[] values)
    {
        w.WriteStartArray(name);
        foreach (float v in values)
            w.WriteNumberValue(v);
        w.WriteEndArray();
    }

    private static int AddAccessor(BufferBuilder bin, List<AccessorInfo> accessors, byte[] data, int componentType, int count, string type, int? target, (float[] Min, float[] Max)? bounds)
    {
        accessors.Add(new AccessorInfo(bin.AddView(data, target), componentType, count, type, bounds));
        return accessors.Count - 1;
    }

    private static (float[] Min, float[] Max) Bounds(float[] positions)
    {
        float[] min = [float.MaxValue, float.MaxValue, float.MaxValue], max = [float.MinValue, float.MinValue, float.MinValue];
        for (int i = 0; i < positions.Length; i += 3)
        {
            for (int k = 0; k < 3; k++)
            {
                min[k] = Math.Min(min[k], positions[i + k]);
                max[k] = Math.Max(max[k], positions[i + k]);
            }
        }
        return (min, max);
    }

    private static byte[] FloatBytes(ReadOnlySpan<float> values)
    {
        byte[] bytes = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * 4), values[i]);
        return bytes;
    }

    private static byte[] IntBytes(int[] values)
    {
        byte[] bytes = new byte[values.Length * 4];
        for (int i = 0; i < values.Length; i++)
            BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(i * 4), (uint)values[i]);
        return bytes;
    }

    private sealed record AccessorInfo(int View, int ComponentType, int Count, string Type, (float[] Min, float[] Max)? Bounds);

    private sealed record BufferView(int Offset, int Length, int? Target);

    /// <summary>The binary chunk under construction: each view starts on a four-byte boundary.</summary>
    private sealed class BufferBuilder
    {
        private readonly MemoryStream _stream = new();

        public List<BufferView> Views { get; } = [];

        public int Length => (int)_stream.Length;

        public int AddView(byte[] data, int? target)
        {
            while (_stream.Length % 4 != 0)
                _stream.WriteByte(0);
            Views.Add(new BufferView((int)_stream.Length, data.Length, target));
            _stream.Write(data);
            return Views.Count - 1;
        }

        public byte[] ToArray()
        {
            while (_stream.Length % 4 != 0)
                _stream.WriteByte(0);
            return _stream.ToArray();
        }
    }
}
