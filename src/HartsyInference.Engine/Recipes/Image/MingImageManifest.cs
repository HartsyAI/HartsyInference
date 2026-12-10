namespace HartsyInference.Engine.Recipes.Image;

/// <summary>The release a Ming-Image weight file belongs to. <see cref="Unidentified"/> is a result only: a directory whose
/// transformer is not in <see cref="MingImageManifest"/> has no release, and a folder or file name never supplies one.</summary>
public enum MingImageRelease
{
    /// <summary>No manifest entry and no caller variant names the release.</summary>
    Unidentified = 0,

    /// <summary>Ming-Image 0.1 (<c>Comfy-Org/Ming-Image</c>, 2026 releases).</summary>
    V0_1,

    /// <summary>Ming-Image 0.2 (<c>inclusionAI/Ming-Image-0.2-Design</c>).</summary>
    V0_2,
}

/// <summary>What a Ming-Image transformer does: text-to-image (<c>zero_masked</c> padding, one frame) or layer decomposition
/// (<c>learned</c> padding, multi-frame output). Upstream <c>inference_profile.py</c> accepts exactly these two pairs.</summary>
public enum MingImageCapability
{
    /// <summary>Design: <c>zero_masked</c> padding, single frame. Upstream profile <c>generation_edit</c>.</summary>
    Design,

    /// <summary>Design-Layer: <c>learned</c> padding, multi-frame. Upstream profile <c>layer_decompose</c>.</summary>
    DesignLayer,
}

/// <summary>The three component kinds a Ming-Image package is made of.</summary>
public enum MingImageComponentKind
{
    /// <summary>The DiT (Z-Image S3-DiT layout).</summary>
    Transformer,

    /// <summary>The Ling-mini-2.0 text encoder with connector and projectors.</summary>
    TextEncoder,

    /// <summary>The Qwen-Image VAE with a 4-channel decoder head.</summary>
    Vae,
}

/// <summary>One Comfy-Org Ming-Image file the engine identifies by SHA-256. <see cref="Bytes"/> is checked before any hash is
/// read, so a file of another size is never hashed against this entry.</summary>
/// <param name="FileName">The file name in the Comfy-Org repository (<c>Comfy-Org/Ming-Image</c>).</param>
/// <param name="Bytes">The exact file size.</param>
/// <param name="Sha256">The SHA-256 of the file: the Hugging Face LFS object id, read from the repository's API metadata on 2026-12-04 (no download).</param>
/// <param name="Kind">The component this file is.</param>
/// <param name="Release">The release it belongs to; null for the VAE, which the two releases share.</param>
/// <param name="Capability">For a transformer, the capability its weights carry; null otherwise.</param>
/// <param name="LayerTextEncoder">True for a text encoder that pairs only with a Design-Layer transformer (its file name carries <c>_layer_</c>).</param>
public sealed record MingImageFile(string FileName, long Bytes, string Sha256, MingImageComponentKind Kind,
    MingImageRelease? Release, MingImageCapability? Capability = null, bool LayerTextEncoder = false);

/// <summary>The version-controlled manifest of Ming-Image files the engine identifies: sha256 → release, capability and pairing.
/// Every row is cross-checked against the repository's file list; the 0.1 and 0.2 files have identical tensor names and shapes,
/// so only the hash tells them apart. Consumers call <see cref="FindBySha256"/> after a size match.</summary>
public static class MingImageManifest
{
    /// <summary>The repository the manifest describes.</summary>
    public const string Repository = "Comfy-Org/Ming-Image";

    /// <summary>The licence recorded for every file (model card and repository <c>LICENSE</c>): MIT, ungated.</summary>
    public const string Licence = "MIT";

    public static readonly MingImageFile Dit01DesignBf16 = new("ming_image_0.1_design_bf16.safetensors", 12309858664,
        "8781c6fc679f1812ad318cc7fd84c4d05a23b3571b9a7efeff73a92054ef4659", MingImageComponentKind.Transformer,
        MingImageRelease.V0_1, MingImageCapability.Design);

    public static readonly MingImageFile Dit01DesignInt8ConvRot = new("ming_image_0.1_design_int8_convrot.safetensors", 6175239953,
        "0d3f5bcc6d2cb830578ea6d0925b30b9fb66058bcb651cc8633e60760dceb1d0", MingImageComponentKind.Transformer,
        MingImageRelease.V0_1, MingImageCapability.Design);

    public static readonly MingImageFile Dit01DesignLayerBf16 = new("ming_image_0.1_design_layer_bf16.safetensors", 12309874192,
        "31c588e279f0dd461d3366ae7e21b4a0f6926fbc8b5a1f6580ab899a761be34a", MingImageComponentKind.Transformer,
        MingImageRelease.V0_1, MingImageCapability.DesignLayer);

    public static readonly MingImageFile Dit01DesignLayerInt8ConvRot = new("ming_image_0.1_design_layer_int8_convrot.safetensors", 6175255481,
        "ef3f306c7981ac477f1fc28693144338ea35fb3f17cb0954c570553f53727a92", MingImageComponentKind.Transformer,
        MingImageRelease.V0_1, MingImageCapability.DesignLayer);

    public static readonly MingImageFile Dit02DesignBf16 = new("ming_image_0.2_design_bf16.safetensors", 12309858664,
        "a1c168101f77348673a22106e81c5e3247a14035c1ce4f90a166af394fcabb03", MingImageComponentKind.Transformer,
        MingImageRelease.V0_2, MingImageCapability.Design);

    public static readonly MingImageFile Dit02DesignInt8ConvRot = new("ming_image_0.2_design_int8_convrot.safetensors", 6175239953,
        "40732a86d99e47df8decc99acdee45ee42fd5d7ea6d3c70d5b6d40ec999a55a1", MingImageComponentKind.Transformer,
        MingImageRelease.V0_2, MingImageCapability.Design);

    public static readonly MingImageFile Dit02DesignLayerBf16 = new("ming_image_0.2_design_layer_bf16.safetensors", 12309874192,
        "bc34dde58843b8c43e2969b79ce6178a4c21472494a05db6912dfc252b381113", MingImageComponentKind.Transformer,
        MingImageRelease.V0_2, MingImageCapability.DesignLayer);

    public static readonly MingImageFile Dit02DesignLayerInt8ConvRot = new("ming_image_0.2_design_layer_int8_convrot.safetensors", 6175255481,
        "b5fab38660e0350634a199a04f39b019ec5fe0d134b60934a3541bf28dd5b86f", MingImageComponentKind.Transformer,
        MingImageRelease.V0_2, MingImageCapability.DesignLayer);

    public static readonly MingImageFile TextEncoder01Bf16 = new("ming_image_0.1_ling_mini_2.0_bf16.safetensors", 36677768245,
        "7eccad21934f2e6d9103b5c589a448082e89f7b5b73a6b9c6d0332be7de26c1e", MingImageComponentKind.TextEncoder, MingImageRelease.V0_1);

    public static readonly MingImageFile TextEncoder01Int8ConvRot = new("ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors", 19507670525,
        "9d9f31cfce37c24ae1589287f5c33bd9dda80e14ddf773b5e17a0bb69c8cc4b1", MingImageComponentKind.TextEncoder, MingImageRelease.V0_1);

    public static readonly MingImageFile TextEncoder01W4A8 = new("ming_image_0.1_ling_mini_2.0_w4a8.safetensors", 12813574339,
        "91de4cd0718bec1452b74ff3b0df0dfde280493dab384f0eb4007c18bf932ccd", MingImageComponentKind.TextEncoder, MingImageRelease.V0_1);

    public static readonly MingImageFile TextEncoder01LayerBf16 = new("ming_image_0.1_ling_mini_2.0_layer_bf16.safetensors", 36677768245,
        "09c1474738712b275fc0ed4e77f534196fe6ed676655428c865b552b48cf157a", MingImageComponentKind.TextEncoder,
        MingImageRelease.V0_1, LayerTextEncoder: true);

    public static readonly MingImageFile TextEncoder01LayerInt8ConvRot = new("ming_image_0.1_ling_mini_2.0_layer_int8_convrot.safetensors", 19507670525,
        "086324b766a04844dc918866e48e40b5cede499d869ac3fa05ceaa87ad7c6850", MingImageComponentKind.TextEncoder,
        MingImageRelease.V0_1, LayerTextEncoder: true);

    public static readonly MingImageFile TextEncoder02Int8ConvRot = new("ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors", 19507670525,
        "ea4403f8b20a46585273e277ea3ce505e0b96469e0b6ff3e9884654691fd9310", MingImageComponentKind.TextEncoder, MingImageRelease.V0_2);

    public static readonly MingImageFile TextEncoder02W4A8 = new("ming_image_0.2_ling_mini_2.0_w4a8.safetensors", 12813574339,
        "568f398909e5333877f8eae6167f97550541b6b568cf130da7b6900083c20cb0", MingImageComponentKind.TextEncoder, MingImageRelease.V0_2);

    public static readonly MingImageFile TextEncoder02LayerBf16 = new("ming_image_0.2_ling_mini_2.0_layer_bf16.safetensors", 36677768245,
        "8abba0b3525ee78c01cd04c9158f2d0266128ca13e1830d0c4e3f56e7d1c8559", MingImageComponentKind.TextEncoder,
        MingImageRelease.V0_2, LayerTextEncoder: true);

    public static readonly MingImageFile TextEncoder02LayerInt8ConvRot = new("ming_image_0.2_ling_mini_2.0_layer_int8_convrot.safetensors", 19507670525,
        "7fa50b3b2eafc0013a0d5eeade692007f841218c751893c0944f9f318253edca", MingImageComponentKind.TextEncoder,
        MingImageRelease.V0_2, LayerTextEncoder: true);

    public static readonly MingImageFile TextEncoder02LayerW4A8 = new("ming_image_0.2_ling_mini_2.0_layer_w4a8.safetensors", 12813574339,
        "9a150919e3066f65d6612a46c501980c7c248e80f1c08859030fec9092e436f6", MingImageComponentKind.TextEncoder,
        MingImageRelease.V0_2, LayerTextEncoder: true);

    /// <summary>The VAE both releases use: the Qwen-Image VAE with a 4-channel decoder head, bf16.</summary>
    public static readonly MingImageFile Vae = new("ming_image_vae_bf16.safetensors", 253816696,
        "7f5bed402dc8c77dc2e0ab1929a85d4df433b7cf7b599dfa8c353da98db0b90a", MingImageComponentKind.Vae, Release: null);

    /// <summary>Every identified file, in repository order.</summary>
    public static IReadOnlyList<MingImageFile> All { get; } =
    [
        Dit01DesignBf16, Dit01DesignInt8ConvRot, Dit01DesignLayerBf16, Dit01DesignLayerInt8ConvRot,
        Dit02DesignBf16, Dit02DesignInt8ConvRot, Dit02DesignLayerBf16, Dit02DesignLayerInt8ConvRot,
        TextEncoder01Bf16, TextEncoder01Int8ConvRot, TextEncoder01W4A8, TextEncoder01LayerBf16, TextEncoder01LayerInt8ConvRot,
        TextEncoder02Int8ConvRot, TextEncoder02W4A8, TextEncoder02LayerBf16, TextEncoder02LayerInt8ConvRot, TextEncoder02LayerW4A8,
        Vae,
    ];

    /// <summary>The manifest row whose size and SHA-256 both match, or null. Only entries of <paramref name="bytes"/> are compared, so
    /// the hash is needed only when some row has that size.</summary>
    public static MingImageFile? FindBySha256(long bytes, string sha256) =>
        All.FirstOrDefault(file => file.Bytes == bytes
            && string.Equals(file.Sha256, sha256, StringComparison.OrdinalIgnoreCase));

    /// <summary>Whether any row has exactly this size, so a caller knows a hash is worth reading.</summary>
    public static bool HasSize(long bytes) => All.Any(file => file.Bytes == bytes);
}
