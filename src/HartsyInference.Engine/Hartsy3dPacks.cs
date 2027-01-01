using HartsyInference.Core.Configuration;
using HartsyInference.Engine.Registry;

namespace HartsyInference.Engine;

/// <summary>Map a catalog file to a public Hartsy pack member without accepting a configurable origin.</summary>
internal static class Hartsy3dPacks
{
    // A request profile cannot turn off the host's source restriction.
    private static string? Settings => EngineKnobs.Hartsy3dPacks.HostValue is { Length: > 0 } host ? host : EngineKnobs.Hartsy3dPacks.Value;

    /// <summary>Whether the catalog offers the Hartsy-only install path.</summary>
    internal static bool Enabled => !string.IsNullOrEmpty(Settings);

    /// <summary>Paint can bake directly when the separate Real-ESRGAN upscaler is disabled.</summary>
    internal static bool SkipUpscaler(ModelAsset asset) => asset.Role == "upscaler" && asset.TargetSubdir == "3D/hunyuan3d-paint21"
        && Enabled && !EngineKnobs.PaintUpscaleViews.Value;

    /// <summary>Return null only for ordinary installs. Missing or invalid pack mappings must never select upstream.</summary>
    internal static string? Url(ModelAsset asset)
    {
        string? settings = Settings;
        if (string.IsNullOrEmpty(settings))
        {
            if (asset.TargetSubdir == "3D/unirig")
                throw new InvalidOperationException("UniRig downloads require paths.hartsy3dPacks.");
            return null;
        }
        // Several mesh models share encoders and matting weights outside 3D/.
        string subdir = asset.TargetSubdir.Replace('\\', '/');
        string[] folder = subdir.Split('/', 3);
        if (!folder[0].Equals("3D", StringComparison.OrdinalIgnoreCase) && !ModelCatalog.All.Any(entry =>
            (entry.Modality == Modality.Mesh || entry.Id == "rmbg")
            && entry.Assets.Any(file => file.TargetSubdir.Equals(subdir, StringComparison.OrdinalIgnoreCase))))
            return null;
        if (folder.Length < 2 || folder[1].Length == 0)
            throw new InvalidOperationException("A Hartsy pack requires a model folder.");
        string key = folder[1].ToLowerInvariant();
        Dictionary<string, Guid> packs = new(StringComparer.OrdinalIgnoreCase);
        foreach (string item in settings.Split(','))
        {
            string[] pair = item.Split('=', StringSplitOptions.TrimEntries);
            if (pair.Length != 2 || pair[0].Length == 0 || !Guid.TryParseExact(pair[1], "D", out Guid id)
                || id == Guid.Empty || !packs.TryAdd(pair[0], id))
                throw new InvalidOperationException("paths.hartsy3dPacks requires unique folder=guid pairs separated by commas.");
        }
        if (!packs.TryGetValue(key, out Guid pack))
            throw new InvalidOperationException($"No Hartsy pack for '{key}' in paths.hartsy3dPacks. Cannot install '{asset.FileName}'.");

        string path = asset.Repack?.MirrorPath ?? $"{key}/{(folder.Length > 2 ? folder[2] + "/" : "")}{asset.FileName}";
        string[] segments = path.Split('/');
        if (segments.Any(s => s is "" or "." or ".." || s.Contains('\\')))
            throw new InvalidOperationException($"Invalid pack member path for '{key}'.");
        return $"https://hartsy.ai/download/{pack:D}/pack/" + string.Join('/', segments.Select(Uri.EscapeDataString));
    }

    /// <summary>Follow the web seed to the download proxy and, for signed model downloads, Hartsy storage.</summary>
    internal static async Task<HttpResponseMessage> OpenAsync(HttpClient http, Uri uri, CancellationToken ct)
    {
        for (int hop = 0; hop <= 2; hop++)
        {
            if (uri.Scheme != Uri.UriSchemeHttps || !uri.IsDefaultPort || uri.UserInfo.Length != 0
                || uri.IdnHost is not ("hartsy.ai" or "storage.hartsy.ai"))
                throw new HttpRequestException("Hartsy pack download refused a non-Hartsy redirect.");
            HttpResponseMessage response = await http.GetAsync(uri, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if ((int)response.StatusCode is < 300 or >= 400 || response.Headers.Location is not Uri next)
                return response;
            response.Dispose();
            uri = new Uri(uri, next);
        }
        throw new HttpRequestException("Too many Hartsy pack redirects.");
    }
}
