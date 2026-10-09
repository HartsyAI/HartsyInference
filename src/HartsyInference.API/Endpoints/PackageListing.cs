using HartsyInference.Engine;
using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.API.Endpoints;

/// <summary>The <c>/admin/packages?root=</c> route: the text model packages under a directory, discovered from disk. Nothing is loaded.</summary>
internal static class PackageListing
{
    /// <summary>Lists the packages under <paramref name="root"/>, or under the default text folder (<c>llm</c> in the models root) when none is given. A root that is given but does not exist is a 404; a default folder that does not exist lists nothing.</summary>
    public static IResult Respond(string? root)
    {
        bool explicitRoot = !string.IsNullOrWhiteSpace(root);
        string scanRoot;
        try
        {
            scanRoot = Path.GetFullPath(explicitRoot ? root! : Path.Combine(RepoPaths.ModelsRoot(), "llm"));
        }
        catch (Exception ex) when (ex is ArgumentException or NotSupportedException)
        {
            return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status400BadRequest, $"'{root}' is not a valid path: {ex.Message}", "invalid_request_error");
        }
        if (explicitRoot && !Directory.Exists(scanRoot))
            return HartsyInferenceServiceExtensions.Problem(StatusCodes.Status404NotFound, $"'{scanRoot}' is not a directory.", "invalid_request_error");

        return Results.Ok(new PackageListResponse
        {
            Root = scanRoot,
            Packages = [.. TextPackageDiscovery.Discover(scanRoot).Select(ToDto)],
        });
    }

    /// <summary>The wire shape of one discovered package.</summary>
    internal static PackageDto ToDto(TextModelPackage package) => new()
    {
        Id = package.Id,
        Format = package.Format switch
        {
            TextPackageFormat.SafetensorsShards => "safetensors_shards",
            TextPackageFormat.SplitGguf => "split_gguf",
            _ => "gguf",
        },
        Path = package.EntryPath,
        Files = package.Files,
        TotalBytes = package.TotalBytes,
        Family = package.Family,
        Quant = package.Quant,
        Sidecars = [.. package.Sidecars.Select(s => new SidecarDto { Role = s.Role, Path = s.Path })],
        Capabilities = new CapabilitiesDto { Speculation = package.Speculation.Supported, SpeculationReason = package.Speculation.Reason },
        Problems = package.Problems,
    };
}
