using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;

namespace HartsyInference.OpParity;

/// <summary>Fixture files on disk: <c>{root}/{family}/{case}/{backend}/</c> holding <c>inputs.safetensors</c>, <c>outputs.safetensors</c> and <c>manifest.json</c>.</summary>
public static class FixtureStore
{
    public static string CaseDir(string root, string family, string caseName, string backendKind) => Path.Combine(root, family, caseName, backendKind);

    public static string ManifestPath(string caseDir) => Path.Combine(caseDir, "manifest.json");

    /// <summary>Writes the named tensors as one safetensors file and returns its hash.</summary>
    public static string Save(string path, IReadOnlyDictionary<string, Tensor> tensors, IReadOnlyDictionary<string, string> metadata)
    {
        SafeTensorsWriter.Save(path, tensors, metadata);
        return FixtureManifest.HashFile(path);
    }

    /// <summary>Read the recorded operands only after verifying the two files in the manifest.</summary>
    public static OpTensors LoadCase(string dir, FixtureManifest manifest)
    {
        const string inputs = "inputs.safetensors", outputs = "outputs.safetensors";
        foreach (string file in new[] { inputs, outputs })
        {
            if (!manifest.FileHashes.TryGetValue(file, out string? hash) || FixtureManifest.HashFile(Path.Combine(dir, file)) != hash)
            {
                throw new InvalidDataException($"Missing or incorrect digest for {file} in {dir}.");
            }
        }
        OpTensors tensors = new();
        try
        {
            Load(Path.Combine(dir, inputs), tensors.Inputs);
            Load(Path.Combine(dir, outputs), tensors.Outputs);
            return tensors;
        }
        catch
        {
            tensors.Dispose();
            throw;
        }
    }

    private static void Load(string path, Dictionary<string, Tensor> owned)
    {
        using SafeTensorsLoader loader = new();
        loader.Load(path);
        foreach ((string name, Tensor view) in loader.GetAllTensors())
        {
            owned[name] = view.To(view.Device);
            view.Dispose();
        }
    }
}
