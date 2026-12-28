using HartsyInference.ModelAssets.Checkpoints;

namespace HartsyInference.Research.ActionMeshV2;

/// <summary>Offline research utilities. All inputs must already be present on disk.</summary>
internal static class Program
{
    private static int Main(string[] args)
    {
        Console.Error.WriteLine("ActionMeshV2 is for noncommercial research under the FAIR license.");
        if (args is not ["inspect", string root, string component]
            || component is not ("mesh" or "gaussians" or "motion"))
        {
            Console.Error.WriteLine("Usage: ActionMeshV2 inspect <checkpoint-root> <mesh|gaussians|motion>");
            return 2;
        }
        ActionMeshCheckpoint[] pins = component switch
        {
            "mesh" => [ActionMeshCheckpoint.MeshDecoupler, ActionMeshCheckpoint.MeshCoupler],
            "gaussians" => [ActionMeshCheckpoint.GaussianDecoupler, ActionMeshCheckpoint.GaussianCoupler],
            _ => [ActionMeshCheckpoint.Motion],
        };
        try
        {
            foreach (ActionMeshCheckpoint pin in pins)
            {
                using CheckpointSource source = pin.Open(root);
                long elements = source.Weights.Values.Sum(tensor => tensor.ElementCount);
                Console.WriteLine($"{pin.Directory} {pin.Sha256} {source.Weights.Count} tensors, {elements} elements");
            }
            return 0;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException)
        {
            Console.Error.WriteLine(ex.Message);
            return 1;
        }
    }
}
