using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.SafeTensors;
using HartsyInference.Vision.DepthAnything3;
using Xunit.Abstractions;

namespace HartsyInference.Vision.Tests.DepthAnything3;

/// <summary>
/// Depth Anything 3 (DA3-SMALL) against <c>tests/python-reference/dump_depth_anything3.py</c> (official Depth-Anything-3 at 3d835ec1, torch 2.6 fp32 CPU): one view, two views, and
/// three views with a reference view chosen by saddle_balanced (the reference moves to the front and back), each input 280×378. Every stage the dump holds is compared on the
/// CPU F32 lane by relative RMS, then the outputs. Needs <c>HARTSY_DA3_WEIGHTS</c> (the checkpoint) and <c>HARTSY_DA3_REFERENCE</c> (any file in the unzipped dump folder);
/// otherwise reported as skipped. The CUDA lane is in the Engine tests.
/// </summary>
[Trait("Category", "Integration")]
public sealed class Da3ParityTests(ITestOutputHelper output)
{
    private const string WeightsVariable = "HARTSY_DA3_WEIGHTS";
    private const string ReferenceVariable = "HARTSY_DA3_REFERENCE";
    private const string ComfyVariable = "HARTSY_DA3_COMFY_WEIGHTS";
    private const string BaseWeightsVariable = "HARTSY_DA3_BASE_WEIGHTS";
    private const string BaseReferenceVariable = "HARTSY_DA3_BASE_REFERENCE";

    [RealWeightsFact(WeightsVariable, ReferenceVariable)]
    public void OneView_MatchesTheOfficialModel() => Run("A", 1e-4, 1e-4);

    [RealWeightsFact(WeightsVariable, ReferenceVariable)]
    public void TwoViews_MatchTheOfficialModel() => Run("B", 1e-4, 1e-4);

    [RealWeightsFact(WeightsVariable, ReferenceVariable)]
    public void ThreeViews_WithAReferenceView_MatchTheOfficialModel() => Run("C", 1e-4, 1e-4);

    /// <summary>The Comfy-Org repack (split q/k/v, Hugging Face DINOv2 names) holds the same weights under other names and gives the same answers.</summary>
    [RealWeightsFact(ComfyVariable, ReferenceVariable)]
    public void ComfyRepack_ThreeViews_MatchTheOfficialModel() => Run("C", 1e-4, 1e-4, ComfyVariable);

    [RealWeightsFact(ComfyVariable, ReferenceVariable)]
    public void ComfyRepack_OneView_MatchesTheOfficialModel() => Run("A", 1e-4, 1e-4, ComfyVariable);

    /// <summary>DA3-BASE (its own dump from the same script): the reference view it picks for three views is view 0, so the reorder path is the SMALL case's.</summary>
    [RealWeightsFact(BaseWeightsVariable, BaseReferenceVariable)]
    public void Base_OneView_MatchesTheOfficialModel() => Run("A", 1e-4, 1e-4, BaseWeightsVariable, BaseReferenceVariable, "depth-anything/DA3-BASE");

    [RealWeightsFact(BaseWeightsVariable, BaseReferenceVariable)]
    public void Base_TwoViews_MatchTheOfficialModel() => Run("B", 1e-4, 1e-4, BaseWeightsVariable, BaseReferenceVariable, "depth-anything/DA3-BASE");

    [RealWeightsFact(BaseWeightsVariable, BaseReferenceVariable)]
    public void Base_ThreeViews_MatchTheOfficialModel() => Run("C", 1e-4, 1e-4, BaseWeightsVariable, BaseReferenceVariable, "depth-anything/DA3-BASE");

    private void Run(string name, double stageTolerance, double outputTolerance, string weightsVariable = WeightsVariable,
        string referenceVariable = ReferenceVariable, string expectedName = "depth-anything/DA3-SMALL")
    {
        Da3ReferenceDump reference = new(Environment.GetEnvironmentVariable(referenceVariable)!);
        using SafeTensorsLoader loader = new();
        loader.Load(Environment.GetEnvironmentVariable(weightsVariable)!);
        IReadOnlyDictionary<string, Tensor> weights = loader.GetAllTensors();
        Da3Preset preset = Da3Preset.FromWeights(weights);
        Assert.Equal(expectedName, preset.Name);
        using Da3Model model = new(preset);
        model.LoadWeights(weights);

        using CpuBackend backend = new();
        using Tensor pixels = reference.ReadTensor($"{name}_input");
        Dictionary<string, float[]> taps = [];
        Da3Prediction prediction = model.Forward(backend, pixels, tap: (key, tensor) => taps[key] = tensor.AsReadOnlySpan<float>().ToArray());

        // A near-tie in the reference-view choice must not look like a numerical failure: the views are compared only once the choice agrees.
        Assert.Equal((int)reference.ReadInts($"{name}_b_idx")[0], prediction.ReferenceView);

        List<string> failures = [];
        void Check(string label, float[] actual, string key, double tolerance)
        {
            double rel = RelRms(actual, reference.Read($"{name}_{key}"));
            output.WriteLine($"{name} {label,-22} relRMS {rel:E2}");
            if (!(rel <= tolerance)) failures.Add($"{label}: {rel:E2}");
        }

        foreach (string stage in new[] { "embed", "blk0", "blk2", "blk3", "blk4", "blk5", "blk6", "blk11" })
            if (reference.Has($"{name}_{stage}") && taps.TryGetValue(stage, out float[]? value)) Check(stage, value, stage, stageTolerance);
        foreach (string stage in new[] { "layer_1_rn", "layer_4_rn", "path_4", "path_3", "path_2", "path_1", "path_4_aux", "path_1_aux" })
        {
            string key = stage.EndsWith("_aux", StringComparison.Ordinal) ? "head_aux_" + stage[..^4] : stage.StartsWith("layer_", StringComparison.Ordinal) ? "head_layer" + stage[6..] : "head_" + stage;
            if (reference.Has($"{name}_{key}") && taps.TryGetValue(stage, out float[]? value)) Check(stage, value, key, stageTolerance);
        }

        Check("depth", prediction.Depth, "depth", outputTolerance);
        Check("depth_conf", prediction.DepthConfidence, "depth_conf", outputTolerance);
        Check("ray", prediction.Head.Ray, "ray", outputTolerance);
        Check("ray_conf", prediction.Head.RayConfidence, "ray_conf", outputTolerance);
        Check("pose_enc", prediction.PoseEncoding, "pose_enc", outputTolerance);
        Check("extrinsics_w2c", [.. prediction.Cameras.SelectMany(c => c.WorldToCamera.Select(v => (float)v))], "extrinsics_w2c_3x4", outputTolerance);
        Check("intrinsics", [.. prediction.Cameras.SelectMany(c => new[] { (float)c.Fx, 0f, (float)c.Cx, 0f, (float)c.Fy, (float)c.Cy, 0f, 0f, 1f })], "intrinsics", outputTolerance);
        Assert.True(failures.Count == 0, string.Join("; ", failures));
    }

    private static double RelRms(ReadOnlySpan<float> actual, ReadOnlySpan<float> expected)
    {
        Assert.Equal(expected.Length, actual.Length);
        double diff = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - (double)expected[i];
            diff += d * d;
            norm += (double)expected[i] * expected[i];
        }
        return Math.Sqrt(diff / expected.Length) / Math.Max(Math.Sqrt(norm / expected.Length), 1e-12);
    }
}
