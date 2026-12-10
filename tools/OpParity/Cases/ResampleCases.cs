using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Tensors;

namespace HartsyInference.OpParity.Cases;

/// <summary>The bilinear resize and the grid sample. Their kernels perform the host reference's rounded operations in its order, so the rule is byte
/// equality with the host.</summary>
public static class ResampleCases
{
    public const string Family = "resample";

    private static readonly string[] All = ["cpu", "cuda"];
    private static readonly Acceptance Equal = Acceptance.AgainstHost(0, 0, "the kernel rounds every operation as the host reference does, in its order");

    public static IReadOnlyList<OpCase> Cases()
    {
        List<OpCase> cases = [];
        foreach ((string name, int outH, int outW) in new[] { ("up", 19, 33), ("down", 5, 4), ("point", 1, 1) })
            foreach (bool alignCorners in new[] { true, false })
                cases.Add(new(Family, $"bilinear_{name}_{(alignCorners ? "corners" : "half")}", seed => Tensors(seed, new TensorShape(2, 3, 8, 11), new TensorShape(2, 3, outH, outW)),
                    (be, t) => be.InterpolateBilinear2D(t.Outputs["out"], t.Inputs["input"], alignCorners), _ => true, All, Equal));

        // The grid reaches past every border: a deformable convolution's offsets do.
        foreach (GridSampleCoordinates coordinates in Enum.GetValues<GridSampleCoordinates>())
            foreach (GridSamplePadding padding in Enum.GetValues<GridSamplePadding>())
                foreach (bool weighted in new[] { false, true })
                    cases.Add(new(Family, $"grid_sample_{coordinates}_{padding}{(weighted ? "_weighted" : "")}".ToLowerInvariant(), seed =>
                    {
                        OpTensors t = Tensors(seed, new TensorShape(2, 3, 8, 11), new TensorShape(2, 3, 6, 7));
                        t.Inputs["grid"] = Seeded.F32(new TensorShape(2, 6, 7, 2), seed, 2, coordinates == GridSampleCoordinates.Pixels ? 14f : 1.6f);
                        t.Inputs["weights"] = Seeded.F32(new TensorShape(2, 6, 7), seed, 3, 2f);
                        return t;
                    }, (be, t) => be.GridSample2D(t.Outputs["out"], t.Inputs["input"], t.Inputs["grid"], new GridSampleSpec(coordinates, padding), weighted ? t.Inputs["weights"] : null),
                        _ => true, All, Equal));
        return cases;
    }

    private static OpTensors Tensors(int seed, TensorShape input, TensorShape output)
    {
        OpTensors t = new();
        t.Inputs["input"] = Seeded.F32(input, seed, 1);
        t.Outputs["out"] = Seeded.Zeros(output);
        return t;
    }
}
