using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Layout;
using HartsyInference.Core.Numerics;
using HartsyInference.Core.Tensors;

namespace HartsyInference.OpParity.Cases;

/// <summary>The strided copy and accumulate by the shape of their innermost run, which is what the host reference and the kernels treat differently:
/// contiguous, stepped in the source, stepped in the destination, repeated (a source step of 0), a single element and a single axis, in every element size
/// and every accumulate type pair. The oracle walks the spec one element at a time and shares no code with any backend, so the CPU reference is judged too.
/// <see cref="LayoutCases"/> holds the models' own calls.</summary>
public static class StridedCases
{
    public const string Family = "strided";

    private static readonly string[] All = ["cpu", "cuda", "vulkan"];
    private static readonly Acceptance Equal = Acceptance.AgainstHost(0, 0, "a copy, or one rounded add, per element; judged by the case's element-by-element walk");

    public static IReadOnlyList<OpCase> Cases()
    {
        TensorShape grid = new(3, 8, 12), small = new(3, 4, 6);
        (string Name, TensorShape Input, TensorShape Output, Func<StridedCopySpec> Spec)[] runs =
        [
            ("contiguous", grid, small, () => StridedCopySpec.Gather(StridedView.Of(grid).Slice(1, 2, 4).Slice(2, 5, 6))),
            ("source_step", grid, small, () => StridedCopySpec.Gather(StridedView.Of(grid).Slice(1, 1, 4).Slice(2, 1, 6, 2))),
            ("source_permuted", grid, new TensorShape(12, 3, 8), () => StridedCopySpec.Gather(StridedView.Of(grid).Permute([2, 0, 1]))),
            ("destination_step", small, grid, () => StridedCopySpec.Scatter(StridedView.Of(grid).Slice(1, 0, 4, 2).Slice(2, 0, 6, 2))),
            ("both_step", small, grid, () => new StridedCopySpec(StridedView.Of(grid).Slice(1, 4, 4).Slice(2, 0, 4, 3), StridedView.Of(small).Slice(2, 0, 4))),
            ("repeated", new TensorShape(3, 4), small, () => StridedCopySpec.Gather(StridedView.Of([3L, 4]).Broadcast(2, 6))),
            ("single_element", grid, new TensorShape(3, 8), () => StridedCopySpec.Gather(StridedView.Of(grid).Slice(2, 7, 1))),
            ("one_axis", new TensorShape(17), new TensorShape(5), () => StridedCopySpec.Gather(StridedView.Of([17L]).Slice(0, 2, 5, 3))),
            // A Swin window cut: [rows, window, columns, window] of a padded grid, the channels contiguous.
            ("windows", new TensorShape(8, 12, 5), new TensorShape(6, 16, 5), () => StridedCopySpec.Gather(StridedView.Of([2L, 4, 3, 4, 5]).Permute([0, 2, 1, 3, 4]))),
        ];
        List<OpCase> cases = [];
        foreach ((string name, TensorShape input, TensorShape output, Func<StridedCopySpec> spec) in runs)
        {
            foreach (DType dtype in new[] { DType.F32, DType.BF16 })
                cases.Add(new(Family, $"copy_{name}_{dtype}".ToLowerInvariant(), seed => Operands(seed, input, output, dtype, dtype),
                    (be, t) => { Prime(t); be.CopyStrided(t.Outputs["out"], t.Inputs["input"], spec()); }, _ => true, All, Equal, t => { Prime(t); Walk(t, spec(), add: false); }));
            foreach ((DType to, DType from) in new[] { (DType.F32, DType.F32), (DType.BF16, DType.BF16), (DType.BF16, DType.F32) })
                cases.Add(new(Family, $"accumulate_{name}_{to}_{from}".ToLowerInvariant(), seed => Operands(seed, input, output, to, from),
                    (be, t) => { Prime(t); be.AccumulateStrided(t.Outputs["out"], t.Inputs["input"], spec()); }, _ => true, All, Equal, t => { Prime(t); Walk(t, spec(), add: true); }));
        }
        return cases;
    }

    private static OpTensors Operands(int seed, TensorShape input, TensorShape output, DType to, DType from)
    {
        OpTensors t = new();
        t.Inputs["input"] = Seeded.Of(input, from, seed, 1);
        t.Inputs["out_init"] = Seeded.Of(output, to, seed, 2);
        t.Outputs["out"] = Seeded.Zeros(output, to);
        return t;
    }

    /// <summary>Gives the output its initial contents, so a write outside the destination shows.</summary>
    private static void Prime(OpTensors t) => t.Inputs["out_init"].AsReadOnlySpan<byte>().CopyTo(t.Outputs["out"].AsSpan<byte>());

    private static void Walk(OpTensors t, StridedCopySpec spec, bool add)
    {
        Tensor input = t.Inputs["input"], output = t.Outputs["out"];
        for (long n = 0; n < spec.ElementCount; n++)
        {
            int from = (int)Position(spec.Source, n), to = (int)Position(spec.Destination, n);
            if (output.DType == DType.F32)
            {
                float value = input.AsReadOnlySpan<float>()[from];
                output.AsSpan<float>()[to] = add ? output.AsSpan<float>()[to] + value : value;
                continue;
            }
            ref ushort target = ref output.AsSpan<ushort>()[to];
            if (!add)
            {
                target = input.AsReadOnlySpan<ushort>()[from];
                continue;
            }
            float term = input.DType == DType.F32 ? input.AsReadOnlySpan<float>()[from] : BFloat16Bits.ToFloat(input.AsReadOnlySpan<ushort>()[from]);
            target = BFloat16Bits.FromFloat(BFloat16Bits.ToFloat(target) + term);
        }
    }

    /// <summary>The element the <paramref name="n"/>-th index of the view, in row-major order, addresses.</summary>
    private static long Position(in StridedView view, long n)
    {
        long position = view.Offset;
        for (int axis = view.Rank - 1; axis >= 0; axis--)
        {
            position += n % view[axis] * view.Stride(axis);
            n /= view[axis];
        }
        return position;
    }
}
