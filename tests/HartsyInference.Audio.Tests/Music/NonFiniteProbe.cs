using System.Reflection;
using System.Runtime.ExceptionServices;
using System.Text;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;

namespace HartsyInference.Audio.Tests.Music;

/// <summary>A backend wrapper that reads the output tensor of every op that writes one, right after the op, and writes down the first that holds a NaN or an infinity: the op, the
/// dtypes and shapes it ran on and how many values are bad. Built on <see cref="ForwardingBackend"/>; the intercepted names are read from <see cref="IBackend"/> by reflection, so a new
/// op needs no change here.</summary>
/// <remarks>The wrapper is not the device backend, so a path that tests the backend's own type takes its generic route under it: a run that is finite plain and non-finite under the probe
/// (or the other way round) says so by itself.</remarks>
public sealed class NonFiniteProbe
{
    private int _count;

    /// <summary>The backend to hand to the code under test.</summary>
    public IBackend Backend { get; }

    /// <summary>What the first non-finite output looked like, or null when every output read so far was finite.</summary>
    public string? First { get; private set; }

    /// <summary>How many outputs were read.</summary>
    public int OutputsRead => _count;

    /// <summary>Wraps <paramref name="inner"/>, which the caller owns.</summary>
    public NonFiniteProbe(IBackend inner)
    {
        IBackend proxy = DispatchProxy.Create<IBackend, Hooks>();
        ((Hooks)(object)proxy).Owner = this;
        Backend = ForwardingBackend.Create(inner, intercept: proxy, intercepted: OutputOps());
        _inner = inner;
    }

    private readonly IBackend _inner;

    /// <summary>The ops whose every overload returns nothing, takes a tensor first and has no span, pointer or by-reference parameter: the ones a proxy can box and an output can be read from.</summary>
    private static HashSet<string> OutputOps()
    {
        Dictionary<string, bool> ok = new(StringComparer.Ordinal);
        foreach (Type contract in (Type[])[typeof(IBackend), .. typeof(IBackend).GetInterfaces()])
        {
            foreach (MethodInfo method in contract.GetMethods(BindingFlags.Public | BindingFlags.Instance))
            {
                ParameterInfo[] parameters = method.GetParameters();
                bool fits = method.ReturnType == typeof(void) && !method.IsGenericMethodDefinition && parameters.Length > 0
                    && parameters[0].ParameterType == typeof(Tensor)
                    && parameters.All(p => !p.ParameterType.IsByRef && !p.ParameterType.IsByRefLike && !p.ParameterType.IsPointer);
                ok[method.Name] = ok.GetValueOrDefault(method.Name, true) && fits;
            }
        }
        // Reading a pool or a sync is not an op with an output; the names that matter are the compute ones, and these two write nothing to read.
        return [.. ok.Where(pair => pair.Value && pair.Key is not ("Preload" or "FreeWeights")).Select(pair => pair.Key)];
    }

    private static string Describe(Tensor t) =>
        $"{t.DType}{t.Shape}{(t.QuantInfo is { } q ? $" quant={q.Format}" : "")}{(t.LowRankAdjunct is { IsActive: true } ? " +adapter" : "")}";

    /// <summary>The index of the first value in <paramref name="tensor"/> that is not finite and how many are not, or (-1, 0) when all are or the dtype is not a float.</summary>
    internal static (long First, long Count) NonFinite(Tensor tensor)
    {
        long first = -1, count = 0;
        void Note(long i) { if (first < 0) first = i; count++; }
        switch (tensor.DType.Name)
        {
            case "F32":
            {
                ReadOnlySpan<float> v = tensor.AsReadOnlySpan<float>();
                for (int i = 0; i < v.Length; i++) { if (!float.IsFinite(v[i])) Note(i); }
                break;
            }
            case "F16":
            {
                ReadOnlySpan<Half> v = tensor.AsReadOnlySpan<Half>();
                for (int i = 0; i < v.Length; i++) { if (!Half.IsFinite(v[i])) Note(i); }
                break;
            }
            case "BF16":
            {
                ReadOnlySpan<ushort> v = tensor.AsReadOnlySpan<ushort>();
                for (int i = 0; i < v.Length; i++) { if (!float.IsFinite(BitConverter.Int32BitsToSingle(v[i] << 16))) Note(i); }
                break;
            }
        }
        return (first, count);
    }

    /// <summary>The proxy class <see cref="ForwardingBackend"/> sends the intercepted members to; public because <see cref="DispatchProxy"/> needs one.</summary>
    public class Hooks : DispatchProxy
    {
        internal NonFiniteProbe Owner = null!;

        /// <inheritdoc/>
        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            object? result;
            try
            {
                result = targetMethod!.Invoke(Owner._inner, args);
            }
            catch (TargetInvocationException ex) when (ex.InnerException is not null)
            {
                ExceptionDispatchInfo.Capture(ex.InnerException).Throw();
                throw;
            }
            if (args![0] is Tensor output)
            {
                int index = Owner._count++;
                if (Owner.First is null)
                {
                    (long first, long count) = NonFinite(output);
                    if (count > 0)
                    {
                        StringBuilder text = new();
                        text.Append($"op #{index} {targetMethod.Name}: {count} of {output.ElementCount} output values are not finite, the first at {first}; output {Describe(output)}; inputs");
                        for (int i = 1; i < args.Length; i++)
                        {
                            if (args[i] is Tensor input) text.Append($" [{i}] {Describe(input)};");
                            else if (args[i] is not null && args[i]!.GetType().IsPrimitive) text.Append($" [{i}] {args[i]};");
                        }
                        Owner.First = text.ToString();
                    }
                }
            }
            return result;
        }
    }
}
