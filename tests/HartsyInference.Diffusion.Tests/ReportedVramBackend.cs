using System.Reflection;
using System.Reflection.Emit;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Tests;

/// <summary>A backend that runs every op on a target (the CPU backend) but reports a fixed free and total VRAM and a streaming cache whose
/// uploads complete at once, so a pipeline's placement and its checks run as on a GPU while the forwards run on the CPU; it can also offer a
/// host row transfer of the test's own. Emitted at run time: <see cref="DispatchProxy"/> cannot forward the interface's span parameters.</summary>
public sealed class ReportedVramBackend
{
    private const MethodAttributes ExplicitImplementation = MethodAttributes.Private | MethodAttributes.Virtual
        | MethodAttributes.HideBySig | MethodAttributes.NewSlot | MethodAttributes.Final;

    private static readonly string[] Reported = ["get_StreamingCache", "get_HostRowTransfer", "FreeMemoryBytes", "GetVramInfo"];

    private static readonly Lazy<Type> Forwarder = new(Emit);

    private ReportedVramBackend(long freeBytes, long totalBytes)
    {
        FreeBytes = freeBytes;
        TotalBytes = totalBytes;
        StreamingCache = new InstantStreamingCache();
    }

    /// <summary>The free VRAM reported; settable between clips.</summary>
    public long FreeBytes { get; set; }

    /// <summary>The total VRAM reported.</summary>
    public long TotalBytes { get; }

    /// <summary>The streaming cache reported: one whose uploads complete at once, unless replaced (null reports none, as the CPU does).</summary>
    public IStreamingWeightCache? StreamingCache { get; set; }

    /// <summary>The host row transfer reported; null (the default) reports none.</summary>
    public IHostRowTransfer? HostRowTransfer { get; set; }

    /// <summary>Wraps <paramref name="target"/>; <paramref name="reported"/> controls the reported memory.</summary>
    public static IBackend Wrap(IBackend target, long freeBytes, long totalBytes, out ReportedVramBackend reported)
    {
        reported = new ReportedVramBackend(freeBytes, totalBytes);
        object instance = Activator.CreateInstance(Forwarder.Value)!;
        Forwarder.Value.GetField("Target")!.SetValue(instance, target);
        Forwarder.Value.GetField("Reported")!.SetValue(instance, reported);
        return (IBackend)instance;
    }

    /// <summary>Called by the emitted forwarder for the members in <see cref="Reported"/>.</summary>
    public object? Answer(string member) => member switch
    {
        "get_StreamingCache" => StreamingCache,
        "get_HostRowTransfer" => HostRowTransfer,
        "FreeMemoryBytes" => FreeBytes,
        _ => (FreeBytes, TotalBytes),
    };

    private static Type Emit()
    {
        AssemblyBuilder assembly = AssemblyBuilder.DefineDynamicAssembly(new AssemblyName("ReportedVramForwarder"), AssemblyBuilderAccess.Run);
        TypeBuilder type = assembly.DefineDynamicModule("main").DefineType("ReportedVramForwarder", TypeAttributes.Public | TypeAttributes.Sealed);
        FieldBuilder targetField = type.DefineField("Target", typeof(IBackend), FieldAttributes.Public);
        FieldBuilder reportedField = type.DefineField("Reported", typeof(ReportedVramBackend), FieldAttributes.Public);
        type.DefineDefaultConstructor(MethodAttributes.Public);
        MethodInfo answer = typeof(ReportedVramBackend).GetMethod(nameof(Answer))!;
        int ordinal = 0;
        foreach (Type contract in (Type[])[typeof(IBackend), .. typeof(IBackend).GetInterfaces()])
        {
            type.AddInterfaceImplementation(contract);
            foreach (MethodInfo method in contract.GetMethods(BindingFlags.Public | BindingFlags.Instance))
            {
                if (!method.IsVirtual) continue;
                ParameterInfo[] parameters = method.GetParameters();
                MethodBuilder body = type.DefineMethod($"{method.Name}_{ordinal++}", ExplicitImplementation, method.CallingConvention,
                    method.ReturnType, method.ReturnParameter.GetRequiredCustomModifiers(), method.ReturnParameter.GetOptionalCustomModifiers(),
                    parameters.Select(p => p.ParameterType).ToArray(), parameters.Select(p => p.GetRequiredCustomModifiers()).ToArray(),
                    parameters.Select(p => p.GetOptionalCustomModifiers()).ToArray());
                ILGenerator il = body.GetILGenerator();
                il.Emit(OpCodes.Ldarg_0);
                if (Reported.Contains(method.Name) && parameters.Length == 0)
                {
                    il.Emit(OpCodes.Ldfld, reportedField);
                    il.Emit(OpCodes.Ldstr, method.Name);
                    il.Emit(OpCodes.Call, answer);
                    il.Emit(method.ReturnType.IsValueType ? OpCodes.Unbox_Any : OpCodes.Castclass, method.ReturnType);
                }
                else
                {
                    il.Emit(OpCodes.Ldfld, targetField);
                    for (int i = 1; i <= parameters.Length; i++) il.Emit(OpCodes.Ldarg, (short)i);
                    il.Emit(OpCodes.Callvirt, method);
                }
                il.Emit(OpCodes.Ret);
                type.DefineMethodOverride(body, method);
            }
        }
        return type.CreateType();
    }

    private sealed class InstantStreamingCache : IStreamingWeightCache
    {
        public StreamingUploadToken BeginUploadAsync(IEnumerable<Tensor> weights) => new(1, this);

        public void AwaitWeights(StreamingUploadToken token)
        {
        }

        public void EvictAsync(IEnumerable<Tensor> weights)
        {
        }

        public long QueryAvailableWeightCacheBytes(long activationReserve) => long.MaxValue;

        public void DrainAndReleasePool()
        {
        }
    }
}
