using System.Reflection;
using System.Reflection.Emit;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;

namespace HartsyInference.Diffusion.Tests;

/// <summary>An <see cref="IBackend"/> emitted at run time that forwards every public member to a target, offers each Linear to a hook first, and
/// sends the members named in an intercepted set to a second backend instead. <see cref="DispatchProxy"/> cannot stand in for the whole interface:
/// it has span parameters, which a proxy cannot box; a proxy can serve as the interceptor for members without them. The members are read by
/// reflection, so a new backend op needs no change here.</summary>
internal static class ForwardingBackend
{
    /// <summary>Offered each Linear before the target backend; true means it was handled.</summary>
    public delegate bool LinearHook(Tensor output, Tensor input, Tensor weight, Tensor? bias);

    private const MethodAttributes ExplicitImplementation = MethodAttributes.Private | MethodAttributes.Virtual
        | MethodAttributes.HideBySig | MethodAttributes.NewSlot | MethodAttributes.Final;

    /// <summary>Forwards to <paramref name="target"/>, offering each Linear to <paramref name="hook"/> first (when given), and calls <paramref name="intercept"/>
    /// for every member whose name is in <paramref name="intercepted"/> (a property's accessor by its <c>get_</c> name).</summary>
    public static IBackend Create(IBackend target, LinearHook? hook = null, IBackend? intercept = null, IReadOnlySet<string>? intercepted = null)
    {
        if ((intercept is null) != (intercepted is null)) throw new ArgumentException("An interceptor needs the names it intercepts, and the names an interceptor.");
        AssemblyBuilder assembly = AssemblyBuilder.DefineDynamicAssembly(new AssemblyName("TestForwardingBackend"), AssemblyBuilderAccess.Run);
        TypeBuilder type = assembly.DefineDynamicModule("main").DefineType("ForwardingBackend", TypeAttributes.Public | TypeAttributes.Sealed);
        FieldBuilder targetField = type.DefineField("Target", typeof(IBackend), FieldAttributes.Public);
        FieldBuilder interceptField = type.DefineField("Intercept", typeof(IBackend), FieldAttributes.Public);
        FieldBuilder hookField = type.DefineField("Hook", typeof(LinearHook), FieldAttributes.Public);
        type.DefineDefaultConstructor(MethodAttributes.Public);
        int ordinal = 0;
        foreach (Type contract in (Type[])[typeof(IBackend), .. typeof(IBackend).GetInterfaces()])
        {
            type.AddInterfaceImplementation(contract);
            foreach (MethodInfo method in contract.GetMethods(BindingFlags.Public | BindingFlags.Instance))
            {
                if (!method.IsVirtual) continue;
                if (method.IsGenericMethodDefinition)
                    throw new NotSupportedException($"{contract.Name}.{method.Name} is generic; the forwarder emits closed signatures only.");
                ParameterInfo[] parameters = method.GetParameters();
                MethodBuilder body = type.DefineMethod($"{method.Name}_{ordinal++}", ExplicitImplementation,
                    method.CallingConvention, method.ReturnType, method.ReturnParameter.GetRequiredCustomModifiers(),
                    method.ReturnParameter.GetOptionalCustomModifiers(), parameters.Select(p => p.ParameterType).ToArray(),
                    parameters.Select(p => p.GetRequiredCustomModifiers()).ToArray(),
                    parameters.Select(p => p.GetOptionalCustomModifiers()).ToArray());
                ILGenerator il = body.GetILGenerator();
                if (hook is not null && contract == typeof(IBackend) && method.Name == nameof(IBackend.Linear) && parameters.Length == 4)
                {
                    Label forward = il.DefineLabel();
                    il.Emit(OpCodes.Ldarg_0);
                    il.Emit(OpCodes.Ldfld, hookField);
                    for (int i = 1; i <= 4; i++) il.Emit(OpCodes.Ldarg, (short)i);
                    il.Emit(OpCodes.Callvirt, typeof(LinearHook).GetMethod(nameof(LinearHook.Invoke))!);
                    il.Emit(OpCodes.Brfalse, forward);
                    il.Emit(OpCodes.Ret);
                    il.MarkLabel(forward);
                }
                il.Emit(OpCodes.Ldarg_0);
                il.Emit(OpCodes.Ldfld, intercepted?.Contains(method.Name) == true ? interceptField : targetField);
                for (int i = 1; i <= parameters.Length; i++) il.Emit(OpCodes.Ldarg, (short)i);
                il.Emit(OpCodes.Callvirt, method);
                il.Emit(OpCodes.Ret);
                type.DefineMethodOverride(body, method);
            }
        }
        Type built = type.CreateType();
        object instance = Activator.CreateInstance(built)!;
        built.GetField("Target")!.SetValue(instance, target);
        built.GetField("Intercept")!.SetValue(instance, intercept);
        built.GetField("Hook")!.SetValue(instance, hook);
        return (IBackend)instance;
    }
}
