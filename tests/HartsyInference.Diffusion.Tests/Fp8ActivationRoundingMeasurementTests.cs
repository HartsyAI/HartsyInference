using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Reflection.Emit;
using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Diffusion.Pipelines;
using HartsyInference.Engine.Vision.OpenVisionBanana;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.ModelAssets.Tokenizers;
using Xunit;
using Xunit.Abstractions;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The CPU measurement behind <see cref="TextEncoderTensorHelpers.KeepOffNativeFp8Gemm"/>, which needs no SM 8.9 card. It encodes the
/// Open Vision Banana segmentation prompt with the real Qwen3-4B encoder on the CPU backend and rounds the input of every Linear the native
/// fp8 GEMM would take, as that GEMM does (E4M3 at one absmax scale per tensor), as the cast route does (BF16), and with one scale per row.
/// The rounding compounds through the layers, so each arm is compared at the tapped features the denoiser reads.
/// <para>Set <c>HARTSY_FP8_ROUNDING_ENCODER</c> to <c>text_encoders/qwen_3_4b.safetensors</c>. Four encodes of 27 layers at 512 tokens:
/// about half an hour on a desktop CPU, so it is opt-in. The recorded numbers are in TROUBLESHOOTING.md, "Quant / FP8".</para></summary>
[Trait("Category", "Integration")]
[Trait("Category", "Slow")]
public sealed class Fp8ActivationRoundingMeasurementTests(ITestOutputHelper output)
{
    internal const string EncoderVariable = "HARTSY_FP8_ROUNDING_ENCODER";

    private static readonly int[] Taps = [9, 18, 27];

    /// <summary>How the input of a native-eligible Linear is rounded before the exact F32 product.</summary>
    public enum Rounding
    {
        None,
        Bf16,
        E4m3PerTensor,
        E4m3PerRow,
    }

    [RealWeightsFact(EncoderVariable)]
    public void E4m3ActivationRoundingMovesQwen3FeaturesFarPastTheCastRoute()
    {
        string path = Environment.GetEnvironmentVariable(EncoderVariable)!;
        IReadOnlyList<OvbLegendEntry> legend = OvbLegend.Build(["person", "car", "bus", "bicycle", "dog"], 0);
        using Qwen3Tokenizer tokenizer = new(maxLength: 512);
        (int[] ids, int realLength) = tokenizer.EncodeChatWithLength(OvbPrompts.SemanticSegmentation(legend, OvbSemsegStyle.Quickstart));
        TextEncoderPadding? padding = new IrisZPrompt(ids, realLength < ids.Length ? realLength : 0).Padding;

        // Opened as a card without block-scaled GEMM opens it: the nvfp4 groups become FP8 and join the native-eligible set.
        using CheckpointSource source = CheckpointSource.Open(path, new CheckpointOpenOptions { Nvfp4ToFp8 = true });
        using LlamaStyleEncoder encoder = new(LlamaStyleEncoderConfig.Qwen3_4B);
        encoder.LoadWeights(new Dictionary<string, Tensor>(source.Weights, StringComparer.Ordinal));
        using CpuBackend cpu = new();

        float[] Encode(Rounding rounding)
        {
            Stopwatch watch = Stopwatch.StartNew();
            RoundingLinear hook = new(cpu, rounding);
            IBackend backend = ForwardingBackend.Create(cpu, hook.TryLinear);
            using Tensor hidden = encoder.EncodeMultiLayer(backend, [ids], Taps, interleavedLayout: false, padding);
            output.WriteLine(string.Create(CultureInfo.InvariantCulture,
                $"{rounding}: {hook.Rounded} Linear inputs rounded, mean relative L2 {hook.MeanInputError:E2}, largest input {hook.LargestInput:G4}, "
                + $"{watch.Elapsed.TotalMinutes:F1} min"));
            return hidden.AsReadOnlySpan<float>().ToArray();
        }

        float[] exact = Encode(Rounding.None);
        double castRoute = MeanTokenError(Encode(Rounding.Bf16), exact, ids.Length);
        double nativeRoute = MeanTokenError(Encode(Rounding.E4m3PerTensor), exact, ids.Length);
        double perRow = MeanTokenError(Encode(Rounding.E4m3PerRow), exact, ids.Length);
        output.WriteLine(string.Create(CultureInfo.InvariantCulture,
            $"tapped features against exact F32, mean per-token relative L2 over {ids.Length} tokens ({realLength} real): "
            + $"BF16 {castRoute:E2}, E4M3 per tensor {nativeRoute:E2}, E4M3 per row {perRow:E2}"));

        Assert.True(nativeRoute >= 10 * castRoute,
            $"E4M3 activation rounding moves the features {nativeRoute:E2}, under ten times the cast route's {castRoute:E2}");
        // The reason the fix is a mark and not a finer activation scale.
        Assert.True(perRow >= 0.5 * nativeRoute, $"a per-row scale recovered the features: {perRow:E2} against {nativeRoute:E2} per tensor");
    }

    /// <summary>The mean over tokens of <c>‖got − want‖ / ‖want‖</c>, each token one row of the concatenated taps.</summary>
    private static double MeanTokenError(float[] got, float[] want, int rows)
    {
        Assert.Equal(want.Length, got.Length);
        int width = want.Length / rows;
        double sum = 0;
        for (int row = 0; row < rows; row++)
        {
            double difference = 0, norm = 0;
            for (int column = 0; column < width; column++)
            {
                double w = want[row * width + column];
                double d = got[row * width + column] - w;
                difference += d * d;
                norm += w * w;
            }
            sum += Math.Sqrt(difference / Math.Max(norm, 1e-30));
        }
        return sum / rows;
    }

    /// <summary>The value an E4M3 byte decodes to for <paramref name="value"/>, as <c>f32_to_e4m3</c> in <c>block_scale.cuh</c> encodes it:
    /// three mantissa bits, subnormals in steps of 2⁻⁹, zero under 2⁻¹⁰ and saturation at 448.</summary>
    internal static float RoundE4M3(float value)
    {
        float magnitude = MathF.Abs(value);
        float sign = float.IsNegative(value) ? -1f : 1f;
        if (float.IsNaN(magnitude)) return float.NaN;
        if (magnitude >= 464f) return sign * 448f;
        if (magnitude < 0.0009765625f) return sign * 0f;
        int exponent = MathF.ILogB(magnitude) + 1;
        if (exponent - 1 < -6)
        {
            int steps = (int)MathF.Round(magnitude * 512f, MidpointRounding.ToEven);
            return steps >= 8 ? sign * 0.015625f : sign * steps / 512f;
        }
        int mantissa = (int)MathF.Round(MathF.ScaleB(magnitude, -exponent) * 16f, MidpointRounding.ToEven);
        if (mantissa == 16)
        {
            mantissa = 8;
            exponent++;
        }
        return exponent - 1 + 7 >= 16 ? sign * 448f : sign * MathF.ScaleB(mantissa / 16f, exponent);
    }

    /// <summary>F32 to BF16 and back, round to nearest even, as the CUDA cast kernel rounds.</summary>
    internal static float RoundBf16(float value)
    {
        if (!float.IsFinite(value)) return value;
        uint bits = BitConverter.SingleToUInt32Bits(value);
        bits += 0x7FFFu + ((bits >> 16) & 1u);
        return BitConverter.UInt32BitsToSingle(bits & 0xFFFF0000u);
    }

    /// <summary>Runs a Linear whose weight CUDA's native fp8 GEMM would take, before the encoder's mark, on a rounded copy of its input.</summary>
    private sealed class RoundingLinear(IBackend target, Rounding rounding)
    {
        private double _inputErrorSum;

        public int Rounded { get; private set; }

        public float LargestInput { get; private set; }

        public double MeanInputError => Rounded == 0 ? 0 : _inputErrorSum / Rounded;

        /// <summary>False leaves the Linear to the target backend untouched.</summary>
        public bool TryLinear(Tensor output, Tensor input, Tensor weight, Tensor? bias)
        {
            if (rounding == Rounding.None || !NativeEligible(weight)) return false;
            int k = (int)weight.Shape[1];
            int rows = (int)(input.ElementCount / k);
            ReadOnlySpan<float> exact = input.AsReadOnlySpan<float>();
            using Tensor rounded = new(input.Shape, DType.F32);
            Span<float> values = rounded.AsSpan<float>();
            switch (rounding)
            {
                case Rounding.Bf16:
                    for (int i = 0; i < exact.Length; i++) values[i] = RoundBf16(exact[i]);
                    break;
                case Rounding.E4m3PerRow:
                    for (int row = 0; row < rows; row++) RoundAtAbsMax(exact.Slice(row * k, k), values.Slice(row * k, k));
                    break;
                default:
                    RoundAtAbsMax(exact, values);
                    break;
            }

            double difference = 0, norm = 0;
            for (int i = 0; i < exact.Length; i++)
            {
                double d = (double)values[i] - exact[i];
                difference += d * d;
                norm += (double)exact[i] * exact[i];
                LargestInput = MathF.Max(LargestInput, MathF.Abs(exact[i]));
            }
            _inputErrorSum += Math.Sqrt(difference / Math.Max(norm, 1e-30));
            Rounded++;
            target.Linear(output, rounded, weight, bias);
            return true;
        }

        /// <summary>The weight-and-shape half of CUDA's native fp8 rule for an F32 Linear, without the mark the encoder now sets.</summary>
        private static bool NativeEligible(Tensor weight) =>
            weight.DType.IsFp8 && weight.Shape.Rank == 2 && weight.QuantInfo?.BlockScale is null
            && weight.Shape[1] % 16 == 0 && weight.Shape[0] * sizeof(float) % 16 == 0;

        /// <summary><c>fp8_quant.cu</c>: the dequant scale is absmax / 448, each value is encoded at <c>x / scale</c> and read back times
        /// it.</summary>
        private static void RoundAtAbsMax(ReadOnlySpan<float> exact, Span<float> rounded)
        {
            float absMax = 0f;
            for (int i = 0; i < exact.Length; i++) absMax = MathF.Max(absMax, MathF.Abs(exact[i]));
            float scale = absMax > 0f ? absMax / 448f : 1f;
            float reciprocal = 1f / scale;
            for (int i = 0; i < exact.Length; i++) rounded[i] = RoundE4M3(exact[i] * reciprocal) * scale;
        }
    }

    /// <summary>Offered each Linear before the target backend; true means it was handled.</summary>
    public delegate bool LinearHook(Tensor output, Tensor input, Tensor weight, Tensor? bias);

    /// <summary>An <see cref="IBackend"/> emitted at run time that forwards every public member to a target and offers each Linear to a hook
    /// first. <see cref="DispatchProxy"/> cannot stand in: the interface has span parameters, which a proxy cannot box. The members are
    /// read by reflection, so a new backend op needs no change here.</summary>
    private static class ForwardingBackend
    {
        private const MethodAttributes ExplicitImplementation = MethodAttributes.Private | MethodAttributes.Virtual
            | MethodAttributes.HideBySig | MethodAttributes.NewSlot | MethodAttributes.Final;

        public static IBackend Create(IBackend target, LinearHook hook)
        {
            AssemblyBuilder assembly = AssemblyBuilder.DefineDynamicAssembly(new AssemblyName("Fp8RoundingForwarder"), AssemblyBuilderAccess.Run);
            TypeBuilder type = assembly.DefineDynamicModule("main").DefineType("ForwardingBackend", TypeAttributes.Public | TypeAttributes.Sealed);
            FieldBuilder targetField = type.DefineField("Target", typeof(IBackend), FieldAttributes.Public);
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
                    if (contract == typeof(IBackend) && method.Name == nameof(IBackend.Linear) && parameters.Length == 4)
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
                    il.Emit(OpCodes.Ldfld, targetField);
                    for (int i = 1; i <= parameters.Length; i++) il.Emit(OpCodes.Ldarg, (short)i);
                    il.Emit(OpCodes.Callvirt, method);
                    il.Emit(OpCodes.Ret);
                    type.DefineMethodOverride(body, method);
                }
            }
            Type built = type.CreateType();
            object instance = Activator.CreateInstance(built)!;
            built.GetField("Target")!.SetValue(instance, target);
            built.GetField("Hook")!.SetValue(instance, hook);
            return (IBackend)instance;
        }
    }
}
