using HartsyInference.Diffusion.Models.TextEncoders;
using HartsyInference.Engine.Features;
using Xunit;

namespace HartsyInference.Engine.Tests.Features;

/// <summary>A fact that loads the real Ming-Image-0.2 w4a8 text-encoder file. It is reported as skipped, with the reason, when the file is absent,
/// and also unless <c>HARTSY_MING_CPU_LOAD</c> is <c>1</c>: loading the file decodes the text decoder's experts to int8 on the host, which takes about
/// 16 GB of RAM, more than a 16 GB machine has free.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false)]
public sealed class RequiresMingW4A8FileFactAttribute : FactAttribute
{
    /// <summary>The Comfy-Org w4a8 file under the models root of the development machine.</summary>
    public const string DefaultPath = @"E:\Models\Ming-Image\text_encoders\ming_image_0.2_ling_mini_2.0_w4a8.safetensors";

    public RequiresMingW4A8FileFactAttribute()
    {
        if (!File.Exists(DefaultPath))
        {
            Skip = $"SKIPPED: {DefaultPath} is not on this machine; the Ming-Image load check did not run.";
            return;
        }
        if (Environment.GetEnvironmentVariable("HARTSY_MING_CPU_LOAD") != "1")
            Skip = "SKIPPED: set HARTSY_MING_CPU_LOAD=1 to load the 12.8 GB Ming-Image text encoder on the CPU (about 16 GB of RAM).";
    }
}

/// <summary>Loads the real Ming-Image-0.2 w4a8 text encoder through <see cref="MingTextEncoder.Load"/> and checks its stream names. Encoding is
/// not run here: CPU <c>Encode</c> refuses the ConvRot int8 weights, so the stream shapes are checked by the 4090 timing job.</summary>
[Trait("Category", "Integration")]
public sealed class MingTextEncoderIntegrationTests
{
    [RequiresMingW4A8FileFact]
    public void LoadsTheRealW4A8FileWithItsConditioningStreams()
    {
        using MingTextEncoder encoder = MingTextEncoder.Load(RequiresMingW4A8FileFactAttribute.DefaultPath);

        Assert.Equal(new[] { MingTextEncoder.ConnectorStream, MingTextEncoder.DirectVlmStream }, encoder.StreamNames);
        Assert.Equal(256, encoder.ConnectorStreamRows);
        Assert.Equal(2560, encoder.ConnectorStreamWidth);
        Assert.Equal(3840, encoder.DirectVlmStreamWidth);
        Assert.NotEmpty(encoder.EnumerateWeights());
    }
}
