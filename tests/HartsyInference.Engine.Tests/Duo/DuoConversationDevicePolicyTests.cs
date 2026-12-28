using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Features.DuoConversation;
using HartsyInference.Engine.Planning.Memory;
using HartsyInference.Engine.Services;
using Xunit;

namespace HartsyInference.Engine.Tests.Duo;

public sealed class DuoConversationDevicePolicyTests
{
    [Theory]
    [InlineData("1", "cuda:2")]
    [InlineData("2,1", null)]
    [InlineData("0,2", null)]
    public async Task DeniedDeviceStopsBeforeSpeechOrRealizationLoad(string speech, string? intent)
    {
        // The release only has the required directories. Opening the recipe or its weights would fail.
        DirectoryInfo root = Directory.CreateTempSubdirectory();
        try
        {
            root.CreateSubdirectory("intent");
            root.CreateSubdirectory("intent_adapter");
            DuoConversationRequest request = new()
            {
                Model = new ModelSpec { Requested = "duo-v1-causal", Modality = Modality.Video, LocalPath = root.FullName },
                Portrait = DuoConversationRelease.Portrait(),
                Description = "A test conversation.",
                IntentExtraDevices = intent is null ? [] : [intent],
                SpeechEngine = DuoSpeechSelection.Qwen3Asr,
                SpeechModel = DuoSpeechFolders.Speech(Path.Combine(root.FullName, "speech")),
                SpeechDevice = speech,
            };
            DuoTrackingDevice primary = new(new CpuBackend(), DeviceKind.Cuda(0));
            using InferenceEngine engine = new(primary.Backend, "cuda:0", new EngineOptions
            {
                Memory = new MemoryPolicy { Devices = ["cuda:0", "cuda:1"] },
            });
            DuoConversationService service = new(engine)
            {
                SpeechBackendFactory = _ => throw new InvalidOperationException("Speech opened before admission."),
                IntentBackendFactory = _ => throw new InvalidOperationException("Intent opened before admission."),
            };
            ArgumentException error = await Assert.ThrowsAsync<ArgumentException>(() => service.OpenAsync(request));
            Assert.Contains("cuda:2", error.Message, StringComparison.Ordinal);
            Assert.Contains("allowed GPU list", error.Message, StringComparison.Ordinal);
            Assert.Equal(0, primary.ResidentBytes);
        }
        finally
        {
            root.Delete(recursive: true);
        }
    }

    private static DuoSpeechSelection Speech(string device, string? aligner = null) => new()
    {
        Engine = DuoSpeechSelection.Qwen3Asr, Folder = "speech", Reference = "speech",
        RecognizerDevice = device, AlignerDevice = aligner,
    };

    [Fact]
    public void AllowedExtrasCanDifferFromMandatoryPrimary()
    {
        MemoryPolicy policy = new() { PrimaryDevice = "vulkan:2", Devices = ["vulkan:2", "vulkan:3"] };
        (string[] intent, DuoSpeechSelection? speech) = DuoConversationService.ResolveDevices(
            DeviceKind.Vulkan(2), policy, ["vulkan:3"], Speech("3", "2"));
        Assert.Equal("vulkan:3", Assert.Single(intent));
        Assert.Equal("vulkan:3", speech!.RecognizerDevice);
        Assert.Equal("vulkan:2", speech.AlignerDevice);
    }

    [Fact]
    public void SingleGpuPolicyAppliesAcrossSpeechAndIntentEvenWithCpuPrimary()
    {
        MemoryPolicy policy = new() { MultiGpu = "off" };
        Assert.Throws<ArgumentException>(() => DuoConversationService.ResolveDevices(
            DeviceKind.Cpu, policy, ["cuda:0"], Speech("cuda:1")));
        DuoConversationService.ResolveDevices(DeviceKind.Cpu, policy, ["cuda:0"], Speech("cuda:0"));
    }

    [Fact]
    public void CpuAndVramPoliciesAlsoCoverSecondaryDevices()
    {
        MemoryPolicy noCpu = new() { CpuCompute = "off" };
        Assert.Throws<ArgumentException>(() => DuoConversationService.ResolveDevices(
            DeviceKind.Cuda(0), noCpu, [], Speech("0", "cpu")));
        Assert.Throws<ArgumentException>(() => DuoConversationService.ResolveDevices(
            DeviceKind.Cuda(0), noCpu, ["cpu"], null));
        Assert.Throws<NotSupportedException>(() => DuoConversationService.ResolveDevices(
            DeviceKind.Cpu, new MemoryPolicy { VramLimit = "4 GiB" }, [], Speech("cuda:1")));
        Assert.Throws<NotSupportedException>(() => DuoConversationService.ResolveDevices(
            DeviceKind.Cpu, new MemoryPolicy { StorageOffload = "off" }, [], null));
    }

    [Theory]
    [InlineData("vulkan")]
    [InlineData("auto")]
    public void AmbiguousSelectorCannotBypassTheAllowList(string selector)
    {
        MemoryPolicy policy = new() { Devices = ["vulkan:1"] };
        Assert.Throws<ArgumentException>(() => DuoConversationService.ResolveDevices(
            DeviceKind.Vulkan(1), policy, [selector], null));
    }
}
