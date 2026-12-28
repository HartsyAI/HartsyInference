using HartsyInference.Core.Backends;
using HartsyInference.Core.Backends.Cpu;
using HartsyInference.Core.Configuration;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Diffusion.Models.Denoisers;
using HartsyInference.Diffusion.Models.FastFrames;
using HartsyInference.ModelAssets.CheckpointConverters;
using HartsyInference.ModelAssets.Checkpoints;
using HartsyInference.Tests.Shared;
using HartsyInference.Video;
using HartsyInference.Video.Pipelines;
using Xunit;

namespace HartsyInference.Diffusion.Tests;

/// <summary>The FastFrames rollout against Apple's own code. The fixture is a tiny random-weight model (a 2-layer, dim-64
/// causal Wan, a dim-16 bridged pixel decoder, a d_a-16 refiner) built, run and saved by <c>tools/parity/dump_fastframes_reference.py</c>
/// on the CPU reference image: ml-fastframes at a65c592, torch 2.7.1 CPU, FP32 (the dump replaces upstream's hard-coded BF16 with
/// FP32 and PyTorch's own attention kernel). Noise and prompt embeddings are saved inputs. The engine side loads the same weights
/// through the Wan converter, the refiner and decoder loaders, and runs the whole rollout: three latent frames (four denoising steps
/// for the first, two for the others, the clean pass for frame 0, the refinement network for frames 1 and 2) and the decoder, then
/// compares the latents and the pixels with upstream's. Tiny random weights show the pipeline implements the same algorithm; they do
/// not show the released checkpoints give the paper's videos.</summary>
[Trait("Category", "SyntheticSmoke")]
public sealed class FastFramesUpstreamParityTests(Xunit.Abstractions.ITestOutputHelper output)
{
    private const int Frames = 3, Channels = 16, Height = 8, Width = 12;

    /// <summary>The released S recipe at the fixture's latent size: the same timesteps, so the test ties to what ships.</summary>
    private static readonly FastFramesConfig Tiny = FastFramesConfig.S with { Name = "tiny", LatentHeight = Height, LatentWidth = Width };

    [Fact]
    public void TheRolloutMatchesUpstreamsFp32Run()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        List<FastFramesFrame> frames = pipeline.Rollout(prompt, noise, Frames).ToList();

        Assert.Equal(Frames, frames.Count);
        float[] referenceLatents = model.Io["latents"].AsReadOnlySpan<float>().ToArray();   // [3, 16, 8, 12]
        float[] referencePixels = model.Io["pixels"].AsReadOnlySpan<float>().ToArray();     // [9, 3, 64, 96]
        int frameValues = Channels * Height * Width;
        for (int f = 0; f < Frames; f++)
            AssertClose(referenceLatents.AsSpan(f * frameValues, frameValues), frames[f].Latent, $"latent frame {f}", 1e-5);

        // 12 decoded frames, the first 3 dropped (upstream's align_frames).
        float[] decoded = frames.SelectMany(fr => fr.Pixels).ToArray();
        int pixelFrameValues = 3 * 64 * 96;
        AssertClose(referencePixels, decoded.AsSpan(3 * pixelFrameValues), "pixels (9 frames)", 1e-5);
        Assert.Equal(9, pipeline.PixelFrameCount(Frames));
    }

    /// <summary>Block streaming must not change the clip: the tiny model on CUDA with every block resident, then with every block
    /// streamed (ForceOn and a headroom larger than the device, so the planner keeps no prefix resident). A CUDA fact: without a
    /// device it is reported as skipped.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void TheStreamedRolloutMatchesTheResidentOneOnCuda()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using IBackend cuda = HartsyInference.Engine.BackendFactory.CreateCuda(0);
        FastFramesPipeline resident = new(cuda, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.ForceOff,
        };
        List<FastFramesFrame> expected = resident.Rollout(prompt, noise, Frames).ToList();
        // The resident run left every block on the device. Free them so the streamed run starts cold and really uploads.
        cuda.FreeWeights(model.Transformer.EnumerateWeights());

        FastFramesPipeline streamed = new(cuda, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.ForceOn,
            // Belt-and-braces: ForceOn keeps no prefix whatever the headroom, so this only documents that nothing is kept resident.
            StreamingHeadroomOverride = long.MaxValue / 4,
        };
        List<FastFramesFrame> actual = streamed.Rollout(prompt, noise, Frames).ToList();

        // The streamed run must have streamed every block, or the test proves nothing about streaming.
        Assert.Equal(model.Transformer.BlockCount, streamed.LastStreamedBlocks);
        Assert.Equal(Frames, actual.Count);
        for (int f = 0; f < Frames; f++)
        {
            AssertClose(expected[f].Latent, actual[f].Latent, $"streamed latent frame {f}", 1e-5);
            AssertClose(expected[f].Pixels, actual[f].Pixels, $"streamed pixels, latent frame {f}", 1e-5);
        }
    }

    /// <summary>The frame cache's placement does not change the clip on CUDA either: offloaded to page-locked host memory, with every block
    /// resident and with every block streamed (both on the upload stream), the latents and pixels are the resident cache's, bit for bit.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void AnOffloadedFrameCacheGivesTheSameClipOnCuda()
    {
        using IBackend cuda = HartsyInference.Engine.BackendFactory.CreateCuda(0);
        AssertOffloadedClipMatchesResident(cuda);
    }

    /// <summary>The same on Vulkan, whose offloaded cache copies through ordinary ops (<see cref="BackendHostRowTransfer"/>): no page-locked
    /// memory, no ahead uploads, the same bytes.</summary>
    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void AnOffloadedFrameCacheGivesTheSameClipOnVulkan()
    {
        using IBackend vulkan = HartsyInference.Engine.BackendFactory.CreateVulkan();
        Assert.Null(vulkan.HostRowTransfer);
        AssertOffloadedClipMatchesResident(vulkan);
    }

    private void AssertOffloadedClipMatchesResident(IBackend backend)
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        List<FastFramesFrame> expected = new FastFramesPipeline(backend, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.ForceOff, OffloadFrameCache = false,
        }.Rollout(prompt, noise, Frames).ToList();
        foreach (LowVramMode mode in (LowVramMode[])[LowVramMode.ForceOff, LowVramMode.ForceOn])
        {
            backend.FreeWeights(model.Transformer.EnumerateWeights());
            using FastFramesPipeline offloaded = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny)
            {
                StreamingMode = mode, OffloadFrameCache = true,
            };
            List<FastFramesFrame> actual = offloaded.Rollout(prompt, noise, Frames).ToList();
            Assert.Equal(Frames, actual.Count);
            for (int f = 0; f < Frames; f++)
            {
                Assert.Equal(expected[f].Latent, actual[f].Latent);
                Assert.Equal(expected[f].Pixels, actual[f].Pixels);
            }
        }
    }

    /// <summary>A cached pipeline runs clip after clip: the second clip reproduces the first from the same inputs. On CPU the placement is
    /// resident-only, so this checks the bookkeeping between clips; the CUDA variants below stream.</summary>
    [Fact]
    public void TwoClipsInARowOnOnePipelineMatch()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        List<FastFramesFrame> first = pipeline.Rollout(prompt, noise, Frames).ToList();
        // CPU is resident-only, so a clip that stayed resident leaves the generator marked resident for the next clip.
        Assert.True(pipeline.GeneratorResident, "a resident clip must leave the generator marked resident");
        List<FastFramesFrame> second = pipeline.Rollout(prompt, noise, Frames).ToList();

        Assert.Equal(Frames, second.Count);
        for (int f = 0; f < Frames; f++)
            Assert.True(first[f].Latent.AsSpan().SequenceEqual(second[f].Latent), $"latent frame {f} changed between clips.");
    }

    /// <summary>The text cross-attention K/V kept for the clip give the bytes of projecting them in every pass, and the cache is open only
    /// while the clip runs.</summary>
    [Fact]
    public void TheTextKvCacheGivesTheBytesOfThePerPassProjectionAndClosesWithTheClip()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend perPassBackend = new();
        FastFramesPipeline perPass = new(perPassBackend, model.Transformer, model.Refiner, model.Decoder, Tiny) { CacheTextKv = false };
        (List<FastFramesFrame> expected, bool openPerPass) = Collect(perPass.Rollout(prompt, noise, Frames), model);

        using CpuBackend backend = new();
        FastFramesPipeline cached = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        (List<FastFramesFrame> actual, bool openCached) = Collect(cached.Rollout(prompt, noise, Frames), model);

        Assert.False(openPerPass);
        Assert.True(openCached, "the clip did not keep the text K/V");
        Assert.False(model.Transformer.TextCrossAttentionKvOpen, "the text K/V cache outlived the clip");
        AssertSameClip(expected, actual, "cached text K/V");
    }

    /// <summary>The text K/V cache is keyed on the projected context's identity and cleared at the end of each clip, so a later clip on the same
    /// pipeline reads its own text: another prompt gives what a pipeline that never cached gives for it, a new tensor holding the first prompt's
    /// values gives the first clip again, and a prompt rewritten in place between clips gives what the per-pass projection gives in the same
    /// sequence (the projected context itself is cached per prompt tensor, with or without the K/V cache).</summary>
    [Fact]
    public void ALaterClipOnThePipelineReadsItsOwnText()
    {
        using TinyModel model = new();
        using Tensor promptA = PaddedPrompt(model);
        using Tensor promptB = PaddedPrompt(model);
        using Tensor promptA2 = PaddedPrompt(model);
        Span<float> b = promptB.AsSpan<float>();
        for (int i = 0; i < b.Length; i++)
            b[i] = b[i] * 0.5f + 0.1f;
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend backend = new();
        FastFramesPipeline cached = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        List<FastFramesFrame> clipA = cached.Rollout(promptA, noise, Frames).ToList();
        List<FastFramesFrame> clipB = cached.Rollout(promptB, noise, Frames).ToList();
        List<FastFramesFrame> clipA2 = cached.Rollout(promptA2, noise, Frames).ToList();

        using CpuBackend referenceBackend = new();
        FastFramesPipeline perPass = new(referenceBackend, model.Transformer, model.Refiner, model.Decoder, Tiny) { CacheTextKv = false };
        List<FastFramesFrame> referenceA = perPass.Rollout(promptA, noise, Frames).ToList();
        List<FastFramesFrame> referenceB = perPass.Rollout(promptB, noise, Frames).ToList();

        AssertSameClip(referenceB, clipB, "second prompt");
        AssertSameClip(clipA, clipA2, "first prompt's values in a new tensor");
        Assert.False(clipA[0].Latent.AsSpan().SequenceEqual(clipB[0].Latent), "the two prompts gave the same clip, so the test proves nothing");

        Span<float> a = promptA.AsSpan<float>();
        for (int i = 0; i < a.Length; i++)
            a[i] = -a[i];
        List<FastFramesFrame> rewritten = cached.Rollout(promptA, noise, Frames).ToList();
        List<FastFramesFrame> referenceRewritten = perPass.Rollout(promptA, noise, Frames).ToList();
        AssertSameClip(referenceRewritten, rewritten, "prompt rewritten in place");
        AssertSameClip(referenceA, clipA, "first prompt");
    }

    private static (List<FastFramesFrame> Frames, bool CacheOpen) Collect(IEnumerable<FastFramesFrame> rollout, TinyModel model)
    {
        List<FastFramesFrame> frames = [];
        bool open = false;
        foreach (FastFramesFrame frame in rollout)
        {
            open |= model.Transformer.TextCrossAttentionKvOpen;
            frames.Add(frame);
        }
        return (frames, open);
    }

    private static void AssertSameClip(List<FastFramesFrame> expected, List<FastFramesFrame> actual, string what)
    {
        Assert.Equal(expected.Count, actual.Count);
        for (int f = 0; f < expected.Count; f++)
        {
            Assert.True(expected[f].Latent.AsSpan().SequenceEqual(actual[f].Latent), $"{what}: latent frame {f} differs.");
            Assert.True(expected[f].Pixels.AsSpan().SequenceEqual(actual[f].Pixels), $"{what}: pixels of latent frame {f} differ.");
        }
    }

    /// <summary>The stage timer is instrumentation only: with <c>diagnostics.stageProfile</c> on the clip is bit-identical to the clip with it
    /// off, and it logs one line per latent frame and one totals line; with it off the pipeline holds no timer.</summary>
    [Fact]
    public void TheStageTimerChangesNothingAndLogsOneLinePerFramePlusTotals()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);
        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);

        Dictionary<string, long> beforeOff = StageCalls();
        List<FastFramesFrame> off = pipeline.Rollout(prompt, noise, Frames).ToList();
        Assert.Null(pipeline.LastStageTimer);
        // Off, no scope records: every stage's call count is where it was.
        Dictionary<string, long> afterOff = StageCalls();
        Assert.Empty(afterOff.Where(stage => stage.Value != beforeOff.GetValueOrDefault(stage.Key)).Select(stage => stage.Key));
        List<FastFramesFrame> on;
        Dictionary<string, long> before = StageCalls();
        using (KnobProfile.Create("fastframes-stage-timer").With(EngineKnobs.StageProfile, true).Push())
            on = pipeline.Rollout(prompt, noise, Frames).ToList();
        Dictionary<string, long> after = StageCalls();
        long Calls(string label) => after.GetValueOrDefault(label) - before.GetValueOrDefault(label);

        // Nine forwards (four steps and the clean pass of frame 0, two steps of each later frame) over two blocks.
        const int forwards = 9, blockCalls = forwards * 2;
        Assert.Equal(blockCalls, Calls("wan.selfAttn"));
        Assert.Equal(blockCalls, Calls("wan.crossAttn"));
        Assert.Equal(blockCalls, Calls("wan.ffn"));
        Assert.Equal(blockCalls, Calls("frameWise.kvAppend"));
        Assert.Equal(forwards, Calls("frameWise.textContext"));
        Assert.Equal(2 * blockCalls, Calls("attention.sdpaTokenMajor") + Calls("attention.sdpaHeadMajor"));

        for (int f = 0; f < Frames; f++)
        {
            Assert.True(off[f].Latent.AsSpan().SequenceEqual(on[f].Latent), $"latent frame {f} changed with the stage timer on.");
            Assert.True(off[f].Pixels.AsSpan().SequenceEqual(on[f].Pixels), $"pixels of latent frame {f} changed with the stage timer on.");
        }
        List<string> lines = pipeline.LastStageTimer!.Lines;
        Assert.Equal(Frames + 1, lines.Count);
        Assert.StartsWith("[FastFrames] stages frame 0: step0 ", lines[0], StringComparison.Ordinal);
        Assert.Contains("step3 ", lines[0], StringComparison.Ordinal);
        Assert.Contains("| clean pass ", lines[0], StringComparison.Ordinal);
        Assert.Contains("| refine ", lines[1], StringComparison.Ordinal);
        Assert.StartsWith("[FastFrames] stage totals, 3 frames (cache F32 resident, branches F32, streamed blocks 0 of 2)", lines[^1],
            StringComparison.Ordinal);
        output.WriteLine(string.Join(Environment.NewLine, lines));
    }

    private static Dictionary<string, long> StageCalls() =>
        StageProfiler.Snapshot().ToDictionary(stage => stage.Label, stage => stage.Calls, StringComparer.Ordinal);

    /// <summary>A resident clip, then a streamed clip, on one CUDA pipeline. The residency query is the check. After the resident clip the
    /// generator's weights are on the device and the pin is marked resident. After the streamed clip no generator weight is still on the
    /// device. Without the release in ReleaseOrKeepGenerator the resident clip's weights stay bound, and this test fails.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void ResidentThenStreamedClipsOnCudaReleaseTheGenerator()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using IBackend cuda = HartsyInference.Engine.BackendFactory.CreateCuda(0);
        FastFramesPipeline pipeline = new(cuda, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.ForceOff,
        };
        List<FastFramesFrame> resident = pipeline.Rollout(prompt, noise, Frames).ToList();

        Assert.True(pipeline.GeneratorResident, "a resident clip must leave the pin resident");
        Assert.True(model.Transformer.EnumerateWeights().Any(cuda.IsWeightResident),
            "a resident clip must leave generator weights on the device");

        pipeline.StreamingMode = LowVramMode.ForceOn;
        pipeline.StreamingHeadroomOverride = long.MaxValue / 4;
        List<FastFramesFrame> streamed = pipeline.Rollout(prompt, noise, Frames).ToList();

        Assert.Equal(model.Transformer.BlockCount, pipeline.LastStreamedBlocks);
        Assert.False(pipeline.GeneratorResident, "a streamed clip must release the generator");
        Assert.False(model.Transformer.EnumerateWeights().Any(cuda.IsWeightResident),
            "no generator weight may stay on the device after a streamed clip");
        for (int f = 0; f < Frames; f++)
            AssertClose(resident[f].Latent, streamed[f].Latent, $"streamed latent frame {f}", 1e-5);
    }

    /// <summary>The F16 attention and FFN branches, the path L takes, on CUDA against the F32 CPU rollout of the same model. The test asserts
    /// the F16 branch was chosen, so a pass cannot come from the F32 path. A CUDA fact.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void TheF16BranchRolloutOnCudaMatchesTheF32CpuRollout()
    {
        using TinyModel model = new(f16Branches: true);
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend cpu = new();
        List<FastFramesFrame> expected = new FastFramesPipeline(cpu, model.Transformer, model.Refiner, model.Decoder, Tiny)
            .Rollout(prompt, noise, Frames).ToList();

        using IBackend cuda = HartsyInference.Engine.BackendFactory.CreateCuda(0);
        Assert.Equal(DType.F16, model.Transformer.BranchActivation(cuda, singleGroup: true));
        FastFramesPipeline pipeline = new(cuda, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.ForceOff,
        };
        List<FastFramesFrame> actual = pipeline.Rollout(prompt, noise, Frames).ToList();

        Assert.Equal(Frames, actual.Count);
        for (int f = 0; f < Frames; f++)
            AssertClose(expected[f].Latent, actual[f].Latent, $"F16-branch latent frame {f}", 2e-2);
    }

    /// <summary>The rollout on Vulkan against the F32 CPU rollout of the same model. A Vulkan fact: without a device it is reported as
    /// skipped. Tolerance 2e-2: the Vulkan kernels are not bit-identical to the CPU path.</summary>
    [VulkanDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void TheRolloutOnVulkanMatchesTheCpuRollout()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend cpu = new();
        List<FastFramesFrame> expected = new FastFramesPipeline(cpu, model.Transformer, model.Refiner, model.Decoder, Tiny)
            .Rollout(prompt, noise, Frames).ToList();

        using IBackend vulkan = HartsyInference.Engine.BackendFactory.CreateVulkan();
        FastFramesPipeline pipeline = new(vulkan, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.ForceOff,
        };
        List<FastFramesFrame> actual = pipeline.Rollout(prompt, noise, Frames).ToList();

        Assert.Equal(Frames, actual.Count);
        for (int f = 0; f < Frames; f++)
            AssertClose(expected[f].Latent, actual[f].Latent, $"Vulkan latent frame {f}", 2e-2);
    }

    /// <summary>The CUDA rollout (resident, TF32 default GEMMs) against the CPU rollout on the same tiny model and inputs. The tolerance
    /// is the TF32 lane's: a looser bound than the exact-GEMM decoder test, because the refiner and the blocks run the default GEMMs.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void TheRolloutOnCudaMatchesTheCpuRollout()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend cpu = new();
        List<FastFramesFrame> expected = new FastFramesPipeline(cpu, model.Transformer, model.Refiner, model.Decoder, Tiny)
            .Rollout(prompt, noise, Frames).ToList();

        using IBackend cuda = HartsyInference.Engine.BackendFactory.CreateCuda(0);
        FastFramesPipeline pipeline = new(cuda, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.ForceOff,
        };
        List<FastFramesFrame> actual = pipeline.Rollout(prompt, noise, Frames).ToList();

        Assert.Equal(Frames, actual.Count);
        for (int f = 0; f < Frames; f++)
        {
            AssertClose(expected[f].Latent, actual[f].Latent, $"CUDA latent frame {f}", 1e-3);
            AssertClose(expected[f].Pixels, actual[f].Pixels, $"CUDA pixels, latent frame {f}", 1e-3);
        }
    }

    /// <summary>A resident clip leaves the generator marked resident. Disposing the pipeline releases it and makes a further clip refuse; a second
    /// dispose does nothing.</summary>
    [Fact]
    public void DisposingAResidentPipelineReleasesItsGenerator()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        pipeline.Rollout(prompt, noise, Frames).ToList();
        Assert.True(pipeline.GeneratorResident);

        pipeline.Dispose();
        Assert.False(pipeline.GeneratorResident, "disposing must release a resident generator");
        pipeline.Dispose();
        Assert.Throws<ObjectDisposedException>(() => pipeline.Rollout(prompt, noise, Frames).ToList());
    }

    /// <summary>A pipeline disposed after the first frame of a clip stops at the next frame: the enumerator refuses to continue.</summary>
    [Fact]
    public void DisposingMidClipStopsAtTheNextFrame()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        // A finished clip leaves the generator resident, so the clip disposed mid-way starts from a resident generator.
        pipeline.Rollout(prompt, noise, Frames).ToList();
        Assert.True(pipeline.GeneratorResident);

        int progressCalls = 0;
        using IEnumerator<FastFramesFrame> clip = pipeline.Rollout(prompt, noise, Frames, (_, _) => progressCalls++).GetEnumerator();
        Assert.True(clip.MoveNext());

        pipeline.Dispose();
        Assert.Throws<ObjectDisposedException>(() => clip.MoveNext());
        // The refusal comes before the frame's cache work and its progress report, and the finally has freed the generator.
        Assert.Equal(0, progressCalls);
        Assert.False(pipeline.GeneratorResident, "a clip disposed mid-way must leave the generator released");
    }

    /// <summary>A rollout created before Dispose and enumerated after it is refused, not run on a released pipeline.</summary>
    [Fact]
    public void EnumeratingARolloutAfterDisposeRefuses()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        IEnumerable<FastFramesFrame> clip = pipeline.Rollout(prompt, noise, Frames);
        pipeline.Dispose();

        Assert.Throws<ObjectDisposedException>(() => clip.ToList());
    }

    /// <summary>The CUDA form of the dispose test: after a resident clip some generator weight is on the device, and disposing the pipeline
    /// frees it. Without the release in Dispose this test fails.</summary>
    [CudaDeviceFact]
    [Trait("Category", "GpuIntegration")]
    public void DisposingAResidentPipelineFreesTheGeneratorOnCuda()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using IBackend cuda = HartsyInference.Engine.BackendFactory.CreateCuda(0);
        FastFramesPipeline pipeline = new(cuda, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.ForceOff,
        };
        pipeline.Rollout(prompt, noise, Frames).ToList();
        Assert.True(model.Transformer.EnumerateWeights().Any(cuda.IsWeightResident),
            "a resident clip must leave generator weights on the device");

        pipeline.Dispose();
        Assert.False(model.Transformer.EnumerateWeights().Any(cuda.IsWeightResident),
            "disposing must free the generator's device weights");
    }

    [Fact]
    public void GenerateFramesYieldsTheEightBitFramesWithTheLeadingOnesDropped()
    {
        using TinyModel model = new();
        using Tensor prompt = new(new TensorShape(8, 16), DType.F32);
        for (int i = 0; i < prompt.ElementCount; i++)
            prompt.AsSpan<float>()[i] = (i % 7 - 3) * 0.2f;

        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        List<VideoFrame> video = pipeline.GenerateFrames(prompt, new FastFramesSeededNoise(11, Tiny), Frames).ToList();

        Assert.Equal(9, video.Count);
        Assert.All(video, f => Assert.Equal(64 * 96 * 3, f.Rgb.Length));
        Assert.Equal(Enumerable.Range(0, 9), video.Select(f => f.Index));
        Assert.Contains(video, f => f.Rgb.Distinct().Count() > 1);
        // Seeded noise is deterministic.
        List<VideoFrame> again = pipeline.GenerateFrames(prompt, new FastFramesSeededNoise(11, Tiny), Frames).ToList();
        Assert.True(video[4].Rgb.AsSpan().SequenceEqual(again[4].Rgb));
    }

    /// <summary>Each layer allocates rows for the entire clip on its first write. Later denoise passes, the clean
    /// pass and refinement replace rows without charging the same allocation again.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void HostFrameBudgetSurvivesPressureAndCountsEachPairOnce(bool offload)
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);
        using CpuBackend backend = new();
        using FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            OffloadFrameCache = offload,
        };
        const long layerBytes = 2L * Frames * (Height / 2) * (Width / 2) * 64 * sizeof(float);

        long[] pairs = offload ? [layerBytes, layerBytes, layerBytes, layerBytes] : [layerBytes, layerBytes];
        long totalBytes = pairs.Sum();
        Assert.Equal(totalBytes, pipeline.RequiredHostRows(Frames));
        FastFramesPixelDecoderConfig decoder = model.Decoder.Config;
        long plane = (long)decoder.Dim * (decoder.LowBlocks + decoder.HighBlocks) * (Height / 2) * (Width / 2) * sizeof(float);
        Assert.Equal(2 * plane, pipeline.RequiredHostHistory(Frames));

        ClipBudget cold = new(refuseAt: 0);
        Assert.Same(cold.Refusal, Assert.Throws<InvalidOperationException>(() =>
            pipeline.GenerateWithBudget(prompt, noise, Frames, cold, null, default).ToList()));
        Assert.Equal(totalBytes, Assert.Single(cold.Reservations));
        Assert.Empty(cold.Materializations);
        Assert.Empty(cold.DecoderGrowth);
        Assert.Empty(cold.Rechecks);
        Assert.False(model.Transformer.TextCrossAttentionKvOpen);

        // The first latent frame yields one RGB frame. A recheck failure must stop before the next four.
        ClipBudget pressure = new(refuseAt: 2);
        int delivered = 0;
        Assert.Same(pressure.Refusal, Assert.Throws<InvalidOperationException>(() =>
        {
            foreach (VideoFrame _ in pipeline.GenerateWithBudget(prompt, noise, Frames, pressure, null, default))
                delivered++;
        }));
        Assert.Equal(1, delivered);
        Assert.Equal(plane, Assert.Single(pressure.DecoderGrowth));
        Assert.Equal(new[] { 0L, totalBytes }, pressure.Rechecks);
        Assert.False(model.Transformer.TextCrossAttentionKvOpen);

        ClipBudget accepted = new();
        List<VideoFrame> actual = [];
        int completed = 0;
        foreach (VideoFrame frame in pipeline.GenerateWithBudget(prompt, noise, Frames, accepted,
            (done, _) => completed = done, default))
        {
            if (actual.Count == 0)
            {
                Assert.Equal(0, completed);
                Assert.Equal(totalBytes, Assert.Single(accepted.Reservations));
                Assert.Equal(pairs, accepted.Materializations);
                Assert.Equal(0L, Assert.Single(accepted.Rechecks));
            }
            actual.Add(frame);
        }
        Assert.Equal(Frames, completed);
        Assert.Equal(totalBytes, Assert.Single(accepted.Reservations));
        Assert.Equal(pairs, accepted.Materializations);
        Assert.Equal(new[] { 0L, totalBytes, totalBytes }, accepted.Rechecks);
        Assert.Equal(new[] { plane, plane }, accepted.DecoderGrowth);
        Assert.False(model.Transformer.TextCrossAttentionKvOpen);

        List<VideoFrame> expected = pipeline.GenerateFrames(prompt, noise, Frames).ToList();
        Assert.Equal(9, actual.Count);
        Assert.Equal(expected.Count, actual.Count);
        for (int i = 0; i < actual.Count; i++)
            Assert.Equal(expected[i].Rgb, actual[i].Rgb);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void BatchedPromptCountsEveryTextRowAndOptionalCacheMissPreservesRgb(bool admit)
    {
        using TinyModel model = new();
        using Tensor prompt = FastFramesOps.CopyF32(model.Io["prompt_embeds"], new TensorShape(1, 8, 16));
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);
        using CpuBackend backend = new();
        using FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        ClipBudget budget = new() { AllowText = admit };
        List<VideoFrame> actual = [];
        foreach (VideoFrame frame in pipeline.GenerateWithBudget(prompt, noise, Frames, budget, null, default))
        {
            Assert.Equal(admit, model.Transformer.TextCrossAttentionKvOpen);
            Assert.False(budget.PendingText);
            actual.Add(frame);
        }
        Assert.Equal(2L * 2 * 8 * 64 * sizeof(float), Assert.Single(budget.TextRequests));
        Assert.False(model.Transformer.TextCrossAttentionKvOpen);
        using Tensor flat = PaddedPrompt(model);
        List<VideoFrame> expected = pipeline.GenerateFrames(flat, noise, Frames).ToList();
        Assert.Equal(9, actual.Count);
        for (int i = 0; i < actual.Count; i++) Assert.Equal(expected[i].Rgb, actual[i].Rgb);
    }

    private sealed class ClipBudget(int refuseAt = -1) : IFastFramesHostBudget
    {
        internal bool AllowText { get; init; } = true;
        internal bool PendingText { get; private set; }
        internal List<long> TextRequests { get; } = [];

        public IDisposable? TryReserveText(long bytes)
        {
            TextRequests.Add(bytes);
            if (!AllowText) return null;
            PendingText = true;
            return new TextClaim(this);
        }

        private sealed class TextClaim(ClipBudget owner) : IDisposable
        {
            public void Dispose() => owner.PendingText = false;
        }

        internal InvalidOperationException Refusal { get; } = new("injected host pressure");
        internal List<long> Reservations { get; } = [];
        internal List<long> Materializations { get; } = [];
        internal List<long> Rechecks { get; } = [];

        public void ReserveCache(long bytes)
        {
            Reservations.Add(bytes);
            if (refuseAt == 0) throw Refusal;
        }

        internal List<long> DecoderGrowth { get; } = [];

        public void DecoderMaterialized(long bytes) => DecoderGrowth.Add(bytes);

        public void Materialized(long bytes)
        {
            Assert.Single(Reservations);
            Assert.Single(Rechecks);
            Materializations.Add(bytes);
        }

        public void Recheck()
        {
            Assert.Single(Reservations);
            Rechecks.Add(Materializations.Sum());
            if (Rechecks.Count == refuseAt) throw Refusal;
        }
    }

    /// <summary>The constructor refuses a recipe or a component that does not fit the others, naming both sides, before any frame runs.</summary>
    [Fact]
    public void ThePipelineRefusesComponentsThatDoNotFitItsRecipe()
    {
        using TinyModel model = new();
        using CpuBackend backend = new();
        Assert.Throws<ArgumentException>(() => new FastFramesPipeline(backend, model.Transformer, model.Refiner, model.Decoder,
            Tiny with { LatentChannels = 8 }));
        Assert.Throws<ArgumentException>(() => new FastFramesPipeline(backend, model.Transformer, model.Refiner, model.Decoder,
            Tiny with { LatentHeight = 9 }));
        using FastFramesKvRefiner threeLayers = new(model.Refiner.Config with { Layers = 3 });
        Assert.Throws<ArgumentException>(() => new FastFramesPipeline(backend, model.Transformer, threeLayers, model.Decoder, Tiny));
    }

    /// <summary>The arguments are checked when the call is made, not when the consumer first asks for a frame.</summary>
    [Fact]
    public void TheArgumentsAreCheckedWhenTheCallIsMade()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);
        Assert.Throws<ArgumentOutOfRangeException>(() => pipeline.Rollout(prompt, noise, 0));
        Assert.Throws<ArgumentNullException>(() => pipeline.GenerateFrames(null!, noise, Frames));
    }

    /// <summary>A rollout cancelled after its first frame leaves nothing behind that stops the next one: the same pipeline then
    /// generates a full clip.</summary>
    [Fact]
    public void ACancelledRolloutLeavesThePipelineUsable()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        using CancellationTokenSource cancel = new();
        Assert.Throws<OperationCanceledException>(() => pipeline.Rollout(prompt, new FastFramesSeededNoise(11, Tiny), Frames,
            (done, _) => { if (done == 1) cancel.Cancel(); }, cancel.Token).ToList());

        List<VideoFrame> video = pipeline.GenerateFrames(prompt, new FastFramesSeededNoise(11, Tiny), Frames).ToList();
        Assert.Equal(9, video.Count);
    }

    /// <summary>A diverged rollout (non-finite pixels) is refused, not rendered as black.</summary>
    [Fact]
    public void ANonFiniteRolloutIsRefusedNotRendered()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        using CpuBackend backend = new();
        FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny);
        Assert.Throws<InvalidOperationException>(() => pipeline.GenerateFrames(prompt, new NaNNoise(), Frames).ToList());
    }

    /// <summary>The frame cache's placement does not change the frames: a clip with the cache offloaded to host memory (each slot leaves the device
    /// as written, each join stages it back) gives the same latents as a resident cache, on the CPU, with the same noise.</summary>
    [Fact]
    public void AnOffloadedFrameCacheGivesTheSameFramesAsAResidentOne()
    {
        using TinyModel model = new(f16Branches: false);
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend cpu = new();
        List<FastFramesFrame> resident = new FastFramesPipeline(cpu, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            OffloadFrameCache = false,
        }.Rollout(prompt, noise, Frames).ToList();
        List<FastFramesFrame> offloaded = new FastFramesPipeline(cpu, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            OffloadFrameCache = true,
        }.Rollout(prompt, noise, Frames).ToList();

        Assert.Equal(Frames, offloaded.Count);
        for (int f = 0; f < Frames; f++)
            Assert.Equal(resident[f].Latent, offloaded[f].Latent);
    }

    /// <summary>The same on a CPU backend that page-locks the cache and copies ahead like CUDA's: the frames are the resident cache's, the cache is
    /// page-locked within the host budget, and every copy token is consumed by the end of the clip.</summary>
    [Fact]
    public void APageLockedOffloadedFrameCacheGivesTheSameFramesAsAResidentOne()
    {
        using TinyModel model = new(f16Branches: false);
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);

        using CpuBackend cpu = new();
        List<FastFramesFrame> resident = new FastFramesPipeline(cpu, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            OffloadFrameCache = false,
        }.Rollout(prompt, noise, Frames).ToList();
        RecordingHostTransfer transfer = new();
        List<FastFramesFrame> offloaded = new FastFramesPipeline(transfer.Wrap(cpu), model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            OffloadFrameCache = true,
        }.Rollout(prompt, noise, Frames).ToList();

        Assert.Equal(Frames, offloaded.Count);
        for (int f = 0; f < Frames; f++)
            Assert.Equal(resident[f].Latent, offloaded[f].Latent);
        Assert.Empty(transfer.Outstanding);
        Assert.Equal(0, transfer.PinnedBytes);
        Assert.True(transfer.DownloadedRows > 0);
    }

    private static Tensor PaddedPrompt(TinyModel model) =>
        // An owned copy: the fixture's prompt embeddings are already padded to the generator's 8 rows.
        FastFramesOps.CopyF32(model.Io["prompt_embeds"], new TensorShape(8, 16));

    private void AssertClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, string what, double tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        double scale = 0, error = 0, maxAbs = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"{what} holds a non-finite value");
            scale += (double)expected[i] * expected[i];
            double d = expected[i] - actual[i];
            error += d * d;
            maxAbs = Math.Max(maxAbs, Math.Abs(d));
        }
        Assert.True(scale > 1e-3, $"{what}: the reference is all zeros, so the comparison proves nothing");
        double relative = Math.Sqrt(error / scale);
        output.WriteLine($"{what}: relative RMS {relative:E2}, max abs {maxAbs:E2}, reference RMS {Math.Sqrt(scale / expected.Length):E2}");
        Assert.True(relative < tolerance, $"{what}: relative RMS error {relative:E2} (max abs {maxAbs:E2}) against upstream, tolerance {tolerance:E1}");
    }

    /// <summary>Paths that skip the prefix sizing keep the cache-only check after the placement: a clip whose tiny cache fits 64 MB free still
    /// runs there, though 64 MB is short of the 1 GiB activation allowance the sized path requires.</summary>
    [Theory]
    [InlineData(LowVramMode.ForceOn, false)]
    [InlineData(LowVramMode.ForceOn, null)]
    [InlineData(LowVramMode.Auto, false)]
    public void AClipOnAPathThatSkipsTheSizingIsCheckedForItsCacheOnly(LowVramMode mode, bool? offloadFrameCache)
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);
        using CpuBackend cpu = new();
        IBackend backend = ReportedVramBackend.Wrap(cpu, freeBytes: 64L << 20, totalBytes: 80L << 30, out _);

        using FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = mode,
            OffloadFrameCache = offloadFrameCache,
        };

        Assert.Equal(Frames, pipeline.Rollout(prompt, noise, Frames).Count());
    }

    /// <summary>A warm pinned prefix reused while still resident skips the sizing, so the second clip is checked for its cache only even when the
    /// free memory has fallen below the activation allowance since the first.</summary>
    [Fact]
    public void AWarmPrefixReusedWhileResidentIsCheckedForItsCacheOnly()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);
        using CpuBackend cpu = new();
        IBackend backend = ReportedVramBackend.Wrap(cpu, freeBytes: 64L << 30, totalBytes: 80L << 30, out ReportedVramBackend reported);
        using FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.Auto,
        };
        Assert.Equal(Frames, pipeline.Rollout(prompt, noise, Frames).Count());
        Assert.True(pipeline.GeneratorResident);

        reported.FreeBytes = 64L << 20;

        Assert.Equal(Frames, pipeline.Rollout(prompt, noise, Frames).Count());
    }

    /// <summary>Where the placement sized the prefix and the cache mode is automatic, a clip the placement could not make room for even at prefix 0
    /// is refused before its first frame, in MB, with the retry named.</summary>
    [Fact]
    public void ASizedPlacementThatCannotHoldTheActivationAllowanceIsRefusedBeforeTheFirstFrame()
    {
        using TinyModel model = new();
        using Tensor prompt = PaddedPrompt(model);
        SavedNoise noise = new(model.Io["noise"], model.Io["transition"]);
        using CpuBackend cpu = new();
        IBackend backend = ReportedVramBackend.Wrap(cpu, freeBytes: 64L << 20, totalBytes: 80L << 30, out _);
        int frames = 0;

        using FastFramesPipeline pipeline = new(backend, model.Transformer, model.Refiner, model.Decoder, Tiny)
        {
            StreamingMode = LowVramMode.Auto,
        };

        InvalidOperationException refused = Assert.Throws<InvalidOperationException>(() =>
        {
            foreach (FastFramesFrame _ in pipeline.Rollout(prompt, noise, Frames)) frames++;
        });
        Assert.Equal(0, frames);
        Assert.Contains("MB free after placing the generator", refused.Message);
        Assert.Contains("activations 1024 MB", refused.Message);
        Assert.Contains("a retry places the generator again", refused.Message);
        Assert.False(pipeline.GeneratorResident);
    }

    /// <summary>The fixture's checkpoints, loaded once per test. The sources stay open until the components are gone, because a
    /// loaded component may read the checkpoint's memory.</summary>
    private sealed class TinyModel : IDisposable
    {
        private readonly CheckpointSource _generator, _refinerSource, _decoderSource, _io;

        public TinyModel(bool f16Branches = false)
        {
            string dir = Path.Combine(AppContext.BaseDirectory, "Fixtures", "fastframes_tiny");
            _generator = CheckpointSource.Open(Path.Combine(dir, "generator.safetensors"));
            _refinerSource = CheckpointSource.Open(Path.Combine(dir, "refiner.safetensors"));
            _decoderSource = CheckpointSource.Open(Path.Combine(dir, "decoder.safetensors"));
            _io = CheckpointSource.Open(Path.Combine(dir, "io.safetensors"));

            WanVideoConfig wan = new()
            {
                NumHeads = 2, HeadDim = 32, NumLayers = 2, FfnDim = 32, InChannels = Channels, OutChannels = Channels,
                VaeLatentChannels = Channels, TextDim = 16, FreqDim = 256, VaeSpatialCompression = 8,
                F16Branches = f16Branches,
            };
            Transformer = new WanVideoTransformer(wan);
            Transformer.LoadWeights(WanVideoCheckpointConverter.Convert(_generator.Weights, _generator.Header.Metadata).Transformer);
            Refiner = new FastFramesKvRefiner(FastFramesKvRefiner.DetectConfig(_refinerSource.Weights, heads: 2) with { StemHeads = 8, FrequencyDim = 256 });
            Refiner.LoadWeights(_refinerSource.Weights);
            FastFramesPixelDecoderConfig decoderConfig = FastFramesPixelDecoder.DetectConfig(_decoderSource.Weights);
            Assert.True(decoderConfig.HasBridge);
            Decoder = new FastFramesPixelDecoder(decoderConfig);
            Decoder.LoadWeights(_decoderSource.Weights);
        }

        public WanVideoTransformer Transformer { get; }

        public FastFramesKvRefiner Refiner { get; }

        public FastFramesPixelDecoder Decoder { get; }

        public IReadOnlyDictionary<string, Tensor> Io => _io.Weights;

        public void Dispose()
        {
            Decoder.Dispose();
            Refiner.Dispose();
            Transformer.Dispose();
            _io.Dispose();
            _decoderSource.Dispose();
            _refinerSource.Dispose();
            _generator.Dispose();
        }
    }

    private sealed class SavedNoise(Tensor initial, Tensor transition) : IFastFramesNoise
    {
        private readonly float[] _initial = initial.AsReadOnlySpan<float>().ToArray();       // [frames, 16, 8, 12]
        private readonly float[] _transition = transition.AsReadOnlySpan<float>().ToArray(); // [3, frames, 16, 8, 12]
        private const int FrameValues = Channels * Height * Width;

        public float[] Initial(int frame) => _initial.AsSpan(frame * FrameValues, FrameValues).ToArray();

        public float[] Transition(int step, int frame) => _transition.AsSpan((step * Frames + frame) * FrameValues, FrameValues).ToArray();
    }

    private sealed class NaNNoise : IFastFramesNoise
    {
        public float[] Initial(int frame) => Enumerable.Repeat(float.NaN, Channels * Height * Width).ToArray();

        public float[] Transition(int step, int frame) => Enumerable.Repeat(float.NaN, Channels * Height * Width).ToArray();
    }
}
