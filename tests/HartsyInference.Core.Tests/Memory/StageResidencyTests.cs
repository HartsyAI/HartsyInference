using HartsyInference.Core.Exceptions;
using HartsyInference.Core.Memory.Vram;
using HartsyInference.Core.Tensors;
using HartsyInference.Tests.Shared;
using Xunit;

namespace HartsyInference.Core.Tests.Memory;

/// <summary>The shared stage-residency helper by itself, over a backend that writes down every weight upload and free.</summary>
public sealed class StageResidencyTests : IDisposable
{
    private readonly List<Tensor> _first = [new(new TensorShape(4), DType.F32), new(new TensorShape(8), DType.F32)];
    private readonly List<Tensor> _second = [new(new TensorShape(16), DType.F32)];
    private readonly ResidencyRecorder _recorder = ResidencyRecorder.Create();

    public void Dispose()
    {
        foreach (Tensor t in _first.Concat(_second)) t.Dispose();
        _recorder.Dispose();
    }

    private StageResidency Residency(bool preloadResident) => new(() => [_first, _second], preloadResident);

    private string Kinds() => string.Join(",", _recorder.Calls.Select(c => c.Kind));

    [Fact]
    public void AnUnmanagedRunMakesNoBackendCallEvenWhenItFails()
    {
        StageResidency residency = Residency(preloadResident: true);
        _recorder.Vram = (100, 1_000);

        StagePlacement placement = residency.Plan(_recorder.Backend, StageResidencyRequest.Unmanaged, 50);
        int result = residency.Run(_recorder.Backend, placement, _first, () => 7);
        residency.Fail(_recorder.Backend, placement, new InvalidOperationException());
        residency.Release();

        Assert.Equal(StagePlacement.Unmanaged, placement);
        Assert.Equal(7, result);
        Assert.Empty(_recorder.Calls);
        Assert.Equal(0, _recorder.VramReads);
    }

    [Theory]
    [InlineData(StageResidencyRequest.Sequential, 10_000, StagePlacement.Sequential, 0)]
    [InlineData(StageResidencyRequest.Auto, 10_000, StagePlacement.Resident, 100)]
    [InlineData(StageResidencyRequest.Auto, 10, StagePlacement.Sequential, 0)]
    public void TheFirstManagedPlanAfterAnUnmanagedRunFreesEveryStageOnce(StageResidencyRequest request, long free, StagePlacement expected, long resident)
    {
        StageResidency residency = Residency(preloadResident: false);
        _recorder.Vram = (free, 20_000);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Unmanaged, 100);

        Assert.Equal(expected, residency.Plan(_recorder.Backend, request, 100));

        // Before the free memory is read, so what the unmanaged run left does not count as someone else's.
        Assert.Equal(["free", "free"], _recorder.Events.Take(2));
        Assert.Equal(_first, _recorder.Calls[0].Tensors);
        Assert.Equal(_second, _recorder.Calls[1].Tensors);
        Assert.Equal(resident, residency.ResidentBytes);
        _recorder.Clear();
        residency.Plan(_recorder.Backend, request, 100);
        Assert.Empty(_recorder.Calls);
    }

    [Fact]
    public void AnUnmanagedRunIsFreedOnItsOwnBackendAndTakesTheResidentCountOfThatBackendWithIt()
    {
        StageResidency residency = Residency(preloadResident: false);
        using ResidencyRecorder other = ResidencyRecorder.Create();
        residency.Plan(_recorder.Backend, StageResidencyRequest.Resident, 5_000);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Unmanaged, 100);

        // The 5,000 counted before went with the free; a figure that stayed would count as free memory here.
        _recorder.Vram = (100, 20_000);
        Assert.Equal(StagePlacement.Sequential, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 1_000));
        Assert.Equal("free,free", Kinds());

        residency.Plan(_recorder.Backend, StageResidencyRequest.Unmanaged, 100);
        residency.Plan(other.Backend, StageResidencyRequest.Sequential, 0);
        Assert.Equal("free,free,free,free", Kinds());
        Assert.Empty(other.Calls);
    }

    [Fact]
    public void ASequentialStageUploadsItsWeightsAndFreesThemWhenItReturnsThrowsOrIsCancelled()
    {
        StageResidency residency = Residency(preloadResident: false);
        StagePlacement placement = residency.Plan(_recorder.Backend, StageResidencyRequest.Sequential, 0);

        residency.Run(_recorder.Backend, placement, _first, () => 1);
        Assert.Throws<InvalidOperationException>(() => residency.Run<int>(_recorder.Backend, placement, _second, () => throw new InvalidOperationException()));
        Assert.Throws<OperationCanceledException>(() => residency.Run(_recorder.Backend, placement, _first, () => throw new OperationCanceledException()));

        Assert.Equal("preload,free,preload,free,preload,free", Kinds());
        Assert.Equal(_first, _recorder.Calls[1].Tensors);
        Assert.Equal(_second, _recorder.Calls[3].Tensors);
        Assert.Empty(_recorder.Held);
    }

    [Theory]
    [InlineData(true, "preload")]
    [InlineData(false, "")]
    public void AResidentStageNeverFreesAndPreloadsOnlyWhenTheHelperWasBuiltToDoSo(bool preloadResident, string expected)
    {
        StageResidency residency = Residency(preloadResident);
        StagePlacement placement = residency.Plan(_recorder.Backend, StageResidencyRequest.Resident, 123);

        residency.Run(_recorder.Backend, placement, _first, () => 0);

        Assert.Equal(expected, Kinds());
        Assert.Equal(123, residency.ResidentBytes);
        Assert.Equal(0, _recorder.VramReads);
    }

    [Fact]
    public void AutoWeighsTheWorkingSetBesideTheWeightsAndAThirdOfThemForActivations()
    {
        StageResidency residency = Residency(preloadResident: false);
        // 300 of weights need 400 with their margin, and 50 more for the working set.
        _recorder.Vram = (449, 10_000);
        Assert.Equal(StagePlacement.Sequential, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 300, workingBytes: 50));
        _recorder.Vram = (450, 10_000);
        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 300, workingBytes: 50));
        // Only the weights are remembered as resident: the working set is gone when the run ends.
        Assert.Equal(300, residency.ResidentBytes);
        Assert.Equal(2, _recorder.VramReads);
    }

    [Fact]
    public void AutoHandsThePoolBackBeforeItReadsTheFreeMemoryAndTheOtherRequestsNeverDo()
    {
        StageResidency residency = Residency(preloadResident: true);
        // Weights 1,000 resident, a pool holding the rest: the driver reads 100 free until the pool is trimmed, then 10,000.
        _recorder.Vram = (10_000, 20_000);
        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 1_000));
        _recorder.Vram = (100, 20_000);
        _recorder.VramAfterTrim = (10_000, 20_000);
        _recorder.Clear();

        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 1_000));
        Assert.Equal("trim", Assert.Single(_recorder.Events));
        Assert.Empty(_recorder.Calls);

        _recorder.Clear();
        residency.Plan(_recorder.Backend, StageResidencyRequest.Unmanaged, 1_000);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Resident, 1_000);
        residency.Run(_recorder.Backend, StagePlacement.Resident, _first, () => 0);
        residency.Run(_recorder.Backend, StagePlacement.Unmanaged, _first, () => 0);
        Assert.DoesNotContain("trim", _recorder.Events);
    }

    [Fact]
    public void ASequentialStageHandsThePoolBackAfterFreeingItsWeightsEvenWhenItFails()
    {
        StageResidency residency = Residency(preloadResident: false);

        residency.Run(_recorder.Backend, StagePlacement.Sequential, _first, () => 1);
        Assert.Throws<InvalidOperationException>(() => residency.Run<int>(_recorder.Backend, StagePlacement.Sequential, _second, () => throw new InvalidOperationException()));

        Assert.Equal(["preload", "free", "trim", "preload", "free", "trim"], _recorder.Events);
    }

    [Fact]
    public void ARunOnPartOfTheStagesDoesNotShrinkWhatTheOthersStillHold()
    {
        StageResidency residency = Residency(preloadResident: false);
        _recorder.Vram = (10_000, 20_000);
        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 1_000));

        // The card now has 400 free beside the 1,000 held: a run on all stages fits only if that 1,000 is still counted after the run on part of them.
        _recorder.Vram = (400, 20_000);
        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 300));
        Assert.Equal(1_000, residency.ResidentBytes);
        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 1_000));
        Assert.Empty(_recorder.Calls);
    }

    [Fact]
    public void AutoOnABackendThatCannotReportItsMemoryRunsOneStageAtATime()
    {
        StageResidency residency = Residency(preloadResident: false);
        _recorder.Vram = (0, 0);

        Assert.Equal(StagePlacement.Sequential, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 0));
    }

    [Fact]
    public void ADecisionThatNoLongerFitsFreesEveryStageAResidentRunLeftBehind()
    {
        StageResidency residency = Residency(preloadResident: false);
        _recorder.Vram = (10_000, 20_000);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 100);
        Assert.Empty(_recorder.Calls);

        // The device is full of someone else's memory: the 100 held plus 10 free is under the 133 a fit needs, and the device is not swept.
        _recorder.Vram = (10, 20_000);
        StagePlacement placement = residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 100);

        Assert.Equal(StagePlacement.Sequential, placement);
        Assert.Equal("free,free", Kinds());
        Assert.Equal(_first, _recorder.Calls[0].Tensors);
        Assert.Equal(_second, _recorder.Calls[1].Tensors);
        Assert.Equal(0, residency.ResidentBytes);
    }

    [Fact]
    public void ASweptDeviceMakesTheHelperForgetWhatItBelievedResidentAndFreeNothing()
    {
        StageResidency residency = Residency(preloadResident: false);
        _recorder.Vram = (10_000, 20_000);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 5_000);

        // Used memory (200) is below the 5,000 the helper thinks it holds: someone else freed it.
        _recorder.Vram = (19_800, 20_000);
        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 100));
        Assert.Empty(_recorder.Calls);
        Assert.Equal(100, residency.ResidentBytes);

        // Too small now, with the 100 believed resident and not swept: that one run frees every stage, and a second run has nothing left to free.
        _recorder.Vram = (0, 20_000);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 5_000);
        Assert.Equal("free,free", Kinds());
        residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 5_000);
        Assert.Equal("free,free", Kinds());
    }

    [Fact]
    public void SequentialAndAChangeOfBackendFreeWhatTheOldRunLeftResident()
    {
        StageResidency residency = Residency(preloadResident: false);
        using ResidencyRecorder other = ResidencyRecorder.Create();
        _recorder.Vram = (10_000, 20_000);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 100);

        // A second backend: the first one's weights are freed there, and the count starts again.
        other.Vram = (10_000, 20_000);
        residency.Plan(other.Backend, StageResidencyRequest.Auto, 100);
        Assert.Equal("free,free", Kinds());
        Assert.Empty(other.Calls);

        // Asking for one stage at a time frees what the resident run left on the current backend.
        residency.Plan(other.Backend, StageResidencyRequest.Sequential, 0);
        Assert.Equal(["free", "free"], other.Calls.Select(c => c.Kind));
        Assert.Equal(0, residency.ResidentBytes);
    }

    [Fact]
    public void OnlyAFailedResidentRunThatRanOutOfMemoryRulesResidentOutForGood()
    {
        StageResidency residency = Residency(preloadResident: false);
        _recorder.Vram = (1_000_000, 2_000_000);
        Exception oom = new AggregateException(new InvalidOperationException("x", new OutOfVramException(2, 1)));

        residency.Fail(_recorder.Backend, StagePlacement.Sequential, oom);
        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 100));
        residency.Fail(_recorder.Backend, StagePlacement.Resident, new InvalidOperationException("not memory"));
        Assert.Equal(StagePlacement.Resident, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 100));

        _recorder.Clear();
        residency.Fail(_recorder.Backend, StagePlacement.Resident, oom);
        // Everything was freed on the failure, and with plenty of room the helper still will not go resident again.
        Assert.Equal("free,free", Kinds());
        Assert.Equal(0, residency.ResidentBytes);
        Assert.Equal(StagePlacement.Sequential, residency.Plan(_recorder.Backend, StageResidencyRequest.Auto, 100));
    }

    /// <summary>A stage that failed at its smallest plan gets more room in the next run only when this one was resident, so only then is a repeat worth it.</summary>
    [Theory]
    [InlineData(StagePlacement.Resident, false)]
    [InlineData(StagePlacement.Sequential, true)]
    [InlineData(StagePlacement.Unmanaged, true)]
    public void AFailedResidentRunSaysThatARepeatCanHelp(StagePlacement placement, bool cannotHelp)
    {
        StageResidency residency = Residency(preloadResident: false);
        OutOfVramException final = new("the smallest part was refused") { RetryCannotHelp = true };

        residency.Fail(_recorder.Backend, placement, new AggregateException(new InvalidOperationException("x", final)));

        Assert.Equal(cannotHelp, final.RetryCannotHelp);
    }

    [Fact]
    public void AFailureFreesEveryStageAndZeroesTheCount()
    {
        StageResidency residency = Residency(preloadResident: false);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Resident, 99);

        residency.Fail(_recorder.Backend, StagePlacement.Resident, new InvalidOperationException());

        Assert.Equal("free,free", Kinds());
        Assert.Equal(0, residency.ResidentBytes);
    }

    [Fact]
    public void AReloadFreesTheOldTensorsBeforeTheNewOnesReplaceThem()
    {
        List<Tensor> stage = [_first[0]];
        StageResidency residency = new(() => [stage], preloadResident: false);
        residency.Plan(_recorder.Backend, StageResidencyRequest.Resident, 10);

        residency.Release();
        stage = [_second[0]];
        residency.Plan(_recorder.Backend, StageResidencyRequest.Resident, 10);
        residency.Fail(_recorder.Backend, StagePlacement.Resident, new InvalidOperationException());

        Assert.Equal(_first[0], _recorder.Calls[0].Tensors.Single());
        // The stages are read when they are used, so the failure frees the replacement and not a stale snapshot.
        Assert.Equal(_second[0], _recorder.Calls[1].Tensors.Single());
    }

    [Fact]
    public void LowVramModeMapsToTheRequestItMeans()
    {
        Assert.Equal(StageResidencyRequest.Auto, StageResidency.RequestFor(LowVramMode.Auto));
        Assert.Equal(StageResidencyRequest.Sequential, StageResidency.RequestFor(LowVramMode.ForceOn));
        Assert.Equal(StageResidencyRequest.Unmanaged, StageResidency.RequestFor(LowVramMode.ForceOff));
    }

    [Fact]
    public void WeightBytesSumsElementCountTimesDtypeSize()
        => Assert.Equal(4 * 4 + 8 * 4 + 16 * 4, StageResidency.WeightBytes(_first.Concat(_second)));
}
