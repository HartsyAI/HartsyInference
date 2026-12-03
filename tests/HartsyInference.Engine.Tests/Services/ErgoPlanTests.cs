using HartsyInference.Engine.Placement;
using HartsyInference.Engine.Services;
using HartsyInference.LLM.Models.Ergo;

namespace HartsyInference.Engine.Tests.Services;

/// <summary>The Ergo fit check the Text service runs before a load, from the tiny checkpoint's real byte counts.</summary>
public sealed class ErgoPlanTests
{
    private static string Dir => Path.Combine(AppContext.BaseDirectory, "Fixtures", "Ergo", "tiny", "mxfp4");

    private static (ErgoLayerBytes Bytes, ErgoAdmission Admission) Tiny()
    {
        ErgoHfConfig config = ErgoHfConfig.Load(Path.Combine(Dir, "config.json"));
        return (ErgoLayerBytes.Read(Dir, config), ErgoAdmission.For(config, 64));
    }

    [Fact]
    public void ADeviceThatCannotHoldItsShare_IsRefusedByName_AndRoomyOnesAreNot()
    {
        (ErgoLayerBytes bytes, ErgoAdmission admission) = Tiny();
        long total = bytes.DeviceBytes;

        SplitPlan tight = TextService.PlanErgoFit(["cuda:0", "cuda:1"], [total / 4, total / 4], bytes, admission, null, cpu: false);
        SplitPlan roomy = TextService.PlanErgoFit(["cuda:0", "cuda:1"], [TextService.ErgoStageReserveBytes + total, TextService.ErgoStageReserveBytes + total], bytes, admission, null, cpu: false);

        Assert.False(tight.Feasible);
        Assert.Contains("cuda:", tight.Reason, StringComparison.Ordinal);
        Assert.True(roomy.Feasible, roomy.Reason);
    }

    [Fact]
    public void ExplicitRatios_AreFitCheckedToo()
    {
        (ErgoLayerBytes bytes, ErgoAdmission admission) = Tiny();
        long reserve = TextService.ErgoStageReserveBytes;

        // cuda:0 can hold about a third of the weights but the ratios ask for nine tenths of them there.
        SplitPlan plan = TextService.PlanErgoFit(["cuda:0", "cuda:1"], [reserve + bytes.DeviceBytes / 3, reserve + bytes.DeviceBytes * 2], bytes, admission, [9f, 1f], cpu: false);

        Assert.False(plan.Feasible);
        Assert.Contains("cuda:0", plan.Reason, StringComparison.Ordinal);
    }

    [Fact]
    public void OnTheCpu_TheEmbeddingCountsWithTheHead_AndNoReserveIsKept()
    {
        (ErgoLayerBytes bytes, ErgoAdmission admission) = Tiny();

        SplitPlan plan = TextService.PlanErgoFit(["cpu"], [bytes.Layers.Sum() + bytes.HeadBytes + bytes.HostBytes + admission.KvBytesPerLayerAtMaxContext * bytes.Layers.Count], bytes, admission, null, cpu: true);
        SplitPlan short_ = TextService.PlanErgoFit(["cpu"], [bytes.Layers.Sum() + bytes.HeadBytes + admission.KvBytesPerLayerAtMaxContext * bytes.Layers.Count], bytes, admission, null, cpu: true);

        Assert.True(plan.Feasible, plan.Reason);
        Assert.False(short_.Feasible);
    }
}
