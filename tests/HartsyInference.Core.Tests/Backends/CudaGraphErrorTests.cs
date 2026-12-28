using HartsyInference.Core.Backends;
using HartsyInference.Cuda;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class CudaGraphErrorTests
{
    [Theory]
    [InlineData(900, true)]
    [InlineData(901, true)]
    [InlineData(905, true)]
    [InlineData(906, true)]
    [InlineData(2, false)]   // Out of memory.
    [InlineData(700, false)] // Illegal address.
    [InlineData(719, false)] // Launch failure.
    [InlineData(903, false)] // Unmatched capture.
    [InlineData(908, false)] // Wrong thread.
    public void OnlyRecoverableCaptureErrorsPermitEagerRetry(int code, bool expected)
    {
        IGraphCaptureError error = new CudaException(code, "synthetic driver error");
        Assert.Equal(expected, error.CanRetryEagerly);
    }
}
