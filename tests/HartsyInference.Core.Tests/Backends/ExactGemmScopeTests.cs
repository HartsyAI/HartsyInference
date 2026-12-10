using System.Reflection;
using HartsyInference.Core.Backends;
using Xunit;

namespace HartsyInference.Core.Tests.Backends;

public sealed class ExactGemmScopeTests
{
    [Fact]
    public void Scope_TurnsHighPrecisionOn_AndRestoresOff()
    {
        IBackend backend = Fake(false);
        using (new ExactGemmScope(backend))
            Assert.True(backend.HighPrecisionGemm);
        Assert.False(backend.HighPrecisionGemm);
    }

    [Fact]
    public void Scope_RestoresAnExplicitOnSetting()
    {
        IBackend backend = Fake(true);
        using (new ExactGemmScope(backend))
            Assert.True(backend.HighPrecisionGemm);
        Assert.True(backend.HighPrecisionGemm);
    }

    [Fact]
    public void NestedScope_ReassertsExact_WhenADirectWriterTurnedItOff()
    {
        IBackend backend = Fake(false);
        using (new ExactGemmScope(backend))
        {
            backend.HighPrecisionGemm = false;
            using (new ExactGemmScope(backend))
                Assert.True(backend.HighPrecisionGemm);
        }
        Assert.False(backend.HighPrecisionGemm);
    }

    /// <summary>A restoring setter that throws still closes the scope: the next scope saves the setting current when it opens.</summary>
    [Fact]
    public void ThrowingRestore_LeavesNoScopeOpen()
    {
        IBackend backend = Fake(false);
        ExactGemmScope scope = new(backend);
        ((SettingsProxy)(object)backend).ThrowOnWrite = true;
        Assert.Throws<InvalidOperationException>(scope.Dispose);
        ((SettingsProxy)(object)backend).ThrowOnWrite = false;

        backend.HighPrecisionGemm = false;
        using (new ExactGemmScope(backend))
            Assert.True(backend.HighPrecisionGemm);
        Assert.False(backend.HighPrecisionGemm);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Scope_RestoresWhenTheBodyThrows(bool original)
    {
        IBackend backend = Fake(original);
        void Forward()
        {
            using ExactGemmScope exact = new(backend);
            throw new InvalidOperationException("forward failed");
        }

        Assert.Throws<InvalidOperationException>(Forward);
        Assert.Equal(original, backend.HighPrecisionGemm);
        using (new ExactGemmScope(backend))
            Assert.True(backend.HighPrecisionGemm);
        Assert.Equal(original, backend.HighPrecisionGemm);
    }

    [Fact]
    public void Scope_NestedScopesRestoreInOrder()
    {
        IBackend backend = Fake(false);
        using (new ExactGemmScope(backend))
        {
            using (new ExactGemmScope(backend))
                Assert.True(backend.HighPrecisionGemm);
            Assert.True(backend.HighPrecisionGemm);
        }

        Assert.False(backend.HighPrecisionGemm);
    }

    /// <summary>Two scopes that overlap without nesting: exact GEMMs stay on until the last one closes, which restores the original.</summary>
    [Theory]
    [InlineData(false, true)]
    [InlineData(false, false)]
    [InlineData(true, true)]
    [InlineData(true, false)]
    public void OverlappingScopes_RestoreTheOriginal_InEitherDisposeOrder(bool original, bool firstOpenedClosesFirst)
    {
        IBackend backend = Fake(original);
        ExactGemmScope first = new(backend);
        ExactGemmScope second = new(backend);
        Assert.True(backend.HighPrecisionGemm);

        (firstOpenedClosesFirst ? first : second).Dispose();
        Assert.True(backend.HighPrecisionGemm);

        (firstOpenedClosesFirst ? second : first).Dispose();
        Assert.Equal(original, backend.HighPrecisionGemm);
    }

    /// <summary>A setting written while no scope is open is the one the next scope restores.</summary>
    [Fact]
    public void Scope_SavesTheSettingCurrentWhenItOpens()
    {
        IBackend backend = Fake(false);
        using (new ExactGemmScope(backend)) { }
        backend.HighPrecisionGemm = true;
        using (new ExactGemmScope(backend)) { }
        Assert.True(backend.HighPrecisionGemm);
    }

    [Fact]
    public void DisposingTwice_DoesNotCloseAnotherScope()
    {
        IBackend backend = Fake(false);
        ExactGemmScope outer = new(backend);
        ExactGemmScope inner = new(backend);
        ExactGemmScope copy = inner;
        inner.Dispose();
        inner.Dispose();
        copy.Dispose();
        Assert.True(backend.HighPrecisionGemm);
        outer.Dispose();
        Assert.False(backend.HighPrecisionGemm);
    }

    [Fact]
    public void BoxedScope_DisposesLikeTheStruct()
    {
        IBackend backend = Fake(false);
        IDisposable boxed = new ExactGemmScope(backend);
        Assert.True(backend.HighPrecisionGemm);
        boxed.Dispose();
        boxed.Dispose();
        Assert.False(backend.HighPrecisionGemm);
    }

    [Fact]
    public void InexactAndDefaultScopes_NeverTouchTheSetting()
    {
        IBackend backend = Fake(false);
        using (new ExactGemmScope(backend, exact: false))
            Assert.False(backend.HighPrecisionGemm);
        default(ExactGemmScope).Dispose();
        Assert.Equal(0, Writes(backend));

        // An inexact scope inside an exact one neither ends nor restores it.
        using (new ExactGemmScope(backend))
        {
            using (new ExactGemmScope(backend, exact: false))
                Assert.True(backend.HighPrecisionGemm);
            Assert.True(backend.HighPrecisionGemm);
        }
        Assert.False(backend.HighPrecisionGemm);
    }

    [Fact]
    public void ScopesOnDifferentBackends_AreIndependent()
    {
        IBackend a = Fake(false);
        IBackend b = Fake(false);
        ExactGemmScope onA = new(a);
        ExactGemmScope onB = new(b);
        onA.Dispose();
        Assert.False(a.HighPrecisionGemm);
        Assert.True(b.HighPrecisionGemm);
        onB.Dispose();
        Assert.False(b.HighPrecisionGemm);
    }

    [Fact]
    public void ANullBackend_Throws()
    {
        Assert.Throws<ArgumentNullException>(() => new ExactGemmScope(null!));
        Assert.Throws<ArgumentNullException>(() => new ExactGemmScope(null!, exact: false));
    }

    /// <summary>Many threads open and close overlapping scopes on one backend, some nested, some throwing. Every scope must see exact GEMMs while it is
    /// open, and the backend must end with its original setting.</summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ConcurrentScopes_EndWithTheOriginalSetting(bool original)
    {
        const int Threads = 8;
        const int Iterations = 2000;
        IBackend backend = Fake(original);
        using Barrier start = new(Threads);
        int notExact = 0;

        void Worker(int id)
        {
            start.SignalAndWait();
            for (int i = 0; i < Iterations; i++)
            {
                try
                {
                    using ExactGemmScope outer = new(backend);
                    if (!backend.HighPrecisionGemm) Interlocked.Increment(ref notExact);
                    if ((i + id) % 3 == 0)
                    {
                        using ExactGemmScope inner = new(backend);
                        Thread.Yield();
                        if (!backend.HighPrecisionGemm) Interlocked.Increment(ref notExact);
                    }
                    if ((i + id) % 7 == 0) throw new InvalidOperationException("forward failed");
                    Thread.SpinWait(20);
                    if (!backend.HighPrecisionGemm) Interlocked.Increment(ref notExact);
                }
                catch (InvalidOperationException)
                {
                }
            }
        }

        Thread[] threads = new Thread[Threads];
        for (int t = 0; t < Threads; t++)
        {
            int id = t;
            threads[t] = new Thread(() => Worker(id)) { IsBackground = true };
            threads[t].Start();
        }
        foreach (Thread thread in threads) Assert.True(thread.Join(TimeSpan.FromSeconds(60)), "a worker did not finish within 60 s");

        Assert.Equal(0, notExact);
        Assert.Equal(original, backend.HighPrecisionGemm);
        using (new ExactGemmScope(backend))
            Assert.True(backend.HighPrecisionGemm);
        Assert.Equal(original, backend.HighPrecisionGemm);
    }

    private static IBackend Fake(bool highPrecision)
    {
        IBackend backend = DispatchProxy.Create<IBackend, SettingsProxy>();
        ((SettingsProxy)(object)backend).HighPrecision = highPrecision;
        return backend;
    }

    private static int Writes(IBackend backend) => ((SettingsProxy)(object)backend).Writes;

    /// <summary>Implements only the <see cref="IBackend.HighPrecisionGemm"/> property; any other member is a test bug.</summary>
    public class SettingsProxy : DispatchProxy
    {
        private volatile bool _highPrecision;
        private int _writes;

        public bool HighPrecision { get => _highPrecision; set => _highPrecision = value; }

        public int Writes => Volatile.Read(ref _writes);

        public bool ThrowOnWrite { get; set; }

        protected override object? Invoke(MethodInfo? targetMethod, object?[]? args)
        {
            switch (targetMethod?.Name)
            {
                case "get_HighPrecisionGemm":
                    return _highPrecision;
                case "set_HighPrecisionGemm":
                    if (ThrowOnWrite) throw new InvalidOperationException("setter failed");
                    Interlocked.Increment(ref _writes);
                    _highPrecision = (bool)args![0]!;
                    return null;
                default:
                    throw new NotSupportedException(targetMethod?.Name);
            }
        }
    }
}
