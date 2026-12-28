namespace HartsyInference.Core.Tensors;

/// <summary>Test seam: watches owned tensors being created, getting their host buffer, and being disposed, so a test can fail an
/// allocation at any point of a forward and then check that every tensor created before it was disposed exactly once.</summary>
/// <remarks><para>Production never installs one. <see cref="Tensor.LifetimeProbe"/> stays null, and each hook site costs one static load
/// and a null test, with no managed allocation.</para>
/// <para>The hooks run on whatever thread creates, materialises or disposes a tensor, including other tests' threads, so an
/// implementation filters on its own thread before it touches its state. Install it in a <c>try</c>/<c>finally</c> that restores
/// null.</para></remarks>
internal abstract class TensorLifetimeProbe
{
    /// <summary>An owned tensor was constructed. Throwing here makes the constructor throw, as a failed allocation would, and the
    /// caller never receives the tensor.</summary>
    public abstract void OnCreated(Tensor tensor);

    /// <summary>An owned tensor is about to allocate its host buffer. On the CPU that happens inside the first op that writes the
    /// tensor, so throwing here fails that op.</summary>
    public abstract void OnMaterializing(Tensor tensor);

    /// <summary>An im2col workspace is live alongside the current tensors. The next image reuses the
    /// same budget. Report the instantaneous byte count without adding a tensor to the live set.</summary>
    public virtual void OnCpuScratch(long bytes) { }

    /// <summary><see cref="Tensor.Dispose"/> ran on <paramref name="tensor"/>, or <see cref="Tensor.IntoShape"/> handed its storage
    /// on. <paramref name="alreadyDisposed"/> is true when the tensor had been disposed before this call.</summary>
    public abstract void OnDisposed(Tensor tensor, bool alreadyDisposed);
}
