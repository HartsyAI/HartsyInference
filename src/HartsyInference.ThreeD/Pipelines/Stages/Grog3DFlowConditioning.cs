using HartsyInference.Core.Backends;
using HartsyInference.Core.Tensors;
using HartsyInference.ThreeD.Models.Grog3D;
using HartsyInference.ThreeD.Models.TrellisV2;

namespace HartsyInference.ThreeD.Pipelines.Stages;

/// <summary>The scene-dependent inputs of one Grog3D flow, computed once before sampling: the packed view context, the null context of classifier-free guidance, and the point adapters'
/// residuals. None depends on the step or the noise (the null branch has the same camera tokens and points), so a sampler's two calls per step share them. The residuals follow
/// the tokens of the flow: every cell of a dense flow's lattice, or the occupied cells of a sparse one in the order of its coordinates.</summary>
internal sealed class Grog3DFlowConditioning : IDisposable
{
    private Grog3DFlowConditioning(Tensor context, Tensor nullContext, List<Tensor> residuals)
    {
        Context = context;
        NullContext = nullContext;
        Residuals = residuals;
    }

    /// <summary><c>[1, views * tokens, CondChannels]</c>: the views' tokens with their camera offsets.</summary>
    public Tensor Context { get; }

    /// <summary>The same shape for the unconditional branch: zero tokens, which get no camera offset.</summary>
    public Tensor NullContext { get; }

    /// <summary>One <c>[1, N, ModelChannels]</c> residual per point adapter.</summary>
    public IReadOnlyList<Tensor> Residuals { get; }

    /// <param name="coords">The flow's cells as <c>[N * 4]</c> batch, x, y, z for a sparse flow; null for a dense one.</param>
    public static Grog3DFlowConditioning Create(
        IBackend backend, Trellis2FlowWeights weights, Grog3DSceneInput scene, Grog3DPackedPoints points, int[]? coords, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(scene);
        return Create(backend, weights, scene.Tokens, scene.CameraTokens, points, coords, cancellationToken);
    }

    /// <summary>As above for views' <paramref name="tokens"/> and <paramref name="cameraTokens"/> given directly: the texture flow reads its own (square) DINOv3 tokens and points packed
    /// over the mesh's cube, not the scene's.</summary>
    public static Grog3DFlowConditioning Create(
        IBackend backend, Trellis2FlowWeights weights, Tensor tokens, Tensor cameraTokens, Grog3DPackedPoints points, int[]? coords, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(backend);
        ArgumentNullException.ThrowIfNull(weights);
        ArgumentNullException.ThrowIfNull(tokens);
        ArgumentNullException.ThrowIfNull(cameraTokens);
        ArgumentNullException.ThrowIfNull(points);
        int resolution = weights.Config.Resolution;
        Trellis2ViewContext view = new(weights);
        Trellis2PointPerceiver perceiver = new(weights, resolution);
        Tensor[] preloaded = [.. view.EnumerateWeights(), .. perceiver.EnumerateWeights()];
        backend.PreloadWeights(preloaded);
        Tensor? context = null, nullContext = null;
        List<Tensor> residuals = [];
        try
        {
            context = view.Pack(backend, tokens, cameraTokens);
            using (Tensor zeros = new(tokens.Shape, DType.F32))
            {
                zeros.AsSpan<float>().Clear();
                nullContext = view.Pack(backend, zeros, cameraTokens);
            }

            using Tensor cells = perceiver.Encode(backend, points.Features, points.Lengths, cancellationToken);
            // the dense flow's tokens are the cells in x-major order, as the Perceiver emits them; a sparse flow reads the rows of its occupied cells
            using Tensor? gathered = coords is null ? null : Gather(backend, cells, coords, resolution);
            Tensor state = gathered ?? cells;
            int adapters = weights.Config.PointConditioning!.ResidualBlocks;
            for (int i = 0; i < adapters; i++)
            {
                residuals.Add(perceiver.Residual(backend, state, i));
            }

            return new Grog3DFlowConditioning(context, nullContext, residuals);
        }
        catch
        {
            context?.Dispose();
            nullContext?.Dispose();
            foreach (Tensor r in residuals)
            {
                r.Dispose();
            }

            throw;
        }
        finally
        {
            backend.Sync();
            backend.FreeWeights(preloaded);
        }
    }

    private static Tensor Gather(IBackend backend, Tensor cells, int[] coords, int resolution)
    {
        int n = coords.Length / 4;
        int[] rows = new int[n];
        for (int i = 0; i < n; i++)
        {
            int x = coords[i * 4 + 1], y = coords[i * 4 + 2], z = coords[i * 4 + 3];
            if ((uint)x >= (uint)resolution || (uint)y >= (uint)resolution || (uint)z >= (uint)resolution)
            {
                throw new ArgumentException($"Cell {i} ({x}, {y}, {z}) lies outside the {resolution}³ lattice.", nameof(coords));
            }

            rows[i] = (x * resolution + y) * resolution + z;
        }

        Tensor state = new(new TensorShape(n, cells.Shape[1]), DType.F32);
        try
        {
            backend.GatherRows(state, cells, rows);
            return state;
        }
        catch
        {
            state.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        Context.Dispose();
        NullContext.Dispose();
        foreach (Tensor r in Residuals)
        {
            r.Dispose();
        }
    }
}
