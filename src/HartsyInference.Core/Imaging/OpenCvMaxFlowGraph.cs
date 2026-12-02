// Transcribed and modified from OpenCV 4.10.0 (Apache-2.0 and the Intel licence header); see NOTICE in this folder.
namespace HartsyInference.Core.Imaging;

/// <summary>OpenCV's <c>GCGraph&lt;double&gt;</c> (<c>imgproc/detail/gcgraph.hpp</c> @ 4.10.0): the Boykov-Kolmogorov max-flow
/// GrabCut cuts with. Transcribed with the same edge layout, queue and orphan order, because a minimum cut is not unique and
/// which side a tied or unreached vertex ends on comes from this exact search. Vertices are added in order; a vertex is on the
/// source side after <see cref="MaxFlow"/> when its tree label is 0, which includes vertices no search reached.</summary>
public sealed class OpenCvMaxFlowGraph
{
    private const int Terminal = -1;
    private const int Orphan = -2;
    private const int None = -1;

    private int _vertexCount, _edgeCount;
    private int[] _next = [], _parent = [], _first = [], _ts = [], _dist = [];
    private double[] _vertexWeight = [];
    private byte[] _tree = [];
    private int[] _edgeDst = [], _edgeNext = [];
    private double[] _edgeWeight = [];
    private int[] _orphans = [];

    /// <summary>The flow the terminal weights already carry plus what <see cref="MaxFlow"/> pushed.</summary>
    public double Flow { get; private set; }

    /// <summary>Empties the graph and reserves room for <paramref name="vertices"/> and <paramref name="edgePairs"/> edges each way.</summary>
    public void Reset(int vertices, int edgePairs)
    {
        if (_parent.Length < vertices)
        {
            _next = new int[vertices + 1];
            _parent = new int[vertices];
            _first = new int[vertices];
            _ts = new int[vertices];
            _dist = new int[vertices];
            _vertexWeight = new double[vertices];
            _tree = new byte[vertices];
            _orphans = new int[vertices];
        }
        int edges = 2 * edgePairs + 2;
        if (_edgeDst.Length < edges)
        {
            _edgeDst = new int[edges];
            _edgeNext = new int[edges];
            _edgeWeight = new double[edges];
        }
        _vertexCount = 0;
        _edgeCount = 0;
        Flow = 0;
    }

    /// <summary>Adds a vertex with no edges and zero terminal weight; returns its index.</summary>
    public int AddVertex()
    {
        if (_vertexCount == _parent.Length)
            throw new InvalidOperationException("The graph holds the vertices it was reset for.");
        int v = _vertexCount++;
        _parent[v] = 0;
        _first[v] = 0;
        _ts[v] = 0;
        _dist[v] = 0;
        _vertexWeight[v] = 0;
        _tree[v] = 0;
        return v;
    }

    /// <summary>An edge <paramref name="i"/> to <paramref name="j"/> of capacity <paramref name="weight"/> and its reverse of
    /// <paramref name="reverseWeight"/>.</summary>
    public void AddEdges(int i, int j, double weight, double reverseWeight)
    {
        if ((uint)i >= (uint)_vertexCount || (uint)j >= (uint)_vertexCount || i == j || !(weight >= 0) || !(reverseWeight >= 0))
            throw new ArgumentException($"Bad edge {i} -> {j} ({weight}, {reverseWeight}).");
        if (_edgeCount == 0)
            _edgeCount = 2;
        if (_edgeCount + 2 > _edgeDst.Length)
            throw new InvalidOperationException("The graph holds the edges it was reset for.");
        int e = _edgeCount;
        _edgeDst[e] = j;
        _edgeNext[e] = _first[i];
        _edgeWeight[e] = weight;
        _first[i] = e;
        _edgeDst[e + 1] = i;
        _edgeNext[e + 1] = _first[j];
        _edgeWeight[e + 1] = reverseWeight;
        _first[j] = e + 1;
        _edgeCount += 2;
    }

    /// <summary>Adds source and sink capacities to vertex <paramref name="i"/>.</summary>
    public void AddTermWeights(int i, double sourceWeight, double sinkWeight)
    {
        if ((uint)i >= (uint)_vertexCount)
            throw new ArgumentOutOfRangeException(nameof(i));
        double dw = _vertexWeight[i];
        if (dw > 0)
            sourceWeight += dw;
        else
            sinkWeight -= dw;
        Flow += sourceWeight < sinkWeight ? sourceWeight : sinkWeight;
        _vertexWeight[i] = sourceWeight - sinkWeight;
    }

    /// <summary>Whether vertex <paramref name="i"/> ended on the source side.</summary>
    public bool InSourceSegment(int i) => _tree[i] == 0;

    /// <summary>Runs the max-flow. False where OpenCV's <c>CV_Assert</c> would throw (a non-positive bottleneck, which only
    /// non-finite capacities produce), and the cut is then not meaningful.</summary>
    public bool MaxFlow()
    {
        if (_vertexCount == 0 || _edgeCount == 0)
            return false;
        int nil = _vertexCount;
        int[] next = _next, parent = _parent, firstEdge = _first, ts = _ts, dist = _dist, edgeDst = _edgeDst, edgeNext = _edgeNext;
        double[] vertexWeight = _vertexWeight, edgeWeight = _edgeWeight;
        byte[] tree = _tree;
        int[] orphans = _orphans;
        int orphanCount = 0;
        int last = nil;
        next[nil] = nil;
        for (int i = 0; i < _vertexCount; i++)
        {
            next[i] = None;
            ts[i] = 0;
            if (vertexWeight[i] != 0)
            {
                next[last] = i;
                last = i;
                dist[i] = 1;
                parent[i] = Terminal;
                tree[i] = vertexWeight[i] < 0 ? (byte)1 : (byte)0;
            }
            else
            {
                parent[i] = 0;
            }
        }
        int first = next[nil];
        next[last] = nil;
        next[nil] = None;
        int currentTs = 0;
        for (;;)
        {
            int e0 = -1, ei;
            int v;
            byte vt;
            while (first != nil)
            {
                v = first;
                if (parent[v] != 0)
                {
                    vt = tree[v];
                    for (ei = firstEdge[v]; ei != 0; ei = edgeNext[ei])
                    {
                        if (edgeWeight[ei ^ vt] == 0)
                            continue;
                        int u = edgeDst[ei];
                        if (parent[u] == 0)
                        {
                            tree[u] = vt;
                            parent[u] = ei ^ 1;
                            ts[u] = ts[v];
                            dist[u] = dist[v] + 1;
                            if (next[u] == None)
                            {
                                next[u] = nil;
                                next[last] = u;
                                last = u;
                            }
                            continue;
                        }
                        if (tree[u] != vt)
                        {
                            e0 = ei ^ vt;
                            break;
                        }
                        if (dist[u] > dist[v] + 1 && ts[u] <= ts[v])
                        {
                            parent[u] = ei ^ 1;
                            ts[u] = ts[v];
                            dist[u] = dist[v] + 1;
                        }
                    }
                    if (e0 > 0)
                        break;
                }
                first = next[first];
                next[v] = None;
            }
            if (e0 <= 0)
                break;

            double minWeight = edgeWeight[e0];
            if (!(minWeight > 0))
                return false;
            for (int k = 1; k >= 0; k--)
            {
                for (v = edgeDst[e0 ^ k]; ; v = edgeDst[ei])
                {
                    if ((ei = parent[v]) < 0)
                        break;
                    double weight = edgeWeight[ei ^ k];
                    minWeight = minWeight > weight ? weight : minWeight;
                    if (!(minWeight > 0))
                        return false;
                }
                double terminal = Math.Abs(vertexWeight[v]);
                minWeight = minWeight > terminal ? terminal : minWeight;
                if (!(minWeight > 0))
                    return false;
            }

            edgeWeight[e0] -= minWeight;
            edgeWeight[e0 ^ 1] += minWeight;
            Flow += minWeight;
            for (int k = 1; k >= 0; k--)
            {
                for (v = edgeDst[e0 ^ k]; ; v = edgeDst[ei])
                {
                    if ((ei = parent[v]) < 0)
                        break;
                    edgeWeight[ei ^ (k ^ 1)] += minWeight;
                    if ((edgeWeight[ei ^ k] -= minWeight) == 0)
                    {
                        orphans[orphanCount++] = v;
                        parent[v] = Orphan;
                    }
                }
                vertexWeight[v] = vertexWeight[v] + minWeight * (1 - k * 2);
                if (vertexWeight[v] == 0)
                {
                    orphans[orphanCount++] = v;
                    parent[v] = Orphan;
                }
            }

            currentTs++;
            while (orphanCount > 0)
            {
                int v2 = orphans[--orphanCount];
                int minDist = int.MaxValue;
                e0 = 0;
                vt = tree[v2];
                for (ei = firstEdge[v2]; ei != 0; ei = edgeNext[ei])
                {
                    if (edgeWeight[ei ^ (vt ^ 1)] == 0)
                        continue;
                    int u = edgeDst[ei];
                    if (tree[u] != vt || parent[u] == 0)
                        continue;
                    int d;
                    for (d = 0; ;)
                    {
                        if (ts[u] == currentTs)
                        {
                            d += dist[u];
                            break;
                        }
                        int ej = parent[u];
                        d++;
                        if (ej < 0)
                        {
                            if (ej == Orphan)
                            {
                                d = int.MaxValue - 1;
                            }
                            else
                            {
                                ts[u] = currentTs;
                                dist[u] = 1;
                            }
                            break;
                        }
                        u = edgeDst[ej];
                    }
                    if (++d < int.MaxValue)
                    {
                        if (d < minDist)
                        {
                            minDist = d;
                            e0 = ei;
                        }
                        for (u = edgeDst[ei]; ts[u] != currentTs; u = edgeDst[parent[u]])
                        {
                            ts[u] = currentTs;
                            dist[u] = --d;
                        }
                    }
                }
                if ((parent[v2] = e0) > 0)
                {
                    ts[v2] = currentTs;
                    dist[v2] = minDist;
                    continue;
                }
                ts[v2] = 0;
                for (ei = firstEdge[v2]; ei != 0; ei = edgeNext[ei])
                {
                    int u = edgeDst[ei];
                    int ej = parent[u];
                    if (tree[u] != vt || ej == 0)
                        continue;
                    if (edgeWeight[ei ^ (vt ^ 1)] != 0 && next[u] == None)
                    {
                        next[u] = nil;
                        next[last] = u;
                        last = u;
                    }
                    if (ej > 0 && edgeDst[ej] == v2)
                    {
                        orphans[orphanCount++] = u;
                        parent[u] = Orphan;
                    }
                }
            }
        }
        return true;
    }
}
