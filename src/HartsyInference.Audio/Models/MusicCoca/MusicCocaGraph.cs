using HartsyInference.Core.Tensors;
using HartsyInference.ModelAssets.Tflite;

namespace HartsyInference.Audio.Models.MusicCoca;

/// <summary>Reads one MusicCoCa <c>.tflite</c> graph's constants by graph position. The JAX export names constants by
/// op path, not by parameter, so a weight is the constant input <c>slot</c> of operator <c>op</c>; the structure
/// fingerprint pins that layout, so a re-exported file fails at load instead of mapping the wrong weights.</summary>
internal sealed class MusicCocaGraph : IDisposable
{
    private readonly TfliteModel _model;
    private readonly List<Tensor> _views = [];

    public MusicCocaGraph(string path, string expectedFingerprint)
    {
        _model = TfliteModel.Open(path);
        try
        {
            string fingerprint = _model.ComputeStructureFingerprint();
            if (!string.Equals(fingerprint, expectedFingerprint, StringComparison.Ordinal))
            {
                throw new InvalidDataException($"'{path}' has graph fingerprint {fingerprint}, not the "
                    + $"{expectedFingerprint} of the google/magenta-realtime-3 export this loader maps; its weights "
                    + "would be read from the wrong ops.");
            }
        }
        catch
        {
            _model.Dispose();
            throw;
        }
    }

    public TfliteModel Model => _model;

    /// <summary>Operators of <paramref name="subgraph"/> with code <paramref name="code"/>, in execution
    /// order.</summary>
    public List<TfliteOperator> OperatorsOf(TfliteBuiltinOperator code, int subgraph = 0) =>
        [.. _model.Subgraphs[subgraph].Operators.Where(o => o.BuiltinCode == code)];

    /// <summary>The constant at input <paramref name="slot"/> of <paramref name="op"/> as a borrowed F32 view of
    /// <paramref name="shape"/>.</summary>
    public Tensor Constant(TfliteOperator op, int slot, params long[] shape) => Constant(0, op, slot, shape);

    /// <summary>As <see cref="Constant(TfliteOperator, int, long[])"/> for an operator of another subgraph.</summary>
    public Tensor Constant(int subgraph, TfliteOperator op, int slot, params long[] shape)
    {
        TfliteTensor tensor = ConstantTensor(op, slot, subgraph);
        if (tensor.Type != TfliteTensorType.Float32)
        {
            throw new InvalidDataException($"Constant {tensor} of op {op} is {tensor.Type}, not FLOAT32.");
        }
        Tensor view = _model.GetConstantTensor(tensor);
        TensorShape wanted = new(shape);
        if (view.Shape.Equals(wanted))
        {
            _views.Add(view);
            return view;
        }
        Tensor reshaped = view.Reshape(wanted);
        _views.Add(view);
        _views.Add(reshaped);
        return reshaped;
    }

    /// <summary>Borrowed views of each leading-axis entry of <paramref name="stacked"/> (a WHILE body's
    /// <c>[layers, ...]</c> constant), built once and disposed with the graph so a layer's weight is the same tensor on
    /// every call.</summary>
    public Tensor[] Unstack(Tensor stacked)
    {
        int count = checked((int)stacked.Shape[0]);
        long[] dims = new long[stacked.Shape.Rank - 1];
        for (int d = 1; d < stacked.Shape.Rank; d++)
        {
            dims[d - 1] = stacked.Shape[d];
        }
        Tensor[] layers = new Tensor[count];
        for (int i = 0; i < count; i++)
        {
            Tensor row = stacked.SliceRows(i, 1);
            _views.Add(row);
            layers[i] = row.Reshape(new TensorShape(dims));
            _views.Add(layers[i]);
        }
        return layers;
    }

    /// <summary>The constant at input <paramref name="slot"/> of <paramref name="op"/> read as host values.</summary>
    public ReadOnlySpan<T> Values<T>(TfliteOperator op, int slot, int subgraph = 0) where T : unmanaged =>
        _model.GetConstant<T>(ConstantTensor(op, slot, subgraph));

    public void Dispose()
    {
        foreach (Tensor view in _views)
        {
            view.Dispose();
        }
        _views.Clear();
        _model.Dispose();
    }

    private TfliteTensor ConstantTensor(TfliteOperator op, int slot, int subgraph)
    {
        TfliteTensor tensor = _model.Subgraphs[subgraph].Tensors[op.Inputs[slot]];
        if (!_model.HasConstantData(tensor))
        {
            throw new InvalidDataException($"Input {slot} of op {op} is not a constant.");
        }
        return tensor;
    }
}
