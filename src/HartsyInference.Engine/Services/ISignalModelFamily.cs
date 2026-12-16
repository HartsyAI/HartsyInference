using HartsyInference.Core.Backends;
using HartsyInference.Engine.Dispatch;
using HartsyInference.Engine.Requests;

namespace HartsyInference.Engine.Services;

/// <summary>A family of recording encoders that <see cref="SignalService"/> can load: what it accepts, where its checkpoint is, and how to build it.</summary>
internal interface ISignalModelFamily
{
    /// <summary>Refuses a device this family does not run, by name and with what it would take.</summary>
    /// <exception cref="NotSupportedException">The device is known but not built.</exception>
    /// <exception cref="ArgumentException">The name is not a device of the family.</exception>
    void RequireDevice(string device);

    /// <summary>The checkpoint file <paramref name="spec"/> names.</summary>
    string ResolveCheckpoint(ModelSpec spec);

    /// <summary>Loads the encoder from <paramref name="checkpointFile"/>; its weights stay resident on <paramref name="backend"/> until it is disposed.</summary>
    ISignalModel Load(string checkpointFile, IBackend backend);
}
