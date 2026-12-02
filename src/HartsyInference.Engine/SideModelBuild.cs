namespace HartsyInference.Engine;

/// <summary>One build of a side model that has several (<see cref="SideModelChoice"/>): the files, and the setting value that names it.</summary>
/// <param name="Value">The value of the choice's setting that names this build, matched ignoring case.</param>
/// <param name="Set">The build's files.</param>
public sealed record SideModelBuild(string Value, SideModelSet Set);
