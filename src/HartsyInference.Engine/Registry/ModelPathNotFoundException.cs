namespace HartsyInference.Engine.Registry;

/// <summary>An explicit model path (the CLI's <c>--model-path</c>, the API's <c>modelPath</c>) that names no file or folder. The caller's mistake, so the
/// API answers 400.</summary>
public sealed class ModelPathNotFoundException(string path)
    : FileNotFoundException($"The model path '{path}' does not exist. Correct it, or leave it out to use the catalog's file.", path);
