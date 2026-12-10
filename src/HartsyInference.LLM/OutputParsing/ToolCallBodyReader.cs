namespace HartsyInference.LLM.OutputParsing;

/// <summary>Reads one tool call's body, the text between its open and close markers, into the function name and its arguments as JSON object text.
/// Returns false with <paramref name="error"/> naming what is wrong when the body is not a call in the model's format.</summary>
public delegate bool ToolCallBodyReader(string body, out string name, out string arguments, out string error);
