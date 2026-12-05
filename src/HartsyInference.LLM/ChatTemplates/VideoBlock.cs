namespace HartsyInference.LLM.ChatTemplates;

/// <summary>A video part of a chat message. No Qwen4 path builds video: the Qwen4 encoder refuses it by name.</summary>
public sealed record VideoBlock(int VideoIndex) : ContentBlock;
