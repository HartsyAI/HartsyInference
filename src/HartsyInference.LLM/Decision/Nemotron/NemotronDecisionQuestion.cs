using System.Text.Json;

namespace HartsyInference.LLM.Decision.Nemotron;

/// <summary>One validated question of a decision request: its options in template order and each option's description as written in the request.</summary>
/// <param name="Name">The question's key in <c>questions</c>.</param>
/// <param name="Type"><c>choice</c>, <c>noul</c> (boolean) or <c>score</c>.</param>
/// <param name="Instructions">The instruction as written (any JSON value).</param>
/// <param name="Options">Choice keys, score levels (<c>"0"</c>, <c>"1"</c>, ...) or <c>false</c>, <c>true</c>.</param>
/// <param name="Descriptions">One JSON value per option.</param>
internal sealed record NemotronDecisionQuestion(string Name, string Type, JsonElement Instructions, string[] Options, JsonElement[] Descriptions);
