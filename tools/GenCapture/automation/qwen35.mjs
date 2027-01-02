import {hash, positive, requireValue} from './validation.mjs';

export const qwen35Model = '10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1';
export const question = 'What is the capital of France? Reply with only the city name.';
const tableBytes = 248320 * 2560 * 4;

// Compare the actual sampled IDs, never a re-tokenization of the decoded string.
export function qwen35Capture(bytes, read, config, d, values) {
  requireValue(hash(read('input.txt')) === hash(question) && hash(read('settings.json')) === hash('{}')
    && config.settingsSha256 === hash('{}'), 'Qwen3.5 input and settings');
  const g = config.generation;
  requireValue(g.policy === 'qwen35-eager-q8' && g.placement === 'auto' && g.graphDecode === null
    && g.temperature === 0 && g.seed === 1 && g.maxTokens === 32 && g.enableThinking === false
    && g.teacherForce === false && positive(g.capBytes), 'Qwen3.5 generation settings');
  const {text, decoded, tokenIds, stop, promptTokens, completionTokens} = JSON.parse(bytes);
  requireValue(typeof text === 'string' && text === 'Paris' && decoded === text
    && stop === 'Stop' && positive(promptTokens) && positive(completionTokens) && completionTokens < g.maxTokens
    && Array.isArray(tokenIds) && tokenIds.length === completionTokens
    && tokenIds.every(id => Number.isSafeInteger(id) && id >= 0 && id < 248320), 'Qwen3.5 free reply');
  values.push(...tokenIds);
  d.count = completionTokens;
  d.promptTokens = promptTokens;
  d.capBytes = g.capBytes;
  const {revision, backend, architecture, fullBytes, constrainedFits, loadedBytes, eager, packedBytes} =
    JSON.parse(read('events.json'));
  d.route = {revision, backend, architecture, fullBytes, constrainedFits, loadedBytes, eager, packedBytes};
  return {generatedBytes: Buffer.byteLength(text), generatedSha256: hash(text), outputSha256: hash(JSON.stringify(values))};
}

export function qwen35Identity(arm, candidate) {
  const d = arm.direct, r = d.route;
  requireValue(arm.modelSha256 === qwen35Model && arm.inputsSha256 === hash(question) && arm.settingsSha256 === hash('{}')
    && arm.backendKind === 'cuda' && /^cuda:\d+$/.test(arm.backend) && r.backend === arm.backend
    && r.revision === arm.commit && r.architecture === 'qwen35' && positive(d.promptTokens)
    && positive(d.count) && d.count < 32 && arm.generatedSha256 === hash('Paris') && arm.generatedBytes === 5
    && arm.generatedSha256 !== arm.outputSha256, 'Qwen3.5 build and device');
  // Both arms price the same capped request. Main generates at full budget after the refusal.
  requireValue(positive(r.fullBytes) && positive(r.loadedBytes) && positive(d.capBytes) && r.fullBytes > d.capBytes
    && r.constrainedFits === candidate && r.eager === candidate && r.packedBytes === (candidate ? tableBytes : 0)
    && (candidate ? r.loadedBytes <= d.capBytes : r.loadedBytes === r.fullBytes), 'Qwen3.5 constrained placement');
  return [d.promptTokens, d.capBytes, r.fullBytes];
}
