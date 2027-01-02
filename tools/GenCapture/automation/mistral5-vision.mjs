// One native Nano release and one independently specified RGB24 fixture. The generated image answer is
// deliberately different across arms. Only the invariant scored text turn goes into the cross-arm comparison.
import {digest, hash, matches, requireValue} from './validation.mjs';

const model = 'c8683430934445e41983ceca13ed79dc3cf7a6609dee539b9b6fb51bdaf517ea';
const pixels = Buffer.alloc(56 * 28 * 3);
for (let p = 0; p < 56 * 28; p++) pixels[p * 3 + (p % 56 < 28 ? 0 : 2)] = 255;
const input = hash(pixels);
const settings = hash('{}');
const refusal = 'Mistral 5 preview accepts text turns without images or tools.';
const answer = 'Left: red. Right: blue.';
const imageTokens = 76;
const control = ' Paris.';
const ids = [13125, 1046];

// Keep only the fixed observations in a receipt. In particular, do not forward arbitrary strings from a trace.
export function visionTurns(bytes, read, config, d, values) {
  const g = config.generation;
  requireValue(Object.keys(g).length === 14 && g.policy === 'mistral5-vision' && g.prompt === 'Left and right colors?'
    && JSON.stringify(g.promptIds) === '[1,2599,9056,1398,10188,1460]' && g.width === 56 && g.height === 28
    && g.threads === 2 && g.greedy === true && g.temperature === 0 && g.seed === 1 && g.effort === 50
    && g.textMaxTokens === 2 && g.maxTokens === 96 && g.ramGiB === 20 && g.reserveGiB === 2,
  'Nano text and image generation settings');
  requireValue(config.settingsSha256 === settings && hash(read('settings.json')) === settings, 'Nano settings file');
  requireValue(config.modelSha256 === model && config.inputsSha256 === input && pixels.equals(read('input.rgb')),
    'Nano checkpoint and red-left blue-right RGB24 input');
  const {text, image} = JSON.parse(bytes);
  requireValue(text?.Text === control && text.Stop === 'Length' && text.PromptTokens === g.promptIds.length
    && text.CachedPromptTokens === 0 && text.CompletionTokens === ids.length
    && Array.isArray(text.TokenScores) && text.TokenScores.length === ids.length
    && Object.keys(text).length === 6, 'Nano scored text control');
  text.TokenScores.forEach(({TokenId, TopTokenId, LogProb, TopLogProb}, i) => {
    requireValue(TokenId === ids[i] && TopTokenId === TokenId && Number.isFinite(LogProb)
      && LogProb < 0 && TopLogProb === LogProb, 'Nano greedy token and score');
    values.push(TokenId, TopTokenId, LogProb, TopLogProb);
  });
  d.count = ids.length;
  const events = read('events.json');
  d.eventsSha256 = hash(events);
  const {revision, sameEngine, initial, after, sameDecoder, unloaded} = JSON.parse(events);
  d.events = {revision, sameEngine, initial, after, sameDecoder, unloaded};
  if (image?.error === 'NotSupportedException') {
    requireValue(image.message === refusal && Object.keys(image).length === 2, 'exact text-only refusal');
    d.imageSha256 = hash(image.message);
    d.imageTokens = 0;
  } else {
    requireValue(image?.Text === answer && image.Stop === 'Stop' && image.PromptTokens === 23
      && image.CachedPromptTokens === 0 && image.CompletionTokens === imageTokens
      && Object.keys(image).length === 5, 'complete Nano color answer');
    d.imageSha256 = hash(image.Text);
    d.imageTokens = image.CompletionTokens;
  }
  return {generatedBytes: Buffer.byteLength(text.Text), generatedSha256: hash(text.Text), outputSha256: hash(JSON.stringify(values))};
}

export function visionIdentity(arm, candidate) {
  const d = arm.direct;
  const e = d.events;
  requireValue(arm.settingsSha256 === settings, 'Nano settings digest');
  requireValue(arm.backend === 'cpu' && arm.modelSha256 === model && arm.inputsSha256 === input
    && arm.generatedSha256 === hash(control) && arm.generatedBytes === Buffer.byteLength(control)
    && arm.outputSha256 !== arm.generatedSha256 && d.count === ids.length, 'Nano CPU scored control');
  requireValue(matches(d.eventsSha256, digest) && e?.revision === arm.commit && e.sameEngine === true
    && e.initial === 'widened' && e.sameDecoder === !candidate && e.after === (candidate ? 'mapped' : 'widened')
    && e.unloaded === true, 'Nano warm decoder transition and cleanup');
  requireValue(d.imageSha256 === hash(candidate ? answer : refusal)
    && d.imageTokens === (candidate ? imageTokens : 0), 'expected Nano image outcome');
}
