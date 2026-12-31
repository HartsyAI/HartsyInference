import {digest, hash, label, matches, positive, requireValue} from './validation.mjs';

// The shared tokenizer can replay these two answers on main. Only the candidate has the decoder.
export const inklingModel = 'cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4';
export const inklingInputs = JSON.stringify({
  text: 'What is 19 plus 23? Answer with the number only.',
  vision: ['First: ', {png: 'blue.png', sha256: '1c768b7d11d0ee5d7d7ee0ffe413dbe0a247e0ee8e5174686aba418130902a83'},
    ' Second: ', {png: 'red.png', sha256: '62b26f129c17ebbe9328caef351dc0cfd827ec9eaaff7b5664d2c03a2a7339a6'},
    ' Name the two colors in order, first then second. Two words only.'],
});
export const inklingSettings = Object.freeze({
  architecture: 'inkling2_loop', seed: 1, temperature: 0, maxTokens: 128, enableThinking: false, loops: 3,
  speculativeDecode: false, projectorSha256: '233287272ec5ac39b4168677aba54a4c024f202410f5629fac1830e1059f8abb',
  referenceBuild: 'b13876', referenceBinarySha256: '7375e7a0643309b498410457ee76953c1f6689474738b4db0ae8422086ab1f86',
});
const prompt = [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 1775, 149884,
  220, 68028, 150196, 220, 68169, 30, 154710, 149899, 149876, 150107, 150130, 13, 200010];
const answers = JSON.stringify(['42', 'blue red']);
const colors = /^\s*(blue)(?:\s+|\s*[,;/-]\s*)(red)\.?\s*$/i;

function checkSettings(generation) {
  requireValue(generation && Object.keys(generation).length === Object.keys(inklingSettings).length + 2
    && Object.entries(inklingSettings).every(([name, expected]) => generation[name] === expected)
    && matches(generation.referenceSha256, digest) && matches(generation.referenceTraceSha256, digest)
    && generation.referenceSha256 !== generation.referenceTraceSha256, 'Inkling 2 settings and reference');
}

function checkReply(reply) {
  requireValue(reply && Object.keys(reply).length === 6 && JSON.stringify(reply.promptIds) === JSON.stringify(prompt),
    'Inkling 2 rendered prompt');
  const ids = reply.tokenIds;
  requireValue(Array.isArray(ids) && ids.length >= 4 && ids.length < inklingSettings.maxTokens
    && ids.every(id => Number.isSafeInteger(id) && id >= 0 && id < 200058 && id !== 200006)
    && ids[0] === 200001 && ids.includes(200004) && ids.at(-1) === 200010, 'Inkling 2 sampled IDs through end_message');
  const match = typeof reply.vision === 'string' && reply.vision.length <= 32 && colors.exec(reply.vision);
  requireValue(reply.text === '42' && match && reply.textStop === 'stop' && reply.visionStop === 'stop',
    'Inkling 2 arithmetic, image order and natural stops');
  return JSON.stringify([reply.text, match.slice(1).join(' ').toLowerCase()]);
}

function refusalKind(reason) {
  if (reason === null) return null;
  requireValue(label(reason) && /inkling2_loop|GGUF/i.test(reason)
    && /not supported|unsupported|NotSupportedException|unknown architecture|missing required key/i.test(reason),
    'Inkling 2 main architecture refusal');
  return 'unsupported';
}

// Read and validate the frozen llama.cpp evidence locally. Only digests and fixed observations go into the receipt.
export function inklingCapture(bytes, read, config, d, values) {
  const {generation} = config;
  checkSettings(generation);
  requireValue(read('inputs.json').equals(Buffer.from(inklingInputs)) && read('settings.json').equals(Buffer.from('{}')),
    'Inkling 2 inputs and isolated settings');
  for (const part of JSON.parse(inklingInputs).vision)
    if (part.png) requireValue(hash(read(part.png)) === part.sha256, 'Inkling 2 image ' + part.png);
  const reference = read('reference.json');
  requireValue(hash(reference) === generation.referenceSha256 && hash(read('reference.log')) === generation.referenceTraceSha256,
    'Inkling 2 llama.cpp artifacts');
  const expected = JSON.parse(reference);
  const actual = JSON.parse(bytes);
  checkReply(expected);
  const decoded = checkReply(actual);
  requireValue(JSON.stringify(actual.tokenIds) === JSON.stringify(expected.tokenIds), 'Inkling 2 llama.cpp completion IDs');

  const events = read('events.json');
  const record = JSON.parse(events);
  requireValue(record && Object.keys(record).length === 3, 'Inkling 2 generation events');
  const {mode, refusal, visionCompletionTokens} = record;
  requireValue(mode !== 'replay' || actual.vision === expected.vision, 'Inkling 2 reference replay');
  values.push(...actual.tokenIds);
  Object.assign(d, {generation, count: values.length, mode, refusal: refusalKind(refusal), eventsSha256: hash(events),
    visionCompletionTokens, textStop: actual.textStop, visionStop: actual.visionStop,
    promptSha256: hash(JSON.stringify(actual.promptIds)), visionSha256: hash(actual.vision)});
  return {generatedBytes: Buffer.byteLength(decoded), generatedSha256: hash(decoded), outputSha256: hash(JSON.stringify(values))};
}

export function inklingIdentity(arm, candidate, builds) {
  const d = arm.direct;
  checkSettings(d.generation);
  requireValue(/^cuda:\d+$/.test(arm.backend) && arm.modelSha256 === inklingModel && arm.inputsSha256 === hash(inklingInputs)
    && arm.settingsSha256 === hash('{}') && d.binarySha256 !== d.generation.referenceBinarySha256
    && d.traceSha256 !== d.generation.referenceTraceSha256, 'Inkling 2 CUDA build and input set');
  requireValue((candidate ? d.mode === 'generate' && d.refusal === null : d.mode === 'replay' && d.refusal === 'unsupported')
    && matches(d.eventsSha256, digest) && d.promptSha256 === hash(JSON.stringify(prompt))
    && d.count >= 4 && d.count < inklingSettings.maxTokens && d.textStop === 'stop' && d.visionStop === 'stop'
    && positive(d.visionCompletionTokens) && d.visionCompletionTokens < inklingSettings.maxTokens
    && matches(d.visionSha256, digest) && arm.generatedSha256 === hash(answers) && arm.generatedBytes === Buffer.byteLength(answers)
    && arm.outputSha256 !== arm.generatedSha256, 'Inkling 2 main replay or free candidate generation');

  // The image endpoint reports visible text only. Punctuation may differ across implementations,
  // but the original bytes and completion count must repeat on each revision.
  const key = candidate ? 'inkling-candidate' : 'inkling-baseline';
  const exact = JSON.stringify([d.rawSha256, d.visionSha256, d.visionCompletionTokens]);
  builds.set(key, builds.get(key) ?? exact);
  requireValue(builds.get(key) === exact, 'repeatable Inkling 2 raw answers and image count');
  return [d.generation.referenceSha256, d.generation.referenceTraceSha256];
}
