// One CPU Nano workload. Each revision must generate all five greedy IDs independently.
// Each revision has a different required execution path. Timings do not enter the repeatability key.
import {hash, positive, requireValue} from './validation.mjs';

const model = 'c8683430934445e41983ceca13ed79dc3cf7a6609dee539b9b6fb51bdaf517ea';
const settings = hash('{}');
const prompt = '[1,21424]';
const ids = [1266, 48075, 1376, 9757, 2615];
const text = '\n\nReady to continue your';
const output = JSON.stringify({tokenIds: ids, text});
const generation = {
  policy: 'mistral5-mtp', threads: 2, greedy: true, temperature: 0, seed: null, maxTokens: 5, capacity: 6, maxChunk: 4,
  projection: 'widened', ramBytes: 21474836480, draftReserveBytes: 3221225472, snapshotBudgetBytes: 126615552,
  paramsSha256: '71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297',
  tokenizerSha256: '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c',
};

// GreedyRound commits the pending token and any accepted proposals. Its final prediction stays pending.
// The shifted draft cursor trails the target by one after priming and after every successful round.
function route(revision, candidate) {
  return {revision, mode: candidate ? 'mtp' : 'eager', targetNeedBytes: 17117295240,
    prefilled: 2, draftPrimed: candidate ? 1 : null, firstToken: ids[0],
    emittedPerRound: candidate ? [1, 2, 1] : [1, 1, 1, 1],
    targetLengths: candidate ? [3, 5, 6] : [3, 4, 5, 6], draftLengths: candidate ? [2, 4, 5] : null};
}

export function mtpCapture(bytes, read, d, values) {
  requireValue(read('prompt.json').equals(Buffer.from(prompt)) && hash(read('settings.json')) === settings,
    'Nano MTP prompt and empty settings');
  requireValue(bytes.equals(Buffer.from(output)), 'Nano MTP five generated IDs and decoded text');
  const {tokenIds, text: decoded} = JSON.parse(bytes);
  values.push(...tokenIds);
  d.count = tokenIds.length;
  const events = read('events.json');
  d.eventsSha256 = hash(events);
  d.events = JSON.parse(events);
  d.timing = JSON.parse(read('trace.log')).timing;
  return {generatedBytes: Buffer.byteLength(decoded), generatedSha256: hash(decoded), outputSha256: hash(JSON.stringify(values))};
}

// Reconstruct fixed records on trusted main too. The receipt cannot choose an alternate prompt, round
// schedule, settings or reference. Keep the raw process log and binary provenance for operator review.
export function mtpIdentity(arm, candidate) {
  const d = arm.direct;
  const cfg = {backend: 'cpu', device: arm.device, settingsSha256: settings, modelSha256: model,
    inputsSha256: hash(prompt), generation};
  requireValue(arm.backend === 'cpu' && arm.backendKind === 'cpu' && arm.settingsSha256 === settings
    && arm.modelSha256 === model && arm.inputsSha256 === cfg.inputsSha256 && arm.commandSettingsSha256 === hash(JSON.stringify(cfg)),
  'Nano MTP CPU inputs and configuration');
  requireValue(arm.generatedSha256 === hash(text) && arm.generatedBytes === Buffer.byteLength(text)
    && arm.outputSha256 === hash(JSON.stringify(ids)) && d.rawSha256 === hash(output) && d.count === ids.length,
  'Nano MTP exact output');
  const expected = route(arm.commit, candidate);
  requireValue(JSON.stringify(d.events) === JSON.stringify(expected) && d.eventsSha256 === hash(JSON.stringify(expected)),
    'Nano MTP execution path and committed cursors');

  const {hashUs, loadUs, prefillUs, primeUs, roundUs} = d.timing ?? {};
  const timing = {hashUs, loadUs, prefillUs, primeUs, roundUs};
  requireValue([hashUs, loadUs, prefillUs].every(positive) && (candidate ? positive(primeUs) : primeUs === 0)
    && Array.isArray(roundUs) && roundUs.length === expected.emittedPerRound.length && roundUs.every(positive)
    && JSON.stringify(timing) === JSON.stringify(d.timing), 'Nano MTP phase timings');
  const totalUs = roundUs.reduce((a, b) => a + b, hashUs + loadUs + prefillUs + primeUs);
  requireValue(positive(totalUs) && positive(arm.wallMs) && totalUs <= arm.wallMs * 1000 + 1000,
    'Nano MTP phases within process time');
  const trace = {revision: arm.commit, recordedUtc: arm.recordedUtc, runnerSha256: d.runnerSha256,
    binarySha256: d.binarySha256, commandSha256: arm.commandSha256, configSha256: arm.commandSettingsSha256,
    eventsSha256: d.eventsSha256, outputSha256: d.rawSha256, timing};
  requireValue(d.traceSha256 === hash(JSON.stringify(trace)), 'Nano MTP trace binding');
}
