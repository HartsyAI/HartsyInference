// Direct generation only. Qwen4's SSM path does not serve scores or accept teacher forcing.
import {digest, hash, matches, positive, requireValue} from './validation.mjs';

const turns = ['cold', 'warm'];
const nonnegative = value => Number.isSafeInteger(value) && value >= 0;

// Only publish the fixed observations. A local trace may include paths, prompts or other private details.
function observations(events) {
  const pick = (source, keys) => Object.fromEntries(keys.map(key => [key, source[key]]));
  const data = pick(events, ['os', 'architecture', 'sameModel', 'sameOffload', 'samePrefix', 'naturalFits', 'previewFits',
    'previewHostBytes', 'claimBytes', 'previewTrims', 'unloaded', 'loadedAfter', 'pendingHost', 'pendingCommit', 'pendingCuda']);
  data.revision = events.revision.split('+').at(-1);
  for (const name of turns) {
    data[name] = pick(events[name], ['mode', 'devices', 'context', 'storageBacked', 'cpuExperts', 'hostExpertMissesOnly',
      'windowBytes', 'expertBudgetBytes', 'hostBudgetBytes', 'residentBytes', 'pinnedBytes', 'hostCopyCapBytes',
      'hostCopyBytes', 'cpuRows', 'gpuRows', 'streamedRows', 'd2hSyncs']);
  }
  data.trims = events.trims.map(trim => pick(trim, ['scannedBytes', 'exitedBytes', 'beforeBytes', 'afterBytes',
    'eligibleExperts', 'deferredBytes']));
  return data;
}

// Run locally on the two result events and the sampled IDs retained in the Qwen4 text state.
// Keep the replies and token arrays out of the review receipt.
export function mappedTurns(bytes, events, generation, d, values) {
  const replies = JSON.parse(bytes);
  const {context, maxTokens, expected, qwen4ExpertCacheMb} = generation;
  requireValue(generation.policy === d.policy && generation.architecture === 'qwen4exp'
    && generation.placement === 'auto' && generation.greedy === true && generation.temperature === 0
    && generation.enableThinking === false && generation.prefixReuse === true && Number.isSafeInteger(generation.seed)
    && nonnegative(qwen4ExpertCacheMb) && nonnegative(qwen4ExpertCacheMb * 2 ** 20)
    && positive(context) && positive(maxTokens) && expected?.cold !== expected?.warm, 'mapped generation settings');
  d.events = observations(JSON.parse(events));
  d.eventsSha256 = hash(events);
  d.context = context;
  d.maxTokens = maxTokens;
  d.cacheBytes = qwen4ExpertCacheMb * 2 ** 20;
  let generatedBytes = 0;
  const texts = [];
  for (const name of turns) {
    const {text, rawText, decoded, stop, tokenIds, promptTokens, cachedPromptTokens, completionTokens} = replies[name];
    requireValue(typeof text === 'string' && text.trim() && text.trim() === expected[name]
      && (rawText === null || typeof rawText === 'string' && rawText.trim() === expected[name])
      && typeof decoded === 'string' && decoded.trim() === expected[name], name + ' generated and decoded reply');
    requireValue(Array.isArray(tokenIds) && positive(completionTokens) && completionTokens === tokenIds.length
      && tokenIds.every(id => nonnegative(id) && id <= 0x7fffffff), name + ' generated token IDs');
    for (const id of tokenIds) values.push(id);
    generatedBytes += Buffer.byteLength(text);
    texts.push([text, rawText, decoded]);
    d[name] = {stop, promptTokens, cachedPromptTokens, completionTokens};
  }
  d.count = values.length;
  return {generatedBytes, generatedSha256: hash(JSON.stringify(texts)), outputSha256: hash(JSON.stringify(values))};
}

function route(arm, name) {
  const d = arm.direct;
  const r = d.events[name];
  const t = d[name];
  requireValue(t.stop === 'Stop' && positive(t.promptTokens) && positive(t.completionTokens)
    && t.completionTokens < d.maxTokens && t.promptTokens + d.maxTokens <= d.context
    && (name === 'cold' ? t.cachedPromptTokens === 0 : positive(t.cachedPromptTokens)
      && t.cachedPromptTokens < t.promptTokens && t.cachedPromptTokens <= d.cold.promptTokens + d.cold.completionTokens),
  name + ' natural stop, context or prefix reuse');
  requireValue(r.mode === 'Offload' && Array.isArray(r.devices) && r.devices.length === 1 && r.devices[0] === arm.backend
    && r.context === d.context && r.cpuExperts === true && r.storageBacked === true && r.hostExpertMissesOnly === true
    && positive(r.windowBytes) && r.hostBudgetBytes === 0 && r.hostCopyCapBytes === 0 && r.hostCopyBytes === 0
    && r.pinnedBytes === 0,
  name + ' mapped placement');
  requireValue(r.expertBudgetBytes === d.cacheBytes && positive(r.cpuRows)
    && (d.cacheBytes === 0 ? r.gpuRows === 0 && r.residentBytes === 0
      : positive(r.gpuRows) && positive(r.residentBytes) && r.residentBytes <= d.cacheBytes)
    && r.streamedRows === 0 && positive(r.d2hSyncs), name + ' host expert execution or device counters');
  return [t.promptTokens, t.cachedPromptTokens, t.completionTokens, r.windowBytes, r.expertBudgetBytes, r.residentBytes,
    r.cpuRows, r.gpuRows];
}

// MemoryReservation.Size reports two decimal places. Compare rounded logs to exact bounds
// in the same units. Working-set exits and available RAM are separate observations.
const GiB = 2 ** 30;
function loggedLimit(bytes) {
  const unit = bytes >= GiB ? GiB : bytes >= 2 ** 20 ? 2 ** 20 : bytes >= 1024 ? 1024 : 1;
  return Math.ceil(Math.round(bytes / unit * 100) / 100 * unit);
}

function pressure(e, candidate) {
  const window = e.cold.windowBytes;
  requireValue(e.os === 'windows' && e.previewFits === false && e.previewHostBytes < window
    && positive(e.claimBytes) && e.trims.length >= 1 && e.trims.length <= 2, 'Windows mapped pressure');
  // Before admission, then optionally when the slot becomes idle again after decoding.
  for (const [index, trim] of e.trims.entries()) {
    requireValue(positive(trim.scannedBytes) && trim.scannedBytes <= 8 * GiB
      && nonnegative(trim.exitedBytes) && trim.exitedBytes <= trim.scannedBytes
      && trim.exitedBytes <= loggedLimit(Math.min(2 * GiB, window + 128 * 2 ** 20))
      && nonnegative(trim.beforeBytes) && trim.beforeBytes < window && nonnegative(trim.afterBytes)
      && (index !== 0 || positive(trim.exitedBytes) && trim.afterBytes >= window),
    'bounded mapped scan, working-set exits or host room');
    requireValue(positive(trim.eligibleExperts) && (candidate ? positive(trim.deferredBytes)
      && trim.deferredBytes <= loggedLimit(Math.min(window, 8 * GiB)) : trim.deferredBytes === 0),
    'eligible mapped experts and deferred pages');
  }
  return e.trims[0].eligibleExperts;
}

// Repeat exact outputs and routing. Pressure, timings and readback savings can vary between pairs.
export function mappedIdentity(arm, baseline) {
  const d = arm.direct;
  const e = d.events;
  requireValue(matches(d.eventsSha256, digest) && arm.generatedSha256 !== arm.outputSha256
    && e?.revision === arm.commit
    && e.architecture === 'qwen4exp' && /^cuda:\d+$/.test(arm.backend)
    && positive(d.context) && positive(d.maxTokens) && nonnegative(d.cacheBytes) && d.cacheBytes % (2 ** 20) === 0,
  'Qwen4 mapped CUDA build and outputs');
  const identity = [d.rawSha256, d.context, d.maxTokens, ...turns.map(name => route(arm, name))];
  requireValue(d.count === d.cold.completionTokens + d.warm.completionTokens
    && e.cold.windowBytes === e.warm.windowBytes && e.sameModel === true && e.sameOffload === true && e.samePrefix === true
    && e.naturalFits === true && nonnegative(e.previewHostBytes) && e.previewTrims === 0 && Array.isArray(e.trims),
  'mapped model reuse or idle preview');
  requireValue(e.unloaded === true && e.loadedAfter === 0 && e.pendingHost === 0 && e.pendingCommit === 0
    && e.pendingCuda === 0, 'model unload and reservation release');
  if (d.policy === 'qwen4-mapped-trim') return [...identity, pressure(e, baseline !== null)];
  // The bounded host path starts at MoeExpertOffload.DefaultStreamRowThreshold.
  requireValue(d.policy === 'qwen4-host-gather' && d.cold.promptTokens >= 16 && e.os === 'linux' && e.previewFits === true
    && e.previewHostBytes >= e.cold.windowBytes && e.claimBytes === 0 && !e.trims.length, 'unpressured Linux host route');
  if (baseline) {
    requireValue(e.cold.d2hSyncs < baseline.events.cold.d2hSyncs && e.warm.d2hSyncs <= baseline.events.warm.d2hSyncs,
      'fewer cold readbacks and no warm regression');
  }
  return identity;
}
