import {magiIdentity} from './magi2.mjs';
import {idolIdentity} from './idol.mjs';
// Pure policy checks shared between local replay and the review workflow. No user-defined predicates or thresholds.
import {digest, matches, positive, requireValue} from './validation.mjs';
import {mappedIdentity} from './mapped-qwen4.mjs';
import {inklingIdentity} from './inkling2.mjs';
import {mtpIdentity} from './mistral5-mtp.mjs';
import {visionIdentity} from './mistral5-vision.mjs';

const policies = new Map([
  ['inkling2-reference', 'inkling2.json'],
  ['idol-turbo-ply', 'idol-turbo-0001.ply'],
  ['magi2-reference', 'frames.rgb'],
  ['magi2-av', 'frames.rgb'],
  ['image-repeat', 'control.rgb'],
  ['vae-full-frame', 'control.rgb'],
  ['device-sweep', 'control.rgb'],
  ['lease-recovery', 'control.rgb'],
  ['checkpoint-replacement', 'original.rgb'],
  ['text-cancellation', 'reply.json'],
  ['mistral5-mtp', 'mtp.json'],
  ['mistral5-vision', 'vision.json'],
  ['qwen4-mapped-trim', 'turns.json'],
  ['qwen4-host-gather', 'turns.json'],
  ['timed-transcript', 'transcript.json'],
  ['occupancy-volume', 'occupancy.f32'],
]);

export function runnerSummary(policy, count) {
  if (policy === 'inkling2-reference' && positive(count))
    return count + ' exact text completion IDs and two ordered image colors';
  const units = {'frames.rgb': 'RGB bytes with matched stereo', 'control.rgb': 'RGB values', 'original.rgb': 'RGB values', 'reply.json': 'scored tokens',
    'turns.json': 'cold and warm generated token IDs', 'transcript.json': 'aligned words', 'occupancy.f32': 'voxel logits',
    'mtp.json': 'greedy Nano completion IDs with checked target and draft cursors',
    'vision.json': 'scored control tokens and the Nano image transition'};
  const unit = policy === 'idol-turbo-ply' ? 'Gaussian splats and four rendered views' : units[policies.get(policy)];
  requireValue(unit && positive(count), 'direct generation comparison');
  return count + ' ' + unit + ', exact';
}

function twoCycles(events, check) {
  requireValue(Array.isArray(events) && events.length === 2, 'two recovery cycles');
  events.forEach((event, i) => requireValue(event?.cycle === i + 1 && check(event), 'cycle ' + (i + 1)));
}

// Only properties expected to match across all runs become part of the repeatability key.
export function runnerIdentity(receipt, pair, name, builds, seen) {
  const policy = receipt.coverage.policy;
  const arm = pair[name];
  const candidate = name === 'candidate';
  const d = arm.direct;
  requireValue(policies.get(policy) === receipt.required && d?.policy === policy, 'runner policy or endpoint');
  requireValue(matches(d.runnerSha256, digest) && matches(d.binarySha256, digest) && matches(d.rawSha256, digest)
    && matches(d.traceSha256, digest) && !seen.has(d.traceSha256), 'runner, binary, raw record or unique trace');
  seen.add(d.traceSha256);
  builds.set(name, builds.get(name) ?? d.binarySha256);
  requireValue(builds.get(name) === d.binarySha256 && builds.get(candidate ? 'baseline' : 'candidate') !== d.binarySha256,
    'one distinct build per revision');
  requireValue(pair.summary === runnerSummary(policy, d.count), 'runner count or summary');
  // Service runners have no shared CLI grammar. Use separate working directories and identical relative arguments.
  const identity = [d.runnerSha256, arm.commandSha256, d.count];
  if (receipt.required === 'inkling2.json') return [...identity, ...inklingIdentity(arm, candidate, builds)];
  if (policy === 'mistral5-mtp') {
    mtpIdentity(arm, candidate);
    return identity;
  }
  if (policy === 'mistral5-vision') {
    visionIdentity(arm, candidate);
    return identity;
  }
  // Only the writer's embedded revision may differ. Preserve a full-file digest per build.
  if (policy === 'idol-turbo-ply') return [...identity, ...idolIdentity(arm, builds)];
  if (receipt.required === 'turns.json') return [...identity, ...mappedIdentity(arm, candidate ? pair.baseline.direct : null)];
  if (receipt.required === 'reply.json') {
    const e = d.events;
    requireValue(arm.generatedSha256 !== arm.outputSha256 && e?.callbacks === 0 && e.cancelled === true
      && e.swapCancelled === true && e.finishedWhileLeased === candidate && e.serialCancelled === true
      && (candidate ? e.prefilled === 0 : e.prefilled === e.promptTokens) && positive(e.promptTokens)
      && e.sameWorker === true && e.leases === false && e.active === 0 && e.queued === 0
      && positive(e.pages) && e.free === e.pages, 'cancellation, same-worker retry or idle capacity');
    return [...identity, e.promptTokens, e.pages];
  }
  requireValue(arm.outputSha256 === d.rawSha256 && arm.generatedSha256 === arm.outputSha256, 'raw generated endpoint');
  if (receipt.required === 'frames.rgb')
    return [...identity, ...magiIdentity(arm, candidate ? pair.baseline.direct : null, builds)];
  if (policy === 'occupancy-volume') {
    requireValue(d.count === 64 ** 3 && arm.generatedBytes === d.count * 4 && positive(d.occupied)
      && d.occupied < d.count && Number.isFinite(d.min) && Number.isFinite(d.max) && d.min < 0 && d.max > 0,
    'signed 64-cubed occupancy volume');
    return [...identity, d.occupied, d.min, d.max];
  }
  if (policy === 'timed-transcript') {
    requireValue(positive(d.samples) && positive(d.rateHz) && Number.isFinite(d.lastWordEnd) && d.lastWordEnd > 0
      && d.lastWordEnd <= d.samples / d.rateHz, 'transcript timing');
    return [...identity, d.samples, d.rateHz, d.lastWordEnd];
  }
  requireValue(positive(d.width) && positive(d.height) && d.width * d.height * 3 === d.count
    && d.count === arm.generatedBytes, 'decoded RGB size');
  identity.push(d.width, d.height);
  if (policy === 'vae-full-frame') {
    const e = d.events;
    // Flux2Pipeline snaps both axes to 16. VaeDecoder's single-tile shortcut ignores memory pressure.
    requireValue(arm.backendKind !== 'cpu' && d.width % 16 === 0 && d.height % 16 === 0
      && Math.max(d.width, d.height) > 512, 'multi-tile FLUX.2 geometry');
    requireValue(d.latentBytes === 4 * 32 * (d.width / 8) * (d.height / 8)
      && matches(d.latent, digest) && e?.latentSha256 === d.latent, 'FLUX.2 decode latent');
    // VaeDecoder.FullResolutionWorkspaceBytes for the FLUX.2 decoder's widest full-size convolution.
    requireValue([2, 4].includes(e.elementBytes) && (e.bandBytes === 0 || positive(e.bandBytes)), 'decode workspace settings');
    const unbanded = d.width * d.height * 256 * 9 * e.elementBytes;
    const workspace = Math.min(unbanded, e.bandBytes || unbanded);
    requireValue(workspace <= 10 * 1024 ** 3 && e.requiredBytes === workspace + 1.5 * 1024 ** 3
      && positive(e.freeBytes) && e.freeBytes < e.requiredBytes && positive(e.decodeFreeBytes)
      && (e.decodeFreeBytes >= e.requiredBytes) === candidate
      && e.releasedDenoiser === candidate && e.automaticMode === (candidate ? 'full' : 'tiled'),
    'memory pressure and automatic decode path');
    requireValue(matches(d.tiled, digest) && d.tiled !== d.rawSha256
      && d.automatic === (candidate ? d.rawSha256 : d.tiled), 'distinct tiled and full-frame references');
    requireValue(e.automaticRgbSha256 === d.automatic && e.full?.mode === 'full' && e.tiled?.mode === 'tiled'
      && e.full.latentSha256 === d.latent && e.tiled.latentSha256 === d.latent
      && e.full.rgbSha256 === d.rawSha256 && e.tiled.rgbSha256 === d.tiled, 'per-decode inputs and outputs');
    return [...identity, d.latent, d.tiled, e.requiredBytes, e.elementBytes, e.bandBytes];
  }
  if (policy === 'checkpoint-replacement') {
    requireValue(matches(d.replacementSha256, digest) && d.replacementSha256 !== arm.modelSha256
      && matches(d.reference, digest) && d.reference !== d.rawSha256 && d.repeat === d.rawSha256
      && d.replaced === (candidate ? d.reference : d.rawSha256), 'distinct replacement checkpoint and fresh-load reference');
    return [...identity, d.replacementSha256, d.reference];
  }
  requireValue(d.retry1 === d.rawSha256 && d.retry2 === d.rawSha256, 'both decoded retries');
  if (policy === 'device-sweep') {
    twoCycles(d.events, e => positive(e.before) && (candidate ? e.after === 0 : positive(e.after))
      && e.staleMarker === !candidate && e.deviceRetained === true && e.weights === 0
      && e.WeightBytes === 0 && e.ActivationBytes === 0);
  } else if (policy === 'lease-recovery') {
    twoCycles(d.events, e => e.heldCount === 1 && e.heldResident === candidate && e.releasedCount === (candidate ? 0 : 1)
      && e.releasedResident === false && e.samePipeline === !candidate && e.samePixels === true
      && e.reportedWeightsMB === 0 && e.reportedActivationsMB === 0);
  }
  return identity;
}
