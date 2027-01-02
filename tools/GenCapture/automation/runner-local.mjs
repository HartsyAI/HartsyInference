import {magiCapture} from './magi2.mjs';
import {idolCapture} from './idol.mjs';
// Only the operator runs this module. File names come from the fixed endpoint contract.
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {runnerSummary} from './runner.mjs';
import {inklingCapture} from './inkling2.mjs';
import {mappedTurns} from './mapped-qwen4.mjs';
import {mtpCapture, mtpIdentity} from './mistral5-mtp.mjs';
import {visionTurns} from './mistral5-vision.mjs';
import {hash, positive, requireValue} from './validation.mjs';

function cancellation(bytes, commit, d, values) {
  const r = JSON.parse(bytes);
  const {control, next, scored, capacity} = r;
  const scores = scored.TokenScores;
  requireValue(r.revision?.split('+').at(-1) === commit && typeof control.Text === 'string' && control.Text.trim()
    && control.Text === next.Text && next.Text === scored.Text && control.PromptTokens === next.PromptTokens
    && next.PromptTokens === scored.PromptTokens && Array.isArray(scores) && scores.length === scored.CompletionTokens
    && scores.length === next.CompletionTokens && scores.length === control.TokenIds.length, 'control, retry and scored text');
  scores.forEach(({TokenId: id, TopTokenId: top, LogProb: score, TopLogProb: best}, i) => {
    requireValue(Number.isSafeInteger(id) && id >= 0 && Number.isSafeInteger(top) && top >= 0 && id === control.TokenIds[i]
      && Number.isFinite(score) && Number.isFinite(best) && score <= best && best <= 0 && (id !== top || score === best),
    'generated token or log probability');
    values.push(id, top, score, best);
  });
  for (const reply of [next, scored]) {
    if (reply.TokenIds === undefined) continue;
    requireValue(Array.isArray(reply.TokenIds) && reply.TokenIds.length === scores.length
      && reply.TokenIds.every((id, i) => id === control.TokenIds[i]), 'reply token IDs');
  }
  d.count = scores.length;
  d.events = {prefilled: r.prefilled, promptTokens: control.PromptTokens, callbacks: r.callbacks, cancelled: r.canceled === 'cancelled',
    swapCancelled: r.swapCanceled, finishedWhileLeased: r.finishedWhileLeased,
    serialCancelled: r.serialReached === true && r.serialError === 'cancelled', sameWorker: r.sameWorker, leases: r.HasLeases,
    queued: r.QueuedCount, active: r.ActiveCount, pages: capacity.KvPagesTotal, free: capacity.KvPagesFree};
  requireValue(capacity.Queued === r.QueuedCount && capacity.Active === r.ActiveCount, 'capacity counters');
  return {generatedBytes: Buffer.byteLength(control.Text), generatedSha256: hash(control.Text), outputSha256: hash(JSON.stringify(values))};
}

function transcript(bytes, config, d, values) {
  const {Text, Words, AlignmentError, Unaligned} = JSON.parse(bytes);
  requireValue(typeof Text === 'string' && Text.trim() && Array.isArray(Words) && AlignmentError === null
    && Array.isArray(Unaligned) && !Unaligned.length, 'complete transcription');
  d.samples = config.samples;
  d.rateHz = config.rateHz;
  d.lastWordEnd = 0;
  for (const word of Words) {
    requireValue(typeof word.Text === 'string' && word.Text.trim() && Number.isFinite(word.Start) && Number.isFinite(word.End)
      && word.Start >= d.lastWordEnd && word.End > word.Start, 'aligned word');
    d.lastWordEnd = word.End;
    values.push(word.Start, word.End);
  }
  d.count = Words.length;
}

function volume(bytes, d, values) {
  d.count = bytes.length / 4;
  requireValue(d.count === 64 ** 3, '64-cubed volume');
  d.min = Infinity;
  d.max = -Infinity;
  d.occupied = 0;
  for (let i = 0; i < d.count; i++) {
    const value = bytes.readFloatLE(i * 4);
    requireValue(Number.isFinite(value), 'finite occupancy');
    d.min = Math.min(d.min, value);
    d.max = Math.max(d.max, value);
    if (value > 0) d.occupied++;
    values.push(value);
  }
}

function captureRunner(directory, policy, required) {
  const manifest = readFileSync(path.join(directory, 'run.json'));
  const {commit, recordedUtc, backend, backendKind, device, modelSha256, inputsSha256, settingsSha256, fileHashes,
    wallMs, peakRamBytes, peakVramBytes, binarySha256, runnerSha256, policy: recordedPolicy} = JSON.parse(manifest);
  requireValue(policy === recordedPolicy, 'recorded policy');
  runnerSummary(policy, 1); // Reject an unknown policy before opening its inputs.
  const read = name => {
    const bytes = readFileSync(path.join(directory, name));
    requireValue(bytes.length && hash(bytes) === fileHashes[name], 'missing or changed ' + name);
    return bytes;
  };
  const command = JSON.parse(read('command.json'));
  requireValue(Array.isArray(command) && command.length && command.every(arg => typeof arg === 'string' && arg.trim()),
    'runner command');
  const config = JSON.parse(read('config.json'));
  requireValue(config.backend === backend && config.device === device && config.modelSha256 === modelSha256
    && config.inputsSha256 === inputsSha256 && config.settingsSha256 === settingsSha256
    && config.generation && typeof config.generation === 'object' && !Array.isArray(config.generation)
    && Object.keys(config.generation).length > 0, 'runner configuration');
  const traceSha256 = hash(read('trace.log'));
  requireValue(['frames.rgb', 'control.rgb', 'original.rgb', 'transcript.json', 'reply.json', 'turns.json',
    'vision.json', 'mtp.json', 'occupancy.f32', 'inkling2.json', 'idol-turbo-0001.ply'].includes(required), 'runner output');
  const bytes = read(required);
  const rawSha256 = hash(bytes);
  const d = {policy, runnerSha256, binarySha256, rawSha256, traceSha256};
  let values = [];
  let output = {generatedBytes: bytes.length, generatedSha256: rawSha256, outputSha256: rawSha256};
  if (required === 'idol-turbo-0001.ply') {
    requireValue(policy === 'idol-turbo-ply' && backendKind === 'cuda', 'Idol Turbo CUDA policy');
    ({values, output} = idolCapture(bytes, read, config.generation, d, commit));
  } else if (required === 'frames.rgb') {
    magiCapture(bytes, read, config.generation, d);
    values = bytes;
  } else if (required === 'reply.json') output = cancellation(bytes, commit, d, values);
  else if (required === 'inkling2.json') output = inklingCapture(bytes, read, config, d, values);
  else if (required === 'turns.json') output = mappedTurns(bytes, read('events.json'), config.generation, d, values);
  else if (required === 'mtp.json') output = mtpCapture(bytes, read, d, values);
  else if (required === 'vision.json') output = visionTurns(bytes, read, config, d, values);
  else if (required === 'transcript.json') transcript(bytes, config.generation, d, values);
  else if (required === 'occupancy.f32') volume(bytes, d, values);
  else {
    values = bytes;
    const {width, height} = config.generation;
    const rgb = pixels => {
      requireValue(positive(width) && positive(height) && pixels.length === width * height * 3 && pixels.some(value => value !== 0),
        'decoded RGB output');
      return hash(pixels);
    };
    rgb(bytes);
    Object.assign(d, {width, height, count: bytes.length});
    if (policy === 'vae-full-frame') {
      const latent = read('latent.f32');
      requireValue(latent.length === 4 * 32 * (width / 8) * (height / 8) && latent.length % 4 === 0,
        'FLUX.2 latent size');
      let nonzero = false;
      for (let i = 0; i < latent.length; i += 4) {
        const value = latent.readFloatLE(i);
        requireValue(Number.isFinite(value), 'finite latent');
        nonzero ||= value !== 0;
      }
      requireValue(nonzero, 'nonempty decode latent');
      d.latent = hash(latent);
      d.latentBytes = latent.length;
      d.events = JSON.parse(read('events.json'));
      d.tiled = rgb(read('tiled.rgb'));
      d.automatic = rgb(read('automatic.rgb'));
    } else if (required === 'original.rgb') {
      d.replacementSha256 = config.generation.replacementSha256;
      d.repeat = rgb(read('repeat.rgb'));
      d.reference = rgb(read('reference.rgb'));
      d.replaced = rgb(read('replaced.rgb'));
    } else {
      d.retry1 = rgb(read('recovered-1.rgb'));
      d.retry2 = rgb(read('recovered-2.rgb'));
      if (policy !== 'image-repeat') d.events = JSON.parse(read('events.json'));
    }
  }
  const arm = {commit, recordedUtc, backend, backendKind, device, modelSha256, inputsSha256, settingsSha256,
    commandSha256: fileHashes['command.json'], commandSettingsSha256: fileHashes['config.json'], manifestSha256: hash(manifest),
    wallMs, peakRamBytes, peakVramBytes, direct: d, ...output};
  return {arm, values};
}

export function compareRunner(left, right, policy, required) {
  requireValue((policy === 'mistral5-mtp') === (required === 'mtp.json'), 'Nano MTP endpoint');
  const baseline = captureRunner(left, policy, required);
  const candidate = captureRunner(right, policy, required);
  if (policy === 'mistral5-mtp') {
    mtpIdentity(baseline.arm, false);
    mtpIdentity(candidate.arm, true);
  }
  requireValue(baseline.values.length && baseline.values.length === candidate.values.length, 'matched numerical outputs');
  for (let i = 0; i < baseline.values.length; i++) {
    const a = baseline.values[i], b = candidate.values[i];
    if (a !== b) throw new Error(policy + ' value ' + i + ' differs (' + a + ' vs ' + b + ')');
  }
  const summary = runnerSummary(policy, baseline.arm.direct.count);
  return {baseline: baseline.arm, candidate: candidate.arm, summary};
}
