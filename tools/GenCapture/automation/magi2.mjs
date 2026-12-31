import {digest, hash, matches, positive, requireValue} from './validation.mjs';

// One padded text row, one 48-channel video row and one stereo latent row.
function prediction(bytes, reference) {
  requireValue(bytes.length === 3 * 64 * 4 && reference.length === bytes.length, 'MAGI-2 prediction size');
  const errors = [];
  for (const [start, end] of [[64, 112], [128, 192]]) {
    let error = 0, norm = 0, max = 0;
    for (let i = start; i < end; i++) {
      const expected = reference.readFloatLE(i * 4);
      const delta = bytes.readFloatLE(i * 4) - expected;
      norm += expected * expected;
      error += delta * delta;
      max = Math.max(max, Math.abs(delta));
    }
    requireValue(norm > 0, 'nonzero reference modality');
    errors.push({relative: Math.sqrt(error / norm), max});
  }
  for (const data of [bytes, reference])
    for (let i = 0; i < 128; i++)
      if (i < 64 || i >= 112) requireValue(data.readFloatLE(i * 4) === 0, 'zero text and padding');
  return errors;
}

export function magiCapture(rgb, read, generation, d) {
  const {width, height, frames, fps, rateHz, seed, steps} = generation;
  const pcm = read('stereo.f32');
  requireValue(pcm.length === frames * 1764 * 8, 'stereo duration');
  const stride = width * height * 3;
  requireValue(rgb.length === stride * frames && rgb.subarray(-stride).equals(rgb.subarray(-2 * stride, -stride))
    && !rgb.subarray(0, stride).equals(rgb.subarray(-stride)), 'moving MAGI-2 clip with repeated tail');
  for (let c = 0; c < 2; c++) {
    let energy = 0;
    for (let i = c * 4; i < pcm.length; i += 8) energy += pcm.readFloatLE(i) ** 2;
    requireValue(Number.isFinite(energy) && energy > 0, 'finite non-silent stereo');
  }
  Object.assign(d, {width, height, frames, fps, rateHz, seed, steps, audioBytes: pcm.length, audio: hash(pcm), count: rgb.length});
  if (d.policy === 'magi2-reference') {
    const expected = read('pytorch.f32'), actual = read('prediction.f32');
    Object.assign(d, {reference: hash(expected), prediction: hash(actual), errors: prediction(actual, expected)});
  }
}

export function magiIdentity(arm, baseline, builds) {
  const d = arm.direct;
  requireValue(arm.backendKind === 'cuda' && positive(d.width) && positive(d.height) && d.width % 16 === 0
    && d.height % 16 === 0 && positive(d.frames) && d.frames >= 6 && d.frames % 4 === 2 && d.fps === 25
    && d.rateHz === 44100 && d.count === arm.generatedBytes && d.count === d.width * d.height * 3 * d.frames
    && d.audioBytes === d.frames * 1764 * 8 && matches(d.audio, digest) && Number.isSafeInteger(d.seed)
    && positive(d.steps), 'MAGI-2 geometry, settings or stereo duration');
  const identity = [d.width, d.height, d.frames, d.seed, d.steps, d.audio];
  if (d.policy === 'magi2-reference') {
    requireValue(matches(d.reference, digest) && matches(d.prediction, digest)
      && (baseline ? d.reference === baseline.reference : d.reference === d.prediction)
      && Array.isArray(d.errors) && d.errors.length === 2 && d.errors.every(e =>
        Number.isFinite(e.relative) && e.relative >= 0 && e.relative <= 0.05 &&
        Number.isFinite(e.max) && e.max >= 0 && e.max <= 0.25), 'MAGI-2 PyTorch video and audio errors');
    if (baseline) {
      const key = 'magi2-prediction';
      builds.set(key, builds.get(key) ?? d.prediction);
      requireValue(builds.get(key) === d.prediction, 'repeatable MAGI-2 predictions');
    }
    identity.push(d.reference);
  }
  return identity;
}

