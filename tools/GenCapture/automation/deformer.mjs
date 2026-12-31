import {digest, hash, matches, requireValue} from './validation.mjs';

// DeFormerPipeline.Release accepts the original checkpoint or its lossless local export.
const releases = new Map([
  ['deformer_s', ['5f714a325c6203063590fa7da1ca8a4fbf872c2c594c7abdf2fd4d68d9068855',
    'b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718']],
  ['deformer_m', ['90bcc58bb99b35badee981a64f4ead06ebdcf261f164adbf1733e3557a777be3',
    '71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae']],
]);
const sources = ['drums', 'bass', 'vocals', 'piano', 'ac_guitar', 'e_guitar', 'wind', 'pitched_perc', 'keys', 'sitar', 'sfx', 'strings'];
const frames = 4 * 44100, channels = 2 * sources.length;

function settings(g, model) {
  requireValue(releases.get(g?.variant)?.includes(model) && g.frames === frames && g.rateHz === 44100 && g.channels === 2
    && g.overlap === 0.5 && g.layout === 'source-channel-sample-f32le' && g.cpuFallback === 'off'
    && JSON.stringify(g.sources) === JSON.stringify(sources), 'DeFormer checkpoint, settings or stem order');
}

// Each span is one complete channel. Compare the original bytes to preserve even signed zero.
function inspect(bytes, count) {
  requireValue(bytes.length === frames * count * 4, 'DeFormer channel length');
  const hashes = [];
  for (let c = 0; c < count; c++) {
    const plane = bytes.subarray(c * frames * 4, (c + 1) * frames * 4);
    let active = false;
    for (let i = 0; i < plane.length; i += 4) {
      const sample = plane.readFloatLE(i);
      requireValue(Number.isFinite(sample), 'finite DeFormer sample');
      if (sample !== 0) active = true;
    }
    requireValue(active, 'nonempty DeFormer channel');
    hashes.push(hash(plane));
  }
  return hashes;
}

export function deformerCapture(bytes, read, config, commit, d) {
  settings(config.generation, config.modelSha256);
  const input = read('input.f32');
  requireValue(hash(input) === config.inputsSha256, 'DeFormer input digest');
  requireValue(new Set(inspect(input, 2)).size === 2, 'distinct left and right input channels');
  const cold = read('cold.f32');
  requireValue(bytes.equals(cold), 'identical cold and warm DeFormer stems');
  const event = JSON.parse(read('events.json'));
  const {variant, backend, revision, setupMs, coldMs, warmMs, cpuFallback} = event;
  requireValue(revision === commit && variant === config.generation.variant && backend === config.backend
    && cpuFallback === false && event.inputsSha256 === config.inputsSha256 && event.modelSha256 === config.modelSha256
    && event.binarySha256 === d.binarySha256 && event.coldSha256 === hash(cold) && event.warmSha256 === hash(bytes),
  'DeFormer execution trace');
  Object.assign(d, {generation: config.generation, count: channels * frames, coldSha256: hash(cold),
    planes: inspect(bytes, channels), events: {revision, variant, backend, setupMs, coldMs, warmMs, cpuFallback}});
}

export function deformerIdentity(arm) {
  const d = arm.direct;
  settings(d.generation, arm.modelSha256);
  const e = d.events;
  requireValue(arm.backendKind === 'cuda' && /^cuda:(0|[1-9]\d*)$/.test(arm.backend)
    && e?.backend === arm.backend && e.revision === arm.commit
    && e.variant === d.generation.variant && e.cpuFallback === false
    && [e.setupMs, e.coldMs, e.warmMs].every(t => Number.isFinite(t) && t > 0)
    && e.setupMs + e.coldMs + e.warmMs <= arm.wallMs + 1, 'DeFormer CUDA execution and timings');
  requireValue(d.count === channels * frames && arm.generatedBytes === d.count * 4 && d.coldSha256 === d.rawSha256
    && Array.isArray(d.planes) && d.planes.length === channels && new Set(d.planes).size === channels
    && d.planes.every(h => matches(h, digest)),
  'DeFormer cold and warm channel digests');
  return [d.generation.variant, d.planes];
}

// create.mjs produces one plan at a time. The review must establish joint S/M coverage.
export function deformerCoverage(receipts) {
  const runs = receipts.filter(r => r.coverage.policy === 'deformer-stereo');
  if (!runs.length) return;
  const variants = new Set(runs.map(r => r.pairs[0].baseline.direct.generation.variant));
  requireValue(runs.length === 2 && variants.has('deformer_s') && variants.has('deformer_m'),
    'one DeFormer S and one M workload');
  // Within each plan the receipt already binds all repeats to the same input, device, harness and per-arm build.
  const [a, b] = runs.map(r => r.pairs[0]);
  requireValue(a.baseline.inputsSha256 === b.baseline.inputsSha256 && a.baseline.backend === b.baseline.backend
    && a.baseline.device === b.baseline.device && a.baseline.direct.runnerSha256 === b.baseline.direct.runnerSha256
    && a.baseline.direct.binarySha256 === b.baseline.direct.binarySha256
    && a.candidate.direct.binarySha256 === b.candidate.direct.binarySha256,
  'matching DeFormer fixture, device, harness and builds');
}
