// This module receives bounded JSON only. It never reads a PR checkout, runs candidate code or opens a supplied path.
import {requireValue, digest, kernelDigest, label, matches, positive} from './validation.mjs';
import {runnerIdentity} from './runner.mjs';
import {deformerCoverage} from './deformer.mjs';
const commit = /^[0-9a-f]{40}$/;
const noKernels = kernelDigest({});

// Discard only the launcher, build path and per-run capture paths. Keep every generation setting, in order.
export function commandSettings(args, backend, required, manifest) {
  requireValue(Array.isArray(args) && args.every(arg => typeof arg === 'string'), 'CLI argument array');
  const verbs = {tsv: ['text'], png: ['image'], wav: ['speak', 'music', 'live-music']};
  const commands = verbs[required.split('.').at(-1).toLowerCase()];
  const launcher = args[0]?.split(/[\\/]/).at(-1);
  let start = 0;
  if (/^dotnet(?:\.exe)?$/i.test(launcher)) {
    requireValue(/(?:^|[\\/])HartsyInference\.Cli\.dll$/i.test(args[1]), 'CLI assembly');
    start = 2;
  } else if (/^HartsyInference\.Cli(?:\.exe)?$/i.test(launcher)) {
    start = 1;
  }
  // Match Program.WithoutKnobArgs. Global knobs can precede or follow the verb. Their order affects overrides.
  const knobs = [], command = [];
  for (let i = start; i < args.length; i++) {
    const arg = args[i];
    if (['--set', '--profile', '--settings-file'].includes(arg)) {
      requireValue(label(args[i + 1]), 'value for ' + arg);
      if (arg === '--settings-file') {
        requireValue(args[i + 1] === manifest?.settingsFile && matches(manifest.settingsSha256, digest),
          'CLI settings file in the capture manifest');
      }
      knobs.push(arg, args[++i]);
    } else {
      command.push(arg);
    }
  }
  requireValue(commands?.includes(command[0]), 'generation command');
  const settings = [command[0], knobs];
  let selected, scored = false, teacher = false;
  for (let i = 1; i < command.length; i++) {
    const arg = command[i];
    const flag = arg.split('=', 1)[0];
    if (!['-o', '--output', '--scores-out', '--teacher-force', '-b', '--backend'].includes(flag)) {
      settings.push(arg);
      continue;
    }
    const value = arg === flag ? command[++i] : arg.slice(flag.length + 1);
    requireValue(label(value) && !value.startsWith('-'), 'command value for ' + flag);
    if (flag === '-b' || flag === '--backend') {
      requireValue(selected === undefined, 'unique backend selection');
      selected = value;
      settings.push('--backend', value);
    }
    if (flag === '--scores-out') scored = true;
    if (flag === '--teacher-force') teacher = true;
  }
  requireValue(selected === backend, 'CLI and manifest backend');
  const text = settings[0] === 'text';
  requireValue(text ? scored : !scored && !teacher, 'scored text command');
  return {settings, decode: text ? (teacher ? 'teacher' : 'free') : undefined};
}

function recordedTime(value) {
  // Date.parse alone normalizes invalid calendar dates. Keep .NET's optional seven fractional digits.
  const match = label(value) && /^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,7}))?Z$/.exec(value);
  requireValue(match, 'capture timestamp');
  const fraction = (match[2] ?? '').padEnd(7, '0');
  const iso = match[1] + '.' + fraction.slice(0, 3) + 'Z';
  const time = Date.parse(iso);
  requireValue(Number.isFinite(time) && new Date(time).toISOString() === iso, 'UTC capture date');
  return BigInt(time) * 10000n + BigInt(fraction.slice(3));
}

// Use the comparator's own typed summary. A hash-only pass or a missing numerical comparison cannot satisfy this gate.
export function measuredCount(required, summary) {
  requireValue(label(required) && label(summary), 'numerical output');
  const patterns = {
    tsv: /^([1-9]\d*) tokens, forced-id mismatches 0, top-id mismatches 0, max \|Δlogprob\| 0[.,]00E\+000 \(tol 0[.,]0E\+000\)$/,
    png: /^([1-9]\d*)x([1-9]\d*), max level diff 0, mean 0[.,]0000, 0 of ([1-9]\d*) channel values differ$/,
    wav: /^([1-9]\d*) samples, max 0[.,]00 LSB \(16-bit\)$/,
  };
  const extension = required.split('.').at(-1).toLowerCase();
  const match = Object.hasOwn(patterns, extension) && patterns[extension].exec(summary);
  requireValue(match && positive(Number(match.at(-1))), 'exact comparison result');
  if (extension === 'png') requireValue(Number(match[1]) * Number(match[2]) * 3 === Number(match[3]), 'RGB value count');
  return Number(match.at(-1));
}

export function validateReceipt(receipt, pr, seen = new Set()) {
  requireValue(pr?.state === 'open' && pr.base?.ref === 'main', 'open PR targeting main');
  requireValue(receipt?.version === 2 && label(receipt.evidence), 'receipt version or evidence location');
  const coverage = receipt.coverage;
  requireValue(label(coverage?.exercise) && label(coverage.limits) && label(coverage.policy)
    && matches(coverage.proofSha256, digest), 'affected behavior, limits and proof');
  const paths = coverage.paths;
  requireValue(Array.isArray(paths) && paths.length > 0 && paths.every(label) && new Set(paths).size === paths.length,
    'affected paths');
  const deviceKinds = new Set(paths.filter(path => !path.endsWith('.md'))
    .map(path => /^src\/HartsyInference\.(Cuda|Vulkan)\//i.exec(path)?.[1].toLowerCase()).filter(Boolean));
  requireValue(matches(receipt.baseline, commit) && matches(receipt.candidate, commit)
    && receipt.baseline !== receipt.candidate && receipt.baseline === pr.base.sha && receipt.candidate === pr.head?.sha, 'PR commits');
  requireValue(matches(receipt.modelSha256, digest) && matches(receipt.inputsSha256, digest), 'checkpoint or input digest');
  requireValue(label(receipt.required) && receipt.required.includes('.') && !receipt.required.split('/').some(p => !p || p === '..'),
    'required output');
  requireValue(Array.isArray(receipt.pairs) && receipt.pairs.length >= 2 && receipt.pairs.length <= 16, 'pair count');

  const runner = coverage.policy !== 'cli-exact';
  let lastTime = 0n;
  let reference;
  const builds = new Map();
  const text = receipt.required.toLowerCase().endsWith('.tsv');
  let freeCandidate = false;
  for (const pair of receipt.pairs) {
    const count = runner ? undefined : measuredCount(receipt.required, pair?.summary);
    for (const name of ['baseline', 'candidate']) {
      const arm = pair[name];
      requireValue(arm?.commit === receipt[name] && arm.modelSha256 === receipt.modelSha256 && arm.inputsSha256 === receipt.inputsSha256,
        'recorded model, inputs or revision');
      requireValue(label(arm.backend) && label(arm.device) && /^(cpu|(?:cuda|vulkan)(?::\d+)?)$/.test(arm.backend)
        && arm.backend.split(':')[0] === arm.backendKind, 'backend and device');
      requireValue(!deviceKinds.size || (deviceKinds.size === 1 && deviceKinds.has(arm.backendKind)),
        'backend coverage for changed device code');
      requireValue(arm.settingsSha256 === null || matches(arm.settingsSha256, digest), 'settings digest');
      requireValue(matches(arm.commandSha256, digest) && matches(arm.commandSettingsSha256, digest), 'command or CLI settings');
      requireValue(matches(arm.outputSha256, digest) && matches(arm.manifestSha256, digest), 'output or manifest digest');
      requireValue(positive(arm.generatedBytes) && matches(arm.generatedSha256, digest), 'generated output');
      if (!runner) {
        // A kernel PR may change artifacts across revisions. Every repeat of each revision must use the same set.
        const kernels = arm.kernelsSha256;
        requireValue(matches(kernels, digest) && (kernels === noKernels) === (arm.backendKind === 'cpu')
          && (!builds.has(name) || builds.get(name) === kernels), 'stable kernel inventory for ' + name);
        builds.set(name, kernels);
      }
      let comparison;
      if (runner) {
        comparison = runnerIdentity(receipt, pair, name, builds, seen);
      } else if (text) {
        requireValue(arm.outputSha256 !== arm.generatedSha256, 'distinct decoded reply');
        requireValue(arm.decode === 'free' || (name === 'candidate' && arm.decode === 'teacher'), 'text decode mode');
        if (name === 'candidate' && arm.decode === 'free') freeCandidate = true;
      } else {
        requireValue(arm.outputSha256 === arm.generatedSha256, 'generated image or audio digest');
      }
      requireValue(!seen.has(arm.manifestSha256), 'distinct capture manifests');
      seen.add(arm.manifestSha256);
      requireValue(positive(arm.wallMs) && positive(arm.peakRamBytes)
        && (arm.backendKind === 'cpu' ? arm.peakVramBytes === null : positive(arm.peakVramBytes)), 'timing or peak memory');
      const time = recordedTime(arm.recordedUtc);
      requireValue(time > lastTime, 'alternating capture times');
      lastTime = time;
      // Exact mode also requires repeatability across pairs of this same workload.
      const identity = JSON.stringify([arm.backend, arm.backendKind, arm.device, arm.settingsSha256, arm.outputSha256, count,
        arm.generatedBytes, arm.generatedSha256, arm.commandSettingsSha256, comparison]);
      reference ??= identity;
      requireValue(identity === reference, 'repeatable output, counts, settings and device');
    }
  }
  requireValue(!text || freeCandidate, 'independent candidate generation');
}

// A PR can touch multiple devices or endpoints. Check all workloads in a single review, never overwrite one with another.
export function workloads(data) {
  const entries = Array.isArray(data) ? data : [data];
  requireValue(entries.length > 0 && entries.length <= 8, 'workload count');
  return entries;
}

function validateWorkloads(data, pr) {
  const entries = workloads(data);
  const seen = new Set();
  for (const receipt of entries) validateReceipt(receipt, pr, seen);
  deformerCoverage(entries);
  return entries;
}

function validateCoverage(data, pr) {
  const entries = validateWorkloads(data, pr);
  const paths = new Set(entries.flatMap(receipt => receipt.coverage.paths));
  requireValue(Array.isArray(pr.files) && pr.files.length === paths.size && pr.files.every(path => paths.delete(path)),
    'coverage of all changed files');
}

export const context = 'generation-evidence-reviewed';
const reviewedAgainst = base => 'Outputs reviewed against ' + base;

// GitHub may still report a PR's previous base SHA after main advances. Always bind approvals to the live ref.
export function withLiveBase(pr, main) {
  requireValue(matches(main, commit), 'current main revision');
  return {...pr, base: {...pr.base, sha: main}};
}

// A delayed event for an old head must never clear a later successful review against the current main.
export function needsReview(status, base) {
  return status?.context !== context || status.state !== 'success' || status.description !== reviewedAgainst(base);
}

export function review(pr, reviewed, json, current, publish, save) {
  const head = pr.head.sha;
  publish(head, 'pending', 'Checking recorded generations and review');
  try {
    requireValue(reviewed === 'true', 'explicit maintainer output review');
    requireValue(typeof json === 'string' && Buffer.byteLength(json) <= 48000, 'bounded receipt');
    const receipt = JSON.parse(json);
    validateWorkloads(receipt, pr);
    save(receipt);
    // Validate again before posting. In particular, a later push must never inherit a successful status.
    validateCoverage(receipt, current());
    publish(head, 'success', reviewedAgainst(pr.base.sha));
    // A main push can invalidate the old review during the status POST. Never leave that late success in place.
    validateCoverage(receipt, current());
  } catch (error) {
    publish(head, 'failure', 'Generation evidence is missing, stale or invalid');
    throw error;
  }
}
