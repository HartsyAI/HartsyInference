import assert from 'node:assert/strict';
import test from 'node:test';
import {commandSettings, context, measuredCount, needsReview, review, validateReceipt, withLiveBase} from './receipt.mjs';
import {hash, kernelDigest} from './validation.mjs';

const baseline = 'a'.repeat(40), candidate = 'b'.repeat(40);
const pr = {state: 'open', base: {ref: 'main', sha: baseline}, head: {sha: candidate}, files: ['path.cs']};
const summary = '7 tokens, forced-id mismatches 0, top-id mismatches 0, max |Δlogprob| 0.00E+000 (tol 0.0E+000)';

function fixture() {
  const modelSha256 = 'a'.repeat(64), inputsSha256 = 'b'.repeat(64);
  const arm = (commit, n) => ({
    commit, recordedUtc: new Date(1750000000000 + n * 1000).toISOString(), modelSha256, inputsSha256,
    backend: 'cpu', backendKind: 'cpu', device: 'CPU', settingsSha256: null, commandSettingsSha256: 'd'.repeat(64),
    kernelsSha256: kernelDigest({}),
    outputSha256: 'f'.repeat(64), manifestSha256: String(n).repeat(64),
    generatedSha256: 'e'.repeat(64), generatedBytes: 24, commandSha256: 'c'.repeat(64),
    decode: n === 2 ? 'teacher' : 'free',
    wallMs: 12, peakRamBytes: 100, peakVramBytes: null,
  });
  const pair = n => ({baseline: arm(baseline, n), candidate: arm(candidate, n + 1), summary});
  const coverage = {paths: [...pr.files], policy: 'cli-exact', exercise: 'Generate scored text', limits: 'CPU only',
    proofSha256: '9'.repeat(64)};
  return {version: 2, baseline, candidate, required: 'text.tsv', evidence: 'bench/run', coverage, modelSha256, inputsSha256,
    pairs: [pair(1), pair(3)]};
}

test('the command records settings independently of build and output paths', () => {
  const args = ['dotnet', 'a/HartsyInference.Cli.dll', 'text', '-b', 'cpu', '--seed', '1', '--set', 'threads=2', '-o', 'a', '--scores-out=a.tsv'];
  const parse = command => commandSettings(command, 'cpu', 'text.tsv');
  const base = parse(args);
  const forced = parse(['b\\HartsyInference.Cli.exe', ...args.slice(2, 9), '--output=b', '--scores-out', 'b.tsv', '--teacher-force=a.tsv']);
  assert.equal(base.decode, 'free');
  assert.equal(forced.decode, 'teacher');
  assert.deepEqual(base.settings, forced.settings);
  for (const [i, value] of [[6, '2'], [8, 'threads=3']]) {
    const changed = [...args];
    changed[i] = value;
    assert.notDeepEqual(base.settings, parse(changed).settings);
  }
  for (const invalid of [[], args.slice(0, -1), [...args, '--teacher-force'], [...args, '--backend=cpu'], args.filter(a => a !== '-b')])
    assert.throws(() => parse(invalid));
  assert.throws(() => commandSettings(args, 'cuda', 'text.tsv'));
  assert.throws(() => commandSettings(args, 'cpu', 'image.png'));
  assert.equal(commandSettings(['image', '--backend=cpu'], 'cpu', 'image.png').decode, undefined);
});

test('global knobs are recorded in order on either side of the CLI command', () => {
  const launcher = ['dotnet', 'HartsyInference.Cli.dll'];
  const command = ['text', 'hello', '--backend', 'cpu', '--scores-out', 'text.tsv'];
  const knobs = ['--profile', 'image', '--settings-file', 'settings.json', '--set', 'threads=2', '--set', 'threads=3'];
  const parse = args => commandSettings([...launcher, ...args], 'cpu', 'text.tsv',
    {settingsFile: args[args.indexOf('--settings-file') + 1], settingsSha256: '9'.repeat(64)}).settings;
  for (const manifest of [{settingsFile: 'settings.json', settingsSha256: null}, {settingsFile: 'other', settingsSha256: '9'.repeat(64)}])
    assert.throws(() => commandSettings([...knobs, ...command], 'cpu', 'text.tsv', manifest), /settings file/);
  const expected = parse([...knobs, ...command]);
  assert.deepEqual(expected, parse([...command, ...knobs]));
  assert.deepEqual(expected, parse([...knobs.slice(0, 4), ...command, ...knobs.slice(4)]));
  assert.notDeepEqual(expected, parse([...knobs.slice(0, 4), ...knobs.slice(6), ...knobs.slice(4, 6), ...command]));
  for (const i of [1, 3, 5]) {
    const changed = [...knobs];
    changed[i] += 'x';
    assert.notDeepEqual(expected, parse([...changed, ...command]));
  }
  assert.throws(() => parse([...command, '--set']));
  assert.throws(() => parse(['--profile', 'text', 'image', ...command.slice(2)]));
});

test('a prompt matching a different command cannot substitute for the CLI verb', () => {
  for (const prefix of [[], ['HartsyInference.Cli'], ['dotnet', '/a/HartsyInference.Cli.dll']]) {
    const args = [...prefix, 'text', 'image', '--backend', 'cpu'];
    assert.throws(() => commandSettings(args, 'cpu', 'image.png'), /generation command/);
  }
});

test('the backend and effective CLI settings must be explicit on every run', () => {
  for (const change of [{backend: 'auto'}, {backend: null}, {backend: 'cuda:0'}, {device: ''}, {commandSettingsSha256: null}]) {
    const receipt = fixture();
    for (const pair of receipt.pairs) for (const arm of [pair.baseline, pair.candidate]) Object.assign(arm, change);
    assert.throws(() => validateReceipt(receipt, pr));
  }
});

test('read counts only from typed, successful numerical comparisons', () => {
  assert.equal(measuredCount('text.tsv', summary), 7);
  assert.equal(measuredCount('audio.wav', '10 samples, max 0.00 LSB (16-bit)'), 10);
  assert.equal(measuredCount('frame.png', '2x3, max level diff 0, mean 0.0000, 0 of 18 channel values differ'), 18);
  assert.throws(() => measuredCount('frame.png', '2x3, max level diff 0, mean 0.0000, 0 of 17 channel values differ'));
  assert.throws(() => measuredCount('x.bin', '3 floats, maxAbs 0.00E+000 maxRel 0.00E+000'));
  assert.throws(() => measuredCount('x.safetensors', '2 tensor(s), worst maxAbs 0.00E+000 maxRel 0.00E+000'));
  for (const invalid of ['SKIP', 'identical bytes', summary.replace('7 tokens', '0 tokens'), summary.replace('mismatches 0', 'mismatches 1'),
    summary.replace('0.00E+000', '1.00E-001'), summary.replace('0.00E+000', 'NaN'), '']) {
    assert.throws(() => measuredCount('text.tsv', invalid));
  }
});

test('text needs decoded replies and independent generation on both builds', () => {
  const receipt = fixture();
  receipt.pairs[1].candidate.decode = 'teacher';
  assert.throws(() => validateReceipt(receipt, pr), /independent/);
  receipt.pairs[1].candidate.decode = 'free';
  receipt.pairs[0].baseline.decode = 'teacher';
  assert.throws(() => validateReceipt(receipt, pr), /mode/);
  for (const key of ['generatedSha256', 'generatedBytes', 'decode', 'commandSha256']) {
    const missing = fixture();
    delete missing.pairs[1].baseline[key];
    assert.throws(() => validateReceipt(missing, pr), key);
  }
  const blank = fixture();
  blank.pairs[0].candidate.generatedBytes = 0;
  assert.throws(() => validateReceipt(blank, pr));
});

test('image and audio reports refer to the measured endpoint', () => {
  for (const [required, summary] of [['frame.png', '2x3, max level diff 0, mean 0.0000, 0 of 18 channel values differ'],
    ['clip.wav', '10 samples, max 0.00 LSB (16-bit)']]) {
    const r = fixture();
    r.required = required;
    for (const pair of r.pairs) {
      pair.summary = summary;
      for (const arm of [pair.baseline, pair.candidate]) {
        delete arm.decode;
        arm.generatedSha256 = arm.outputSha256;
      }
    }
    validateReceipt(r, pr);
    r.pairs[0].baseline.generatedSha256 = 'c'.repeat(64);
    assert.throws(() => validateReceipt(r, pr));
  }
});

test('timestamps must identify actual UTC dates, including the precision of a captured manifest', () => {
  const r = fixture();
  for (const invalid of ['2028-02-31T00:00:00Z', '2028-02-29 00:00:00Z', '2028-02-29T24:00:00Z',
    '2028-01-01T01:00:00+01:00', '2028-01-01T00:00:00.00000001Z']) {
    r.pairs[1].candidate.recordedUtc = invalid;
    assert.throws(() => validateReceipt(r, pr));
  }
  r.pairs[1].baseline.recordedUtc = '2028-02-29T00:00:00.1234567Z';
  r.pairs[1].candidate.recordedUtc = '2028-02-29T00:00:00.1234568Z';
  validateReceipt(r, pr);
});

test('fail closed on absent, stale, duplicated or inconsistent evidence', () => {
  for (const mutate of [
    r => { r.version = 0; }, r => { r.evidence = ''; }, r => { r.baseline = r.candidate; },
    r => { r.candidate = 'd'.repeat(40); }, r => { r.modelSha256 = 'd'.repeat(64); }, r => { delete r.inputsSha256; },
    r => { r.required = 'log.txt'; }, r => { r.pairs.pop(); }, r => { r.pairs[1] = r.pairs[0]; },
    r => { r.pairs[1].summary = summary.replace('7 tokens', '8 tokens'); }, r => { r.pairs.reverse(); },
    r => { r.pairs[1].candidate.manifestSha256 = r.pairs[0].baseline.manifestSha256; },
  ]) {
    const r = fixture();
    mutate(r);
    assert.throws(() => validateReceipt(r, pr));
  }
  for (const name of ['baseline', 'candidate']) {
    for (const [key, invalid] of Object.entries({
      commit: null, modelSha256: 'x', inputsSha256: '', backend: 'auto', backendKind: 'unknown', device: 'other',
      settingsSha256: 'd'.repeat(64), commandSettingsSha256: 'b'.repeat(64), outputSha256: 'e'.repeat(64), manifestSha256: null,
      wallMs: 0, peakRamBytes: Infinity, peakVramBytes: -1, recordedUtc: '',
    })) {
      const r = fixture();
      r.pairs[1][name][key] = invalid;
      assert.throws(() => validateReceipt(r, pr), key);
    }
  }
});

test('kernel filenames and hashes must repeat within each CLI revision, including the second candidate', () => {
  const receipt = fixture();
  validateReceipt(receipt, pr);
  assert.equal(kernelDigest({}), hash('[]'));
  const a = {'z.ptx': hash('z'), 'a.ptx': hash('a')};
  const b = {...a, 'a.ptx': hash('replacement')};
  assert.equal(kernelDigest(a), kernelDigest({'a.ptx': a['a.ptx'].toUpperCase(), 'z.ptx': a['z.ptx']}));
  for (const invalid of [null, [], {'a.ptx': null}, {'': hash('data')}, {'a.ptx': 'bad'}])
    assert.throws(() => kernelDigest(invalid));
  for (const pair of receipt.pairs) {
    for (const arm of [pair.baseline, pair.candidate])
      Object.assign(arm, {backend: 'cuda', backendKind: 'cuda', device: 'GPU', peakVramBytes: 1});
    pair.baseline.kernelsSha256 = kernelDigest(a);
    pair.candidate.kernelsSha256 = kernelDigest(b);
  }
  validateReceipt(receipt, pr);
  for (const changed of [undefined, kernelDigest({}), kernelDigest(a), kernelDigest({'renamed.ptx': b['a.ptx'], 'z.ptx': b['z.ptx']})]) {
    receipt.pairs[1].candidate.kernelsSha256 = changed;
    assert.throws(() => validateReceipt(receipt, pr), /kernel inventory for candidate/);
  }
});

test('GPU runs require measured VRAM on every arm', () => {
  const receipt = fixture();
  for (const pair of receipt.pairs)
    for (const arm of [pair.baseline, pair.candidate])
      Object.assign(arm, {backend: 'cuda:1', backendKind: 'cuda', device: 'GPU', kernelsSha256: kernelDigest({'a.ptx': hash('a')})});
  assert.throws(() => validateReceipt(receipt, pr));
  for (const pair of receipt.pairs)
    for (const arm of [pair.baseline, pair.candidate]) arm.peakVramBytes = 100;
  validateReceipt(receipt, pr);
});

test('review binds success to the exact head and invalidates on a baseline advance', () => {
  const statuses = [];
  const publish = (sha, state, description) => statuses.push({sha, context, state, description});
  review(pr, 'true', JSON.stringify(fixture()), () => pr, publish, saved => assert.deepEqual(saved, fixture()));
  assert.deepEqual(statuses.map(s => [s.sha, s.state]), [[candidate, 'pending'], [candidate, 'success']]);
  assert.equal(needsReview(statuses[1], baseline), false);
  assert.equal(needsReview(statuses[1], 'c'.repeat(40)), true);
  assert.equal(needsReview(undefined, baseline), true);
});

test('a receipt must cover every changed path and explain the workload and limits', () => {
  for (const change of [{paths: []}, {paths: ['other.cs']}, {paths: ['path.cs', 'path.cs']}, {paths: [...pr.files, 'other.cs']},
    {exercise: '  '}, {limits: null}, {policy: 'custom'}, {proofSha256: ''}]) {
    const receipt = fixture();
    Object.assign(receipt.coverage, change);
    const states = [];
    assert.throws(() => review(pr, 'true', JSON.stringify(receipt), () => pr, (_, state) => states.push(state), () => {}));
    assert.deepEqual(states, ['pending', 'failure']);
  }
});

test('multiple workloads must cover the whole change and all pass together', () => {
  const a = fixture(), b = fixture();
  b.coverage.paths = ['other.cs'];
  const check = entries => review(pr, 'true', JSON.stringify(entries), () => ({...pr, files: ['other.cs', 'path.cs']}),
    () => {}, () => {});
  assert.throws(() => check([a, b]), /distinct capture manifests/);
  for (const pair of b.pairs)
    for (const arm of [pair.baseline, pair.candidate]) arm.manifestSha256 = 'a' + arm.manifestSha256.slice(1);
  check([a, b]);
  assert.throws(() => check(a), /coverage/);
  assert.throws(() => check([]), /workload/);
  b.pairs.pop();
  assert.throws(() => check([a, b]), /pair count/);
});

test('a device source change needs a matching device workload', () => {
  for (const backend of ['Cuda', 'Vulkan']) {
    const receipt = fixture();
    receipt.coverage.paths = ['src/HartsyInference.' + backend + '/Operation.cs'];
    assert.throws(() => validateReceipt(receipt, pr), /backend coverage/);
    for (const pair of receipt.pairs)
      for (const arm of [pair.baseline, pair.candidate])
        Object.assign(arm, {backend: backend.toLowerCase() + ':0', backendKind: backend.toLowerCase(), device: 'GPU',
          peakVramBytes: 12, kernelsSha256: kernelDigest({kernel: hash('artifact')})});
    validateReceipt(receipt, pr);
    receipt.coverage.paths.push('src/HartsyInference.' + (backend === 'Cuda' ? 'Vulkan' : 'Cuda') + '/Kernel');
    assert.throws(() => validateReceipt(receipt, pr), /backend coverage/);
  }
});

test('failed or stale reviews cannot post success', () => {
  const json = JSON.stringify(fixture());
  for (const [reviewed, input, latest] of [
    ['false', json, pr], ['true', '', pr], ['true', json + ' '.repeat(50000), pr],
    ['true', json, {...pr, head: {sha: 'd'.repeat(40)}}], ['true', json, {...pr, base: {ref: 'main', sha: 'd'.repeat(40)}}],
    ['true', json, {...pr, state: 'closed'}], ['true', json, {...pr, base: {ref: 'other', sha: baseline}}],
  ]) {
    const states = [];
    assert.throws(() => review(pr, reviewed, input, () => latest, (sha, state) => states.push([sha, state]), () => {}));
    assert.deepEqual(states, [[candidate, 'pending'], [candidate, 'failure']]);
  }
});

test('a concurrent main advance cannot leave a late success in place', () => {
  let latest = pr;
  const states = [];
  const publish = (sha, state) => {
    states.push([sha, state]);
    if (state === 'success') latest = {...pr, base: {ref: 'main', sha: 'd'.repeat(40)}};
  };
  assert.throws(() => review(pr, 'true', JSON.stringify(fixture()), () => latest, publish, () => {}), /PR commits/);
  assert.deepEqual(states, [[candidate, 'pending'], [candidate, 'success'], [candidate, 'failure']]);
});

test('stale PR metadata cannot preserve an approval after the actual main ref moves', () => {
  const states = [];
  const publish = (sha, state, description) => states.push({sha, state, description, context});
  const receipt = JSON.stringify(fixture());
  review(pr, 'true', receipt, () => withLiveBase(pr, baseline), publish, () => {});
  const latest = withLiveBase(pr, 'c'.repeat(40));
  assert.equal(needsReview(states.at(-1), latest.base.sha), true);
  assert.throws(() => review(latest, 'true', receipt, () => latest, publish, () => {}), /PR commits/);
  assert.equal(states.at(-1).state, 'failure');
  assert.throws(() => withLiveBase(pr, undefined));
});
