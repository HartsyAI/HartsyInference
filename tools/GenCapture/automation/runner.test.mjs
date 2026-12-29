import assert from 'node:assert/strict';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {compareRunner} from './runner-local.mjs';
import {hash} from './validation.mjs';
import {validateReceipt} from './receipt.mjs';

const baseline = 'a'.repeat(40), candidate = 'b'.repeat(40);
const pr = {state: 'open', base: {ref: 'main', sha: baseline}, head: {sha: candidate}};
const modelSha256 = hash('model'), inputsSha256 = hash('input');
const generation = {width: 1, height: 1, replacementSha256: hash('new model'), samples: 16000, rateHz: 16000};

function capture(t, policy, required, outputs, alter = () => {}) {
  const root = mkdtempSync(path.join(tmpdir(), 'runner-replay-'));
  t.after(() => rmSync(root, {recursive: true}));
  const config = {backend: 'cuda:0', device: 'GPU', settingsSha256: null, modelSha256, inputsSha256, generation};
  function write(n, commit) {
    const dir = path.join(root, String(n));
    mkdirSync(dir);
    const run = {policy, commit, ...config, backendKind: 'cuda', recordedUtc: new Date(1750000000000 + n * 1000).toISOString(),
      peakRamBytes: 200, peakVramBytes: 100, wallMs: 300, binarySha256: hash(commit), runnerSha256: hash('source'), fileHashes: {}};
    const files = {'config.json': config, 'command.json': ['dotnet', 'Runner.dll'], 'trace.log': 'trace ' + n,
      ...outputs(commit === candidate)};
    if (n === 4) alter(files, run);
    for (const [name, data] of Object.entries(files)) {
      const bytes = Buffer.isBuffer(data) ? data : JSON.stringify(data);
      run.fileHashes[name] = hash(bytes);
      writeFileSync(path.join(dir, name), bytes);
    }
    writeFileSync(path.join(dir, 'run.json'), JSON.stringify(run));
    return dir;
  }
  const pair = n => compareRunner(write(n, baseline), write(n + 1, candidate), policy, required);
  const coverage = {policy, exercise: 'Generate and compare', limits: 'One GPU', paths: ['path.cs'], proofSha256: hash('evidence')};
  const receipt = {version: 2, coverage, evidence: 'run', baseline, candidate, required, modelSha256, inputsSha256,
    pairs: [pair(1), pair(3)]};
  validateReceipt(receipt, pr);
  return receipt;
}

const pixel = Buffer.from([0, 1, 2]), other = Buffer.from([3, 4, 5]);
const images = {'control.rgb': pixel, 'recovered-1.rgb': pixel, 'recovered-2.rgb': pixel};
const sweep = changed => ({...images, 'events.json': [1, 2].map(cycle => ({
  cycle, before: 7, after: changed ? 0 : 7, staleMarker: !changed, deviceRetained: true, weights: 0, WeightBytes: 0, ActivationBytes: 0,
}))});
const recovery = changed => ({...images, 'events.json': [1, 2].map(cycle => ({
  cycle, heldCount: 1, heldResident: changed, releasedCount: changed ? 0 : 1, releasedResident: false, samePipeline: !changed,
  samePixels: true, reportedWeightsMB: 0, reportedActivationsMB: 0,
}))});

test('a direct image comparison binds the workload and build and checks every RGB value', t => {
  const run = alter => capture(t, 'image-repeat', 'control.rgb', () => images, alter);
  const receipt = run();
  assert.throws(() => run(files => { files['control.rgb'] = other; }), /value 0 differs/);
  assert.throws(() => run(files => { files['control.rgb'] = Buffer.alloc(3); }), /RGB/);
  assert.throws(() => run(files => { files['recovered-1.rgb'] = other; }), /decoded retries/);
  for (const key of ['traceSha256', 'rawSha256', 'binarySha256', 'runnerSha256', 'count', 'width', 'retry2']) {
    const bad = structuredClone(receipt);
    delete bad.pairs[0].candidate.direct[key];
    assert.throws(() => validateReceipt(bad, pr), key);
  }
  for (const key of ['binarySha256', 'traceSha256']) {
    const bad = structuredClone(receipt);
    bad.pairs[0].candidate.direct[key] = bad.pairs[0].baseline.direct[key];
    assert.throws(() => validateReceipt(bad, pr));
  }
  assert.throws(() => run(files => { files['config.json'] = {...files['config.json'], generation: {...generation, steps: 3}}; }),
    /settings and device/);
  assert.throws(() => run(files => { files['command.json'].push('--seed', '13'); }), /settings and device/);
});

test('both recovery cycles must reproduce the defect on main and correct it on the head', t => {
  for (const [policy, outputs] of [['device-sweep', sweep], ['lease-recovery', recovery]]) {
    capture(t, policy, 'control.rgb', outputs);
    for (const same of [false, true]) assert.throws(() => capture(t, policy, 'control.rgb', () => outputs(same)), /cycle/);
    assert.throws(() => capture(t, policy, 'control.rgb', outputs, files => files['events.json'].pop()), /cycles/);
  }
});

test('checkpoint replacement needs both original and fresh replacement references', t => {
  const outputs = changed => ({'original.rgb': pixel, 'repeat.rgb': pixel, 'replaced.rgb': changed ? other : pixel, 'reference.rgb': other});
  const run = alter => capture(t, 'checkpoint-replacement', 'original.rgb', outputs, alter);
  run();
  for (const key of ['reference.rgb', 'replaced.rgb']) assert.throws(() => run(files => { files[key] = pixel; }), /reference/);
});

test('text cancellation includes real decoded replies, every score, lease state and idle capacity', t => {
  const reply = {Text: 'Paris', PromptTokens: 2, CompletionTokens: 1};
  const score = {TokenId: 3, TopTokenId: 3, LogProb: -0.2, TopLogProb: -0.2};
  const outputs = changed => ({'reply.json': {
    revision: 'build+' + (changed ? candidate : baseline), control: {...reply, TokenIds: [3]}, next: reply,
    scored: {...reply, TokenScores: [{...score}]}, serialReached: true, serialError: 'cancelled', canceled: 'cancelled',
    callbacks: 0, finishedWhileLeased: changed, swapCanceled: true, prefilled: changed ? 0 : 2, sameWorker: true,
    HasLeases: false, ActiveCount: 0, QueuedCount: 0, capacity: {Active: 0, Queued: 0, KvPagesFree: 8, KvPagesTotal: 8},
  }});
  const run = alter => capture(t, 'text-cancellation', 'reply.json', outputs, alter);
  run();
  assert.throws(() => run(files => { files['reply.json'].prefilled = 2; }), /cancellation/);
  assert.throws(() => run(files => { files['reply.json'].control.Text = ''; }), /retry/);
  assert.throws(() => run(files => { files['reply.json'].next = {...reply, TokenIds: [5]}; }), /reply token IDs/);
  assert.throws(() => run(files => { files['reply.json'].scored.TokenScores[0].LogProb = null; }), /probability/);
  assert.throws(() => run(files => {
    Object.assign(files['reply.json'].scored.TokenScores[0], {LogProb: -0.1, TopLogProb: -0.1});
  }), /differs/);
});

test('timed words must be aligned, nonempty and within the source audio', t => {
  const transcript = () => ({'transcript.json': {Text: 'Hi', Words: [{Text: 'Hi', Start: 0, End: 0.5}], AlignmentError: null, Unaligned: []}});
  const run = outputs => capture(t, 'timed-transcript', 'transcript.json', outputs);
  run(transcript);
  for (const End of [0, 1.1, null]) assert.throws(() => run(() => {
    const files = transcript();
    files['transcript.json'].Words[0].End = End;
    return files;
  }));
});

test('occupancy is a complete signed output volume, every logit must be finite and identical', t => {
  const voxels = Buffer.alloc(64 ** 3 * 4);
  voxels.writeFloatLE(-1);
  voxels.writeFloatLE(2, 4);
  const run = alter => capture(t, 'occupancy-volume', 'occupancy.f32', () => ({'occupancy.f32': Buffer.from(voxels)}), alter);
  run();
  assert.throws(() => run(files => files['occupancy.f32'].writeFloatLE(NaN, 40)), /finite/);
  assert.throws(() => run(files => files['occupancy.f32'].writeFloatLE(0.25, 40)), /value 10/);
  voxels.fill(0);
  assert.throws(run, /signed/);
});
