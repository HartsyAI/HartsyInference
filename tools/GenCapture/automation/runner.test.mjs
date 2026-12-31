import assert from 'node:assert/strict';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {compareRunner} from './runner-local.mjs';
import {inklingInputs, inklingModel, inklingSettings} from './inkling2.mjs';
import {deformerCapture} from './deformer.mjs';
import {hash} from './validation.mjs';
import {review, validateReceipt} from './receipt.mjs';

const baseline = 'a'.repeat(40), candidate = 'b'.repeat(40);
const pr = {state: 'open', base: {ref: 'main', sha: baseline}, head: {sha: candidate}};
const modelSha256 = hash('model'), inputsSha256 = hash('input');
const generation = {width: 1, height: 1, replacementSha256: hash('new model'), samples: 16000, rateHz: 16000};

function capture(t, policy, required, outputs, alter = () => {}, options = generation,
  assets = {modelSha256, inputsSha256}) {
  const root = mkdtempSync(path.join(tmpdir(), 'runner-replay-'));
  t.after(() => rmSync(root, {recursive: true}));
  const config = {backend: 'cuda:0', device: 'GPU', settingsSha256: null, ...assets, generation: options};
  function write(n, commit) {
    const dir = path.join(root, String(n));
    mkdirSync(dir);
    const run = {policy, commit, ...config, backendKind: 'cuda', recordedUtc: new Date(1750000000000 + n * 1000).toISOString(),
      peakRamBytes: 200, peakVramBytes: 100, wallMs: 300, binarySha256: hash(commit), runnerSha256: hash('source'), fileHashes: {}};
    const files = {'config.json': config, 'command.json': ['dotnet', 'Runner.dll'], 'trace.log': 'trace ' + config.modelSha256 + n,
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
  const receipt = {version: 2, coverage, evidence: 'run', baseline, candidate, required, modelSha256: config.modelSha256, inputsSha256: config.inputsSha256,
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

test('FLUX.2 must recover the full-frame decode of the same latent under pressure', t => {
  const width = 528, height = 16;
  const full = Buffer.alloc(width * height * 3, 61), tiled = Buffer.alloc(full.length, 63);
  const latent = Buffer.alloc(32 * 4 * width * height / 64);
  latent.writeFloatLE(0.75);
  const outputs = candidate => ({
    'control.rgb': full, 'tiled.rgb': tiled, 'automatic.rgb': candidate ? full : tiled, 'latent.f32': Buffer.from(latent),
    'events.json': {automaticMode: candidate ? 'full' : 'tiled', releasedDenoiser: candidate,
      latentSha256: hash(latent), automaticRgbSha256: hash(candidate ? full : tiled),
      full: {latentSha256: hash(latent), rgbSha256: hash(full), mode: 'full'},
      tiled: {latentSha256: hash(latent), rgbSha256: hash(tiled), mode: 'tiled'},
      elementBytes: 4, bandBytes: 0, requiredBytes: 1688469504, freeBytes: 1.6e9, decodeFreeBytes: candidate ? 3e9 : 1.6e9},
  });
  const replay = (alter, runs = outputs) =>
    capture(t, 'vae-full-frame', 'control.rgb', runs, alter, {width, height});
  const receipt = replay();
  for (const same of [false, true])
    assert.throws(() => replay(undefined, () => outputs(same)), /automatic decode path/);
  assert.throws(() => replay(f => { f['automatic.rgb'] = tiled; }), /references/);
  assert.throws(() => replay(f => { f['tiled.rgb'] = full; }), /references/);
  assert.throws(() => replay(f => { f['tiled.rgb'] = Buffer.alloc(full.length, 64); }), /per-decode/);
  assert.throws(() => replay(f => { f['events.json'].freeBytes = 2e9; }), /pressure/);
  assert.throws(() => replay(f => { f['events.json'].decodeFreeBytes = 1.6e9; }), /pressure/);
  assert.throws(() => replay(f => { f['events.json'].requiredBytes = 2e9; }), /pressure/);
  assert.throws(() => replay(f => { f['events.json'].elementBytes = 2; }), /pressure/);
  assert.throws(() => replay(f => { f['events.json'].bandBytes = -1; }), /workspace settings/);
  replay(undefined, candidate => {
    const files = outputs(candidate);
    Object.assign(files['events.json'], {elementBytes: 2, bandBytes: 33554432, requiredBytes: 1644167168});
    return files;
  });
  assert.throws(() => replay(f => { f['events.json'].releasedDenoiser = false; }), /automatic decode path/);
  assert.throws(() => replay(f => { f['latent.f32'].writeFloatLE(Infinity); }), /finite latent/);
  assert.throws(() => replay(f => { f['latent.f32'].writeFloatLE(0.25); }), /decode latent/);
  for (const key of ['full', 'tiled']) {
    assert.throws(() => replay(f => { f['events.json'][key].latentSha256 = hash('stale'); }), /per-decode/);
    assert.throws(() => replay(f => { f['events.json'][key].mode = 'auto'; }), /per-decode/);
  }
  assert.throws(() => replay(f => {
    f['latent.f32'].writeFloatLE(0.25);
    f['events.json'].latentSha256 = hash(f['latent.f32']);
    f['events.json'].full.latentSha256 = f['events.json'].tiled.latentSha256 = hash(f['latent.f32']);
  }), /repeatable/);
  assert.throws(() => replay(f => { f['latent.f32'] = Buffer.alloc(16); }), /latent size/);
  const altered = structuredClone(receipt);
  altered.pairs[0].baseline.direct.automatic = hash(full);
  assert.throws(() => validateReceipt(altered, pr), /references/);
  for (const [width, height] of [[512, 512], [536, 16]]) {
    const invalid = structuredClone(receipt);
    const arm = invalid.pairs[0].baseline;
    arm.generatedBytes = width * height * 3;
    Object.assign(arm.direct, {width, height, count: arm.generatedBytes, latentBytes: width * height * 2});
    invalid.pairs[0].summary = arm.generatedBytes + ' RGB values, exact';
    assert.throws(() => validateReceipt(invalid, pr), /geometry/);
  }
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

function mapped(t, policy, alter, cacheMb = 0) {
  const trim = policy === 'qwen4-mapped-trim';
  const options = {policy, architecture: 'qwen4exp', qwen4ExpertCacheMb: cacheMb, placement: 'auto',
    context: 8192, greedy: true, temperature: 0, maxTokens: 12, seed: 42,
    enableThinking: false, prefixReuse: true, expected: {cold: 'Paris', warm: 'Rome'}};
  const windowBytes = 2 ** 30;
  const route = {mode: 'Offload', devices: ['cuda:0'], context: 8192, storageBacked: true, cpuExperts: true,
    hostExpertMissesOnly: true, windowBytes, expertBudgetBytes: cacheMb * 2 ** 20, hostBudgetBytes: 0,
    residentBytes: cacheMb * 2 ** 19, pinnedBytes: 0, hostCopyCapBytes: 0, hostCopyBytes: 0,
    gpuRows: cacheMb ? 4 : 0, streamedRows: 0};
  return capture(t, policy, 'turns.json', changed => ({
    'turns.json': {
      cold: {text: 'Paris', rawText: null, decoded: 'Paris', stop: 'Stop', promptTokens: 56, cachedPromptTokens: 0,
        completionTokens: 2, tokenIds: [12, 37]},
      warm: {text: 'Rome', rawText: null, decoded: 'Rome', stop: 'Stop', promptTokens: 81, cachedPromptTokens: 40,
        completionTokens: 1, tokenIds: [13]},
    },
    'events.json': {
      revision: 'build+' + (changed ? candidate : baseline), os: trim ? 'windows' : 'linux', architecture: 'qwen4exp',
      cold: {...route, cpuRows: 48, d2hSyncs: !trim && changed ? 42 : 98},
      warm: {...route, cpuRows: 26, d2hSyncs: 38}, sameModel: true, sameOffload: true, samePrefix: true, naturalFits: true,
      previewFits: !trim, previewHostBytes: trim ? windowBytes / 2 : windowBytes, claimBytes: trim ? windowBytes : 0,
      previewTrims: 0, trims: trim ? [{scannedBytes: 2 * windowBytes, exitedBytes: windowBytes,
        deferredBytes: changed ? windowBytes / 8 : 0, beforeBytes: windowBytes / 2, afterBytes: windowBytes,
        eligibleExperts: 43}] : [],
      unloaded: true, loadedAfter: 0, pendingHost: 0, pendingCommit: 0, pendingCuda: 0,
    },
  }), alter, options);
}

test('Qwen4 compares both retained token sequences, decoded text, natural stops and warm counters', t => {
  const run = alter => mapped(t, 'qwen4-mapped-trim', alter);
  const receipt = run(f => { f['events.json'].prompt = 'private prompt'; });
  assert.doesNotMatch(JSON.stringify(receipt), /Paris|private prompt/);
  assert.throws(() => run(f => { f['turns.json'].cold.tokenIds[1]++; }), /value 1 differs/);
  assert.throws(() => run(f => { f['turns.json'].warm.tokenIds[0]++; }), /value 2 differs/);
  assert.throws(() => run(f => { f['turns.json'].warm.tokenIds = []; }), /generated token IDs/);
  assert.throws(() => run(f => { f['turns.json'].cold.text = 'other'; }), /generated and decoded/);
  assert.throws(() => run(f => { f['turns.json'].warm.decoded = 'other'; }), /generated and decoded/);
  assert.throws(() => run(f => {
    Object.assign(f['turns.json'].cold, {rawText: 'other', decoded: 'other'});
  }), /generated and decoded/);
  assert.throws(() => run(f => { f['turns.json'].warm.decoded += ' '; }), /repeatable/);
  assert.throws(() => run(f => { f['turns.json'].warm.stop = 'Length'; }), /natural stop/);
  assert.throws(() => run(f => { f['turns.json'].warm.cachedPromptTokens = 0; }), /prefix reuse/);
  assert.throws(() => run(f => { f['events.json'].warm.cpuRows++; }), /repeatable/);
  for (const key of ['eventsSha256', 'events', 'warm', 'context', 'maxTokens']) {
    const bad = structuredClone(receipt);
    delete bad.pairs[0].candidate.direct[key];
    assert.throws(() => validateReceipt(bad, pr), key);
  }
});

test('both Qwen4 modes need a live host route, matching placement, measured resources and clean release', t => {
  for (const policy of ['qwen4-mapped-trim', 'qwen4-host-gather']) {
    const receipt = mapped(t, policy);
    for (const key of ['peakRamBytes', 'peakVramBytes', 'wallMs']) {
      const bad = structuredClone(receipt);
      bad.pairs[0].baseline[key] = 0;
      assert.throws(() => validateReceipt(bad, pr), /timing or peak memory/);
    }
    for (const field of ['revision', 'architecture', 'sameModel', 'sameOffload', 'samePrefix', 'naturalFits', 'previewTrims',
      'unloaded', 'loadedAfter', 'pendingCuda', 'pendingCommit', 'pendingHost']) {
      const bad = structuredClone(receipt);
      delete bad.pairs[0].baseline.direct.events[field];
      assert.throws(() => validateReceipt(bad, pr), field);
    }
    for (const change of [{mode: 'Cpu'}, {devices: ['cuda:1']}, {hostExpertMissesOnly: false}, {storageBacked: false},
      {hostCopyCapBytes: 3}, {pinnedBytes: 1}, {residentBytes: 20}, {cpuRows: 0}, {streamedRows: 1}]) {
      const bad = structuredClone(receipt);
      Object.assign(bad.pairs[1].candidate.direct.events.warm, change);
      assert.throws(() => validateReceipt(bad, pr), /mapped placement|host expert execution/);
    }
  }
});

test('only an explicitly budgeted mixed run can report both CPU and GPU rows', t => {
  const receipt = mapped(t, 'qwen4-host-gather', undefined, 512);
  for (const change of [{expertBudgetBytes: 0}, {residentBytes: 0}, {residentBytes: 2 ** 30}, {gpuRows: 0}]) {
    const bad = structuredClone(receipt);
    Object.assign(bad.pairs[1].candidate.direct.events.cold, change);
    assert.throws(() => validateReceipt(bad, pr), /host expert execution/);
  }
  assert.throws(() => mapped(t, 'qwen4-host-gather', f => { f['events.json'].cold.gpuRows++; }), /host expert execution/);
});

test('Windows must measure pressure, working-set exits and candidate-only page deferral within bounds', t => {
  const receipt = mapped(t, 'qwen4-mapped-trim');
  for (const change of [{os: 'linux'}, {previewFits: true}, {claimBytes: 0}, {previewHostBytes: 2 ** 30}, {trims: []}]) {
    const bad = structuredClone(receipt);
    Object.assign(bad.pairs[1].candidate.direct.events, change);
    assert.throws(() => validateReceipt(bad, pr), /pressure/);
  }
  for (const change of [{deferredBytes: 0}, {deferredBytes: 2 ** 31}, {eligibleExperts: 0},
    {exitedBytes: 0}, {exitedBytes: 2 ** 31}, {scannedBytes: 9 * 2 ** 30}, {afterBytes: 0}]) {
    const bad = structuredClone(receipt);
    Object.assign(bad.pairs[1].candidate.direct.events.trims[0], change);
    assert.throws(() => validateReceipt(bad, pr), /mapped/);
  }
  receipt.pairs[0].baseline.direct.events.trims[0].deferredBytes = 1;
  assert.throws(() => validateReceipt(receipt, pr), /deferred pages/);
});

test('Linux must use the host path without trim and reduce readbacks in each pair', t => {
  const run = alter => mapped(t, 'qwen4-host-gather', alter);
  run();
  assert.throws(() => run(f => { f['events.json'].trims.push({}); }), /unpressured/);
  assert.throws(() => run(f => { f['events.json'].claimBytes++; }), /unpressured/);
  assert.throws(() => run(f => { f['events.json'].cold.d2hSyncs = 98; }), /readbacks/);
  assert.throws(() => run(f => { f['events.json'].warm.d2hSyncs++; }), /readbacks/);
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

// Fixed PNG bytes, independent of the host zlib version.
function inkling(t, alter, override = {}) {
  const reference = {
    promptIds: [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 1775, 149884,
      220, 68028, 150196, 220, 68169, 30, 154710, 149899, 149876, 150107, 150130, 13, 200010],
    tokenIds: [200001, 200004, 68872, 200010], text: '42', textStop: 'stop', vision: 'Blue, red.', visionStop: 'stop',
  };
  const trace = Buffer.from('independent reference log');
  const generation = {...inklingSettings, referenceSha256: hash(JSON.stringify(reference)),
    referenceTraceSha256: hash(trace), ...override};
  const assets = {modelSha256: inklingModel, inputsSha256: hash(inklingInputs), settingsSha256: hash('{}')};
  const outputs = candidate => ({
    'blue.png': Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAKAAAAB4CAIAAAD6wG44AAABc0lEQVR4nO3OAQkAMBDEsPNv+qeiFEYhArLt8jV/EJQ/CMofBOUPgvIHQfmD' +
      'oPxBUP4gKH8QlD8Iyh8E5Q+C8gdB+YOg/EFQ/iAofxCUPwjKHwTlD4LyB0H5g6D8QVD+ICh/EJQ/CMofBOUPgvIHQfmDoPxBUP4gKH8QlD8I' +
      'yh8E5Q+C8gdB+YOg/EFQ/iAofxCUPwjKHwTlD4LyB0H5g6D8QVD+ICh/EJQ/CMofBOUPgvIHQfmDoPxBUP4gKH8QlD8Iyh8E5Q+C8gdB+YOg' +
      '/EFQ/iAofxCUPwjKHwTlD4LyB0H5g6D8QVD+ICh/EJQ/CMofBOUPgvIHQfmDoPxBUP4gKH8QlD8Iyh8E5Q+C8gdB+YOg/EFQ/iAofxCUPwjK' +
      'HwTlD4LyB0H5g6D8QVD+ICh/EJQ/CMofBOUPgvIHQfmDoPxBUP4gKH8QlD8Iyh8E5Q+C8gdB+YOg/EFQ/iAofxCUPwjKHwTlD4LyB0H5g6D8' +
      'QUAPq8i5V3KzndQAAAAASUVORK5CYII=', 'base64'),
    'red.png': Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAHgAAAB4CAIAAAC2BqGFAAABRklEQVR4nO3OQQ0AIAADsfk3DS7o40gqoDvb94AfRPhBhB9E+EGEH0T4QYQf' +
      'RPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E' +
      '+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4' +
      'QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhB' +
      'hB9E+EGEH0T4QYQfRPhBhB9E+EGEH0T4QYQfRPhBhB9E+EGEH0RcQ9oLCbz1t3EAAAAASUVORK5CYII=', 'base64'),
    'settings.json': {}, 'inputs.json': Buffer.from(inklingInputs),
    'reference.json': reference, 'reference.log': trace,
    'inkling2.json': {...structuredClone(reference), vision: candidate ? 'blue red' : reference.vision},
    'events.json': candidate ? {mode: 'generate', refusal: null, visionCompletionTokens: 5}
      : {mode: 'replay', refusal: 'Unsupported architecture inkling2_loop', visionCompletionTokens: 7},
  });
  return capture(t, 'inkling2-reference', 'inkling2.json', outputs, alter, generation, assets);
}

test('Inkling 2 requires the approved weights, isolated settings, fixed inputs and frozen llama.cpp evidence', t => {
  inkling(t);
  for (const path of ['red.png', 'blue.png', 'settings.json', 'inputs.json', 'reference.log', 'reference.json'])
    assert.throws(() => inkling(t, files => { files[path] = Buffer.from('other'); }), /Inkling 2/);
  for (const override of [{seed: 2}, {teacherForce: true}, {loops: 1}, {maxTokens: 64}, {speculativeDecode: true},
    {temperature: 0.1}, {enableThinking: true}, {referenceBuild: 'other'}, {referenceBinarySha256: hash('other')},
    {projectorSha256: hash('other')}, {referenceSha256: hash('other')}, {referenceTraceSha256: hash('other')}])
    assert.throws(() => inkling(t, undefined, override), /Inkling 2/);
});

test('Inkling 2 checks every prompt and completion ID, natural stops and ordered colors', t => {
  for (const delta of [{promptIds: [200000]}, {tokenIds: []}, {tokenIds: [200001, 200004, 68872, 200006]},
    {tokenIds: [200001, 200004, 68873, 200010]}, {text: '43'}, {vision: 'red blue'}, {vision: 'blue blue red'},
    {vision: 'blue red green'}, {vision: 'blue'}, {textStop: 'length'}, {visionStop: 'length'}])
    assert.throws(() => inkling(t, files => Object.assign(files['inkling2.json'], delta)), /Inkling 2/);
  assert.throws(() => inkling(t, files => { files['inkling2.json'].vision = 'BLUE RED'; }), /repeatable Inkling/);
  assert.throws(() => inkling(t, files => { files['events.json'].visionCompletionTokens++; }), /repeatable Inkling/);
  assert.throws(() => inkling(t, files => { files['events.json'].refusal = 'out of memory'; }), /architecture refusal/);
  assert.throws(() => inkling(t, files => { files['events.json'].teacherForce = true; }), /generation events/);
});

test('Inkling 2 cannot swap the unsupported baseline and free-generation candidate or substitute a different build', t => {
  const receipt = inkling(t);
  const reject = mutate => {
    const bad = structuredClone(receipt);
    mutate(bad.pairs[0], bad);
    assert.throws(() => validateReceipt(bad, pr));
  };
  reject(p => { p.baseline.direct.refusal = null; });
  reject(p => { p.candidate.direct.mode = 'replay'; });
  reject(p => { p.candidate.direct.refusal = 'unsupported'; });
  reject(p => { p.candidate.direct.visionCompletionTokens = 128; });
  reject(p => { p.candidate.direct.generation.referenceSha256 = hash('other'); });
  reject(p => { p.candidate.direct.rawSha256 = hash('other'); });
  reject(p => { p.candidate.direct.binarySha256 = inklingSettings.referenceBinarySha256; });
  reject(p => { p.candidate.direct.traceSha256 = p.baseline.direct.traceSha256; });
  reject((_, r) => { r.coverage.policy = 'text-cancellation'; });
  for (const key of ['modelSha256', 'inputsSha256', 'settingsSha256', 'generatedSha256', 'backend'])
    reject((_, r) => {
      const other = key === 'backend' ? 'cuda' : hash('other');
      r[key] = other;
      for (const p of r.pairs) for (const arm of [p.baseline, p.candidate]) arm[key] = other;
    });
});

test('MAGI-2 binds both modalities, all frames, repeated tail and the independent prediction', t => {
  const config = {width: 16, height: 16, frames: 6, fps: 25, rateHz: 44100, steps: 1, seed: 42};
  const outputs = candidate => {
    const rgb = Buffer.alloc(16 * 16 * 3 * 6, 10);
    rgb[0] = 2;
    const pcm = Buffer.alloc(10584 * 8);
    pcm.writeFloatLE(0.2);
    pcm.writeFloatLE(-0.1, 4);
    const reference = Buffer.alloc(192 * 4);
    reference.writeFloatLE(1, 64 * 4);
    reference.writeFloatLE(1, 128 * 4);
    const prediction = Buffer.from(reference);
    if (candidate) prediction.writeFloatLE(1.01, 64 * 4);
    return {'frames.rgb': rgb, 'stereo.f32': pcm, 'pytorch.f32': reference, 'prediction.f32': prediction};
  };
  const run = (alter, policy = 'magi2-reference') => capture(t, policy, 'frames.rgb', outputs, alter, config);
  run();
  run(undefined, 'magi2-av');
  assert.throws(() => run(f => { f['frames.rgb'][777]++; }), /differs/);
  assert.throws(() => run(f => { f['frames.rgb'][4607]++; }), /tail/);
  assert.throws(() => run(f => f['stereo.f32'].writeFloatLE(0.3), 'magi2-av'), /repeatable/);
  assert.throws(() => run(f => f['stereo.f32'].writeFloatLE(NaN, 4)), /stereo/);
  assert.throws(() => run(f => { f['stereo.f32'] = f['stereo.f32'].subarray(8); }), /duration/);
  for (const row of [64, 128])
    assert.throws(() => run(f => f['prediction.f32'].writeFloatLE(1.1, row * 4)), /PyTorch/);
  assert.throws(() => run(f => f['prediction.f32'].writeFloatLE(1.02, 64 * 4)), /repeatable/);
  assert.throws(() => run(f => f['prediction.f32'].writeFloatLE(0.1, 112 * 4)), /padding/);
});

// Synthetic channel buffers check the validator only. Real S and M captures are separate workloads.
function deformerFixture() {
  const samples = 176400;
  const plane = samples * 4;
  const stems = Buffer.alloc(24 * plane);
  for (let i = 0; i < 24; i++) stems.writeFloatLE((i + 1) / 32, i * plane);
  const input = stems.subarray(0, 2 * plane);
  const hashes = {modelSha256: '5f714a325c6203063590fa7da1ca8a4fbf872c2c594c7abdf2fd4d68d9068855', inputsSha256: hash(input)};
  const options = {variant: 'deformer_s', rateHz: 44100, channels: 2, frames: samples, overlap: 0.5,
    layout: 'source-channel-sample-f32le', cpuFallback: 'off',
    sources: 'drums bass vocals piano ac_guitar e_guitar wind pitched_perc keys sitar sfx strings'.split(' ')};
  const events = {variant: options.variant, backend: 'cuda:0', setupMs: 40, coldMs: 120, warmMs: 80, cpuFallback: false};
  const files = changed => {
    const revision = changed ? candidate : baseline;
    return {'input.f32': input, 'cold.f32': stems, 'stems.f32': stems,
      'events.json': {...events, ...hashes, revision, binarySha256: hash(revision), coldSha256: hash(stems), warmSha256: hash(stems)}};
  };
  return {files, options, hashes, stems, plane};
}

test('DeFormer checks the final sample and repeats cold and warm stems across both CUDA pairs', t => {
  const {files, options, hashes} = deformerFixture();
  const run = alter => capture(t, 'deformer-stereo', 'stems.f32', files, alter, options, hashes);
  const receipt = run();
  const arm = receipt.pairs[1].candidate;
  assert.equal(arm.direct.count, 4233600);
  assert.equal(arm.generatedBytes, 16934400);
  assert.equal(new Set(arm.direct.planes).size, 24);
  for (const [change, pattern] of [
    [d => { d.planes[23] = d.planes[0]; }, /channel/],
    [d => { d.count--; }, /summary|channel/],
    [d => { d.coldSha256 = hash('unrelated'); }, /channel/],
    [d => { d.generation.variant = 'deformer_m'; }, /checkpoint/],
    [d => { d.events.cpuFallback = true; }, /CUDA/],
    [d => { d.events.revision = baseline; }, /CUDA/],
    [d => { d.events.warmMs = 0; }, /CUDA/],
    [d => { d.events.coldMs = 400; }, /CUDA/],
  ]) {
    const copy = structuredClone(receipt);
    change(copy.pairs[1].candidate.direct);
    assert.throws(() => validateReceipt(copy, pr), pattern);
  }
  assert.throws(() => run(f => {
    const changed = Buffer.from(f['stems.f32']);
    changed.writeFloatLE(-0, changed.length - 4);
    f['stems.f32'] = f['cold.f32'] = changed;
    f['events.json'].coldSha256 = f['events.json'].warmSha256 = hash(changed);
  }), /differs/);
});

test('DeFormer rejects changed input, reordered stems, silent channels, numeric errors and cold drift', () => {
  const {files, options, hashes, stems, plane} = deformerFixture();
  const config = {backend: 'cuda:0', generation: options, ...hashes};
  function check(overrides = {}, settings = config) {
    const all = {...files(false), ...overrides};
    const read = key => Buffer.isBuffer(all[key]) ? all[key] : Buffer.from(JSON.stringify(all[key]));
    deformerCapture(all['stems.f32'], read, settings, baseline, {binarySha256: hash(baseline)});
  }
  assert.throws(() => check({}, {...config, inputsSha256: hash('wrong')}), /input digest/);
  assert.throws(() => check({}, {...config, generation: {...options, sources: [...options.sources].reverse()}}), /order/);
  assert.throws(() => check({'cold.f32': stems.subarray(4)}), /cold and warm/);
  const wrong = Buffer.from(stems);
  const both = data => ({'cold.f32': data, 'stems.f32': data,
    'events.json': {...files(false)['events.json'], coldSha256: hash(data), warmSha256: hash(data)}});
  assert.throws(() => check({'events.json': {...files(false)['events.json'], binarySha256: hash(candidate)}}), /trace/);
  assert.throws(() => check(both(wrong.subarray(0, -4))), /channel length/);
  wrong.writeFloatLE(0, 23 * plane);
  assert.throws(() => check(both(wrong)), /nonempty/);
  wrong.writeFloatLE(0.25, 23 * plane);
  wrong.writeFloatLE(NaN, wrong.length - 4);
  assert.throws(() => check(both(wrong)), /finite/);
  const variant = 'deformer_m';
  const medium = {...config, modelSha256: '90bcc58bb99b35badee981a64f4ead06ebdcf261f164adbf1733e3557a777be3',
    generation: {...options, variant}};
  check({'events.json': {...files(false)['events.json'], variant, modelSha256: medium.modelSha256}}, medium);
});

test('DeFormer review requires both variants on the same input, device and builds', t => {
  const {files, options, hashes, stems, plane} = deformerFixture();
  function workload(modelSha256, variant) {
    const outputs = changed => {
      const f = files(changed);
      f['events.json'].variant = variant;
      f['events.json'].modelSha256 = modelSha256;
      return f;
    };
    return capture(t, 'deformer-stereo', 'stems.f32', outputs, undefined, {...options, variant}, {...hashes, modelSha256});
  }
  const small = workload(hashes.modelSha256, 'deformer_s');
  stems.writeFloatLE(0.25, stems.length - 4);
  const medium = workload('71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae', 'deformer_m');
  const validate = data => {
    const current = () => ({...pr, files: ['path.cs']});
    const states = [];
    review(pr, 'true', JSON.stringify(data), current, (_, state) => states.push(state), () => {});
    assert.deepEqual(states, ['pending', 'success']);
  };
  validate([small, medium]);
  assert.throws(() => validate(small), /one DeFormer/);
  function alter(change) {
    const copy = structuredClone(medium);
    for (const pair of copy.pairs)
      for (const arm of [pair.baseline, pair.candidate]) change(arm, copy);
    return copy;
  }
  assert.throws(() => validate([small, alter((a, r) => {
    a.modelSha256 = r.modelSha256 = hashes.modelSha256;
    a.direct.events.variant = a.direct.generation.variant = 'deformer_s';
  })]), /one DeFormer/);
  assert.throws(() => validate([small, alter((a, r) => { a.inputsSha256 = r.inputsSha256 = hash('different'); })]), /fixture/);
  assert.throws(() => validate([small, alter(a => { a.device = 'other GPU'; })]), /device/);
  assert.throws(() => validate([small, alter(a => { a.direct.runnerSha256 = hash('other'); })]), /harness/);
  assert.throws(() => validate([small, alter(a => { a.direct.binarySha256 = hash('other ' + a.commit); })]), /builds/);
  assert.throws(() => validate([small, alter(a => { a.direct.planes.fill(a.direct.planes[0]); })]), /channel/);
  assert.throws(() => validate([small, alter(a => { a.backend = a.direct.events.backend = 'cuda'; })]), /CUDA/);
  stems.copy(stems, 23 * plane, 0, plane);
  assert.throws(() => workload(hashes.modelSha256, 'deformer_s'), /channel/);
});
