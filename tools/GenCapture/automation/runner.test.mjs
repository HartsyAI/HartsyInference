import assert from 'node:assert/strict';
import {mkdirSync, mkdtempSync, rmSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {compareRunner} from './runner-local.mjs';
import {inklingInputs, inklingModel, inklingSettings} from './inkling2.mjs';
import {question, qwen35Model} from './qwen35.mjs';
import {hash} from './validation.mjs';
import {validateReceipt} from './receipt.mjs';

const baseline = 'a'.repeat(40), candidate = 'b'.repeat(40);
const pr = {state: 'open', base: {ref: 'main', sha: baseline}, head: {sha: candidate}};
const modelSha256 = hash('model'), inputsSha256 = hash('input');
const generation = {width: 1, height: 1, replacementSha256: hash('new model'), samples: 16000, rateHz: 16000};

function capture(t, policy, required, outputs, alter = () => {}, options = generation, defaults = {}) {
  const root = mkdtempSync(path.join(tmpdir(), 'runner-replay-'));
  t.after(() => rmSync(root, {recursive: true}));
  const {backend = 'cuda:0', backendKind = 'cuda', device = 'GPU', peakVramBytes = 100,
    modelSha256: model = modelSha256, inputsSha256: inputs = inputsSha256} = defaults;
  const config = {backend, device, settingsSha256: defaults.settingsSha256 ?? null,
    modelSha256: model, inputsSha256: inputs, generation: options};
  function write(n, commit) {
    const dir = path.join(root, String(n));
    mkdirSync(dir);
    const run = {policy, commit, ...config, backendKind, recordedUtc: new Date(1750000000000 + n * 1000).toISOString(),
      peakRamBytes: 200, peakVramBytes, wallMs: 300, binarySha256: hash(commit), runnerSha256: hash('source'), fileHashes: {}};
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
  const coverage = {policy, exercise: 'Generate and compare', limits: backendKind === 'cpu' ? 'CPU only' : 'One GPU',
    paths: ['path.cs'], proofSha256: hash('evidence')};
  const receipt = {version: 2, coverage, evidence: 'run', baseline, candidate, required, modelSha256: model, inputsSha256: inputs,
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

const nanoVisionGeneration = {policy: 'mistral5-vision', promptIds: [1, 2599, 9056, 1398, 10188, 1460],
  prompt: 'Left and right colors?', width: 56, height: 28, threads: 2, temperature: 0, greedy: true,
  seed: 1, effort: 50, maxTokens: 96, textMaxTokens: 2, ramGiB: 20, reserveGiB: 2};
const nanoVisionModel = 'c8683430934445e41983ceca13ed79dc3cf7a6609dee539b9b6fb51bdaf517ea';
const nanoVisionRefusal = 'Mistral 5 preview accepts text turns without images or tools.';
const nanoVisionReply = 'Left: red. Right: blue.';
const nanoVisionInput = Buffer.alloc(56 * 28 * 3);
for (let pixelIndex = 0; pixelIndex < 56 * 28; pixelIndex++) {
  nanoVisionInput[pixelIndex * 3 + (pixelIndex % 56 < 28 ? 0 : 2)] = 255;
}

// In-memory policy fixtures only. Generation evidence is captured by the separate runner.
function nanoVision(t, alter, outputs = nanoVisionOutputs, input = nanoVisionInput, options = nanoVisionGeneration) {
  return capture(t, 'mistral5-vision', 'vision.json', changed => ({
    'input.rgb': Buffer.from(input), 'settings.json': {}, ...outputs(changed),
  }), alter, options, {
    backend: 'cpu', backendKind: 'cpu', device: 'CPU', peakVramBytes: null,
    modelSha256: nanoVisionModel, inputsSha256: hash(input), settingsSha256: hash('{}'),
  });
}

function nanoVisionOutputs(changed) {
  return {
    'events.json': {revision: changed ? candidate : baseline, sameEngine: true, initial: 'widened',
      after: changed ? 'mapped' : 'widened', sameDecoder: !changed, unloaded: true},
    'vision.json': {
      text: {Text: ' Paris.', PromptTokens: 6, CompletionTokens: 2, CachedPromptTokens: 0, Stop: 'Length',
        TokenScores: [
          {TokenId: 13125, TopTokenId: 13125, LogProb: -0.2959185, TopLogProb: -0.2959185},
          {TokenId: 1046, TopTokenId: 1046, LogProb: -0.8751571, TopLogProb: -0.8751571},
        ]},
      image: changed
        ? {Text: nanoVisionReply, Stop: 'Stop', PromptTokens: 23, CompletionTokens: 76, CachedPromptTokens: 0}
        : {error: 'NotSupportedException', message: nanoVisionRefusal},
    },
  };
}

test('Mistral 5 rejects memory overrides even when all four runs agree', t => {
  for (const extra of [{alwaysFreeMemory: false}, {retention: 'keep'}]) {
    const options = {...nanoVisionGeneration, ...extra};
    assert.throws(() => nanoVision(t, undefined, undefined, undefined, options), /Nano text and image generation settings/);
  }
});

test('Mistral 5 binds the empty settings file to the capture and receipt', t => {
  assert.throws(() => nanoVision(t, files => { delete files['settings.json']; }), /settings\.json/);
  assert.throws(() => nanoVision(t, undefined, changed => ({
    ...nanoVisionOutputs(changed), 'settings.json': {alwaysFreeMemory: false},
  })), /Nano settings/);
  const receipt = nanoVision(t);
  for (const pair of receipt.pairs) {
    pair.baseline.settingsSha256 = pair.candidate.settingsSha256 = hash('{"retention":"keep"}');
  }
  assert.throws(() => validateReceipt(receipt, pr), /Nano settings/);
});

test('Mistral 5 compares scored text, the exact main refusal and the mapped image reply', t => {
  const receipt = nanoVision(t);
  assert.equal(receipt.modelSha256, nanoVisionModel);
  assert.equal(receipt.inputsSha256, '23ee39c991ad62a2ee3817e192bc649201119eac1912dc8ae5339373d82a3815');
  for (const pair of receipt.pairs) {
    assert.deepEqual(pair.baseline.direct.events, nanoVisionOutputs(false)['events.json']);
    assert.deepEqual(pair.candidate.direct.events, nanoVisionOutputs(true)['events.json']);
    assert.equal(pair.baseline.direct.imageSha256, hash(nanoVisionRefusal));
    assert.equal(pair.candidate.direct.imageSha256, hash(nanoVisionReply));
    assert.equal(pair.baseline.direct.imageTokens, 0);
    assert.equal(pair.candidate.direct.imageTokens, 76);
  }
});

test('Mistral 5 rejects incorrect source pixels, scored text, refusal, reply and cache transitions', t => {
  const wrongInput = Buffer.from(nanoVisionInput);
  wrongInput[0] = 254;
  assert.throws(() => nanoVision(t, undefined, undefined, wrongInput));
  assert.throws(() => nanoVision(t, files => { files['vision.json'].text.TokenScores[0].TopTokenId++; }));
  assert.throws(() => nanoVision(t, files => { files['vision.json'].text.TokenScores[1].LogProb -= 0.1; }));
  assert.throws(() => nanoVision(t, files => { files['vision.json'].text.TokenIds = [5, 6]; }));
  assert.throws(() => nanoVision(t, files => { files['vision.json'].text.error = 'failed'; }));
  for (const change of [{Text: 'Left: blue. Right: red.'}, {Stop: 'Length'}, {CompletionTokens: 0},
    {CompletionTokens: 96}, {CachedPromptTokens: 1}, {PromptTokens: 22}]) {
    assert.throws(() => nanoVision(t, files => Object.assign(files['vision.json'].image, change)));
  }
  for (const change of [{initial: 'mapped'}, {after: 'widened'}, {sameEngine: false}, {sameDecoder: true}, {unloaded: false}]) {
    assert.throws(() => nanoVision(t, files => Object.assign(files['events.json'], change)));
  }
  assert.throws(() => nanoVision(t, undefined, changed => {
    const files = nanoVisionOutputs(changed);
    if (!changed) files['vision.json'].image.message += ' ';
    return files;
  }));
});

test('Mistral 5 requires repeatable image token counts and validates receipt claims', t => {
  assert.throws(() => nanoVision(t, files => { files['vision.json'].image.CompletionTokens = 77; }));
  assert.throws(() => nanoVision(t, undefined, changed => {
    const files = nanoVisionOutputs(changed);
    if (changed) files['vision.json'].image.CompletionTokens = 1;
    return files;
  }));
  const receipt = nanoVision(t);
  const sameWrongCount = structuredClone(receipt);
  for (const pair of sameWrongCount.pairs) pair.candidate.direct.imageTokens = 77;
  assert.throws(() => validateReceipt(sameWrongCount, pr));
  for (const change of [{imageTokens: 77}, {imageTokens: 0}, {imageTokens: 96}, {imageSha256: hash('different answer')}]) {
    const bad = structuredClone(receipt);
    Object.assign(bad.pairs[1].candidate.direct, change);
    assert.throws(() => validateReceipt(bad, pr));
  }
  const bad = structuredClone(receipt);
  bad.pairs[1].baseline.direct.imageSha256 = hash(nanoVisionReply);
  assert.throws(() => validateReceipt(bad, pr));
});

// These independent synthetic records exercise the wire format only. No model runs in CI.
const mtpSettings = {policy: 'mistral5-mtp', threads: 2, greedy: true, temperature: 0, seed: null, maxTokens: 5,
  capacity: 6, maxChunk: 4, projection: 'widened', ramBytes: 21474836480, draftReserveBytes: 3221225472,
  snapshotBudgetBytes: 126615552,
  paramsSha256: '71eac6d54e6636845b090254b840e7950992e0be5ff4a0fe0ef5e8fa03b4a297',
  tokenizerSha256: '27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c'};

function nanoMtp(t, alter, changeAll = () => {}, options = mtpSettings) {
  const config = {backend: 'cpu', device: 'CPU', settingsSha256: hash('{}'), modelSha256: nanoVisionModel,
    inputsSha256: hash('[1,21424]'), generation: options};
  const digest = value => hash(JSON.stringify(value));
  let n = 0;
  return capture(t, 'mistral5-mtp', 'mtp.json', changed => {
    const revision = changed ? candidate : baseline;
    const output = {tokenIds: [1266, 48075, 1376, 9757, 2615], text: '\n\nReady to continue your'};
    const events = {revision, mode: changed ? 'mtp' : 'eager', targetNeedBytes: 17117295240,
      prefilled: 2, draftPrimed: changed ? 1 : null, firstToken: 1266,
      emittedPerRound: changed ? [1, 2, 1] : [1, 1, 1, 1],
      targetLengths: changed ? [3, 5, 6] : [3, 4, 5, 6], draftLengths: changed ? [2, 4, 5] : null};
    const timing = {hashUs: 10500, loadUs: 8000, prefillUs: 5000, primeUs: changed ? 950 : 0,
      roundUs: changed ? [3100, 4000, 3000] : [3000, 3100, 3000, 2900]};
    const files = {'prompt.json': [1, 21424], 'settings.json': {}, 'events.json': events, 'mtp.json': output};
    changeAll(files, timing, changed);
    files['trace.log'] = {revision, recordedUtc: new Date(1750000000000 + ++n * 1000).toISOString(),
      runnerSha256: hash('source'), binarySha256: hash(revision), commandSha256: digest(['dotnet', 'Runner.dll']),
      configSha256: digest(config), eventsSha256: digest(events), outputSha256: digest(output), timing};
    return files;
  }, alter, options, {...config, backendKind: 'cpu', peakVramBytes: null});
}

test('Nano MTP checks independent greedy IDs, decoded bytes and the shifted committed cursors', t => {
  const receipt = nanoMtp(t);
  for (const {baseline: a, candidate: b} of receipt.pairs) {
    assert.equal(a.direct.count, 5);
    assert.equal(a.outputSha256, hash('[1266,48075,1376,9757,2615]'));
    assert.equal(b.generatedSha256, hash('\n\nReady to continue your'));
    assert.deepEqual(a.direct.events.targetLengths, [3, 4, 5, 6]);
    assert.deepEqual(b.direct.events.draftLengths, [2, 4, 5]);
    assert.notEqual(a.direct.eventsSha256, b.direct.eventsSha256);
    assert.notEqual(a.direct.traceSha256, b.direct.traceSha256);
  }
  assert.ok(Buffer.byteLength(JSON.stringify(receipt)) <= 48000);
});

test('Nano MTP rejects matching bad inputs, extra settings and identical wrong generations', t => {
  for (const change of [{threads: 1}, {projection: 'mapped'}, {draft: true}, {tokenizerSha256: hash('other')},
    {snapshotBudgetBytes: 0}, {seed: 1}, {capacity: 7}, {maxChunk: 1}])
    assert.throws(() => nanoMtp(t, undefined, undefined, {...mtpSettings, ...change}), /CPU inputs and configuration/);
  for (const alter of [
    f => { f['prompt.json'][1]++; },
    f => { f['settings.json'].retention = true; },
    f => { f['mtp.json'].tokenIds[4]++; },
    f => { f['mtp.json'].tokenIds.pop(); },
    f => { f['mtp.json'].text = 'Ready to continue your'; },
    f => { f['mtp.json'].teacherForced = true; },
  ]) assert.throws(() => nanoMtp(t, undefined, alter), /Nano MTP/);
});

test('Nano MTP rejects fallback, incorrect advancement and incomplete or implausible traces', t => {
  for (const change of [{mode: 'eager'}, {revision: baseline}, {prefilled: 1}, {draftPrimed: 2},
    {targetNeedBytes: 1}, {firstToken: 1267}, {emittedPerRound: [1, 1, 1, 1]}, {targetLengths: [3, 4, 6]},
    {draftLengths: [2, 4, 6]}, {draftLengths: null}, {bypass: true}])
    assert.throws(() => nanoMtp(t, undefined, (files, _, b) => {
      if (b) Object.assign(files['events.json'], change);
    }), /execution path/);
  assert.throws(() => nanoMtp(t, undefined, (f, _, b) => { if (!b) f['events.json'].draftPrimed = 0; }), /execution path/);
  for (const change of [{primeUs: 0}, {hashUs: -1}, {loadUs: 1.5}, {roundUs: [1, 2]}, {roundUs: [1, 2, 0]},
    {prefillUs: 300000}, {roundUs: [Number.MAX_SAFE_INTEGER, 1, 1]}])
    assert.throws(() => nanoMtp(t, undefined, (_, timing, b) => { if (b) Object.assign(timing, change); }), /Nano MTP/);
  assert.throws(() => nanoMtp(t, f => { delete f['events.json']; }), /events\.json/);
  assert.throws(() => nanoMtp(t, f => { f['trace.log'].eventsSha256 = hash('other'); }), /trace binding/);
  assert.throws(() => nanoMtp(t, f => { f['command.json'].push('--draft'); }), /trace binding/);
});

test('Nano MTP review independently binds the fixed result, traces and both execution roles', t => {
  const good = nanoMtp(t);
  for (const change of [
    a => { a.direct.events.mode = 'eager'; },
    a => { a.direct.events.targetLengths[1]--; },
    a => { a.direct.events.draftLengths[2]++; },
    a => { a.direct.eventsSha256 = hash('other'); },
    a => { a.direct.timing.roundUs[0]++; },
    a => { a.direct.traceSha256 = hash('other'); },
    a => { a.direct.rawSha256 = hash('other'); },
    a => { a.generatedSha256 = hash('different text'); },
    a => { a.outputSha256 = hash('wrong IDs'); },
    a => { a.commandSettingsSha256 = hash('other'); },
    a => { a.settingsSha256 = null; },
    a => { a.backend = a.backendKind = 'cuda'; a.peakVramBytes = 50; },
  ]) {
    const bad = structuredClone(good);
    for (const pair of bad.pairs) change(pair.candidate);
    assert.throws(() => validateReceipt(bad, pr), /Nano MTP/);
  }
  const reversed = structuredClone(good);
  reversed.pairs[0].baseline.direct.events = reversed.pairs[0].candidate.direct.events;
  assert.throws(() => validateReceipt(reversed, pr), /execution path/);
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

test('Qwen3.5 Q8 requires identical free answers and proof of the constrained CUDA route', t => {
  const policy = 'qwen35-eager-q8';
  const run = alter => capture(t, policy, 'qwen35.json', changed => ({
    'input.txt': Buffer.from(question), 'settings.json': {},
    'qwen35.json': {text: 'Paris', decoded: 'Paris', tokenIds: [123], stop: 'Stop', promptTokens: 24, completionTokens: 1},
    'events.json': {revision: changed ? candidate : baseline, backend: 'cuda:0', architecture: 'qwen35',
      fullBytes: 10 * 2 ** 30, constrainedFits: changed, loadedBytes: (changed ? 8 : 10) * 2 ** 30,
      eager: changed, packedBytes: changed ? 248320 * 2560 * 4 : 0},
  }), alter, {policy, placement: 'auto', graphDecode: null, temperature: 0, seed: 1, maxTokens: 32,
    enableThinking: false, teacherForce: false, capBytes: 9 * 2 ** 30}, {modelSha256: qwen35Model, inputsSha256: hash(question), settingsSha256: hash('{}')});
  const receipt = run();
  for (const path of ['input.txt', 'settings.json'])
    assert.throws(() => run(f => { f[path] = Buffer.from('other'); }), /input and settings/);
  assert.throws(() => run(f => { f['qwen35.json'].tokenIds[0]++; }), /value 0 differs/);
  for (const change of [{decoded: 'Rome'}, {stop: 'Length'}, {tokenIds: []}, {tokenIds: [-1]}])
    assert.throws(() => run(f => Object.assign(f['qwen35.json'], change)), /free reply/);
  for (const change of [{eager: false}, {backend: 'cpu'}, {packedBytes: 0}, {revision: baseline},
    {fullBytes: 8 * 2 ** 30}, {loadedBytes: 10 * 2 ** 30}, {constrainedFits: false}])
    assert.throws(() => run(f => Object.assign(f['events.json'], change)), /Qwen3.5/);
  receipt.pairs[0].baseline.direct.route.constrainedFits = true;
  assert.throws(() => validateReceipt(receipt, pr), /constrained placement/);
});
