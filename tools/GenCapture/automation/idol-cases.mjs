import assert from 'node:assert/strict';
import test from 'node:test';
import {idolCapture} from './idol.mjs';
import {validateReceipt} from './receipt.mjs';
import {hash} from './validation.mjs';

const policy = 'idol-turbo-ply', required = 'idol-turbo-0001.ply';
const generation = {model: 'idol-turbo', seed: 41, steps: 5, splatCount: 262144, frame: 'Native', framing: 'Object',
  renderer: 'gsplat1.5.3', width: 512, height: 512, yaws: [0, 90, 180, 270], up: '-Y', elevation: 15, fov: 45, background: 'white'};
const properties = 'x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3'.split(' ');
const stride = properties.length * 4;
const previews = ['yaw000.rgb', 'yaw090.rgb', 'yaw180.rgb', 'yaw270.rgb'];

// Match MeshMetadata.SetPly and PlyWriter.WriteSplats, including the escaped plus in the generator.
function header(commit) {
  const override = value => ({value, source: 'UserOverride'});
  const metadata = JSON.stringify({generator: 'HartsyInference 2.0.0-alpha.575+' + commit, model: 'idol-turbo', seed: 41,
    frame: 'Native', settings: {Steps: override('5'), Seed: override('41'), SplatCount: override('262144'),
      Framing: {value: 'Object', source: 'RecipeDefault'}}}).replace('+', '\\u002B');
  const bytes = Buffer.from(['ply', 'format binary_little_endian 1.0', 'comment hartsyinference ' + metadata,
    'comment HartsyInference.ThreeD', 'element vertex 262144', ...properties.map(p => 'property float ' + p),
    'end_header', ''].join('\n'));
  assert.equal(bytes.length, 828);
  return bytes;
}

function fixture(commit) {
  const prefix = header(commit);
  const ply = Buffer.alloc(prefix.length + generation.splatCount * stride);
  prefix.copy(ply);
  const tetrahedron = Buffer.alloc(4 * stride);
  for (let i = 0; i < 4; i++) {
    const row = [i === 1 ? 0.2 : 0, i === 2 ? 0.3 : 0, i === 3 ? 0.4 : 0, 0, 0, 0,
      -1.25, -0.5, 0.25, 1, -4, -4, -4, 1, 0, 0, 0];
    row.forEach((value, j) => tetrahedron.writeFloatLE(value, i * stride + j * 4));
  }
  ply.fill(tetrahedron, prefix.length);
  const views = {};
  previews.forEach((name, i) => {
    views[name] = Buffer.alloc(512 * 512 * 3, 255);
    views[name].fill(32 + i, 3 * 512 * 200, 3 * 512 * 240);
  });
  return {ply, views, payload: ply.subarray(prefix.length)};
}

export function idolCases(capture, pr) {
  test('Idol requires the native header, source revision, entire vertex table and fixed render settings', () => {
    const {ply, views, payload} = fixture(pr.base.sha);
    const read = name => views[name];
    const parse = (data = ply, settings = generation, commit = pr.base.sha) =>
      idolCapture(data, read, settings, {}, commit);
    assert.ok(parse().values.equals(payload));
    assert.throws(() => parse(ply, generation, pr.head.sha), /Idol/);
    assert.throws(() => parse(ply.subarray(0, -1)), /Idol/);
    for (const [from, to] of [['float rot_3', 'float rot_2'], ['vertex 262144', 'vertex 262143'],
      ['"seed":41', '"seed":42'], ['RecipeDefault', 'WrongDefault!'], ['\\u002B', '\\u002b']]) {
      const offset = ply.indexOf(from);
      assert.ok(offset > 0);
      ply.write(to, offset);
      assert.throws(() => parse(), /Idol/, from);
      ply.write(from, offset);
    }
    for (const change of [{steps: 4}, {seed: 42}, {renderer: 'other'}, {yaws: [0, 90, 270, 180]}, {up: '+Z'}, {width: 256}, {extra: 1}])
      assert.throws(() => parse(ply, {...generation, ...change}), /Idol settings/);
  });

  test('Idol rejects malformed attributes through the last vertex and degenerate geometry', () => {
    const {ply, views, payload} = fixture(pr.base.sha);
    const parse = () => idolCapture(ply, name => views[name], generation, {}, pr.base.sha);
    for (const [field, value, error] of [['rot_3', NaN, /Idol finite/], ['nx', 1, /Idol normal/],
      ['scale_2', -100, /Idol scale/], ['opacity', 20, /Idol opacity/], ['rot_0', 0, /Idol rotation/]]) {
      const offset = (field === 'rot_3' ? payload.length - stride : 0) + 4 * properties.indexOf(field);
      const original = payload.readFloatLE(offset);
      payload.writeFloatLE(value, offset);
      assert.throws(parse, error);
      payload.writeFloatLE(original, offset);
    }
    // A tilted plane still has a nonzero span along all three axes.
    const plane = Buffer.from(payload.subarray(0, 4 * stride));
    for (let i = 0; i < 4; i++) plane.writeFloatLE(plane.readFloatLE(i * stride), i * stride + 8);
    payload.fill(plane);
    assert.throws(parse, /Idol geometry/);
    // All four centres satisfy z = x + y. The tiny third point loses precision
    // when subtracting the first centre in double precision.
    const delta = 2 ** -55;
    const centres = [[0.25, 0.25, 0.5], [0, 0, 0], [delta, 0, delta], [0.25, 0, 0.25]];
    centres.forEach((xyz, i) => xyz.forEach((value, j) => plane.writeFloatLE(value, i * stride + j * 4)));
    payload.fill(plane);
    assert.throws(parse, /Idol geometry/);
    // One out-of-plane centre at the end is sufficient, even one float32 step from zero.
    payload.writeFloatLE(0, payload.length - stride);
    payload.writeFloatLE(2 ** -149, payload.length - stride + 8);
    assert.ok(parse().values.equals(payload));
  });

  test('Idol validates each RGB raster independently of its file digest', () => {
    const {ply, views} = fixture(pr.base.sha);
    const parse = (name, pixels) => idolCapture(ply, file => file === name ? pixels : views[file], generation, {}, pr.base.sha);
    for (const name of previews)
      assert.throws(() => parse(name, views[name].subarray(1)), /Idol preview/);
    assert.throws(() => parse('yaw090.rgb', views['yaw180.rgb']), /Idol preview/);
    assert.throws(() => parse('yaw000.rgb', Buffer.alloc(512 * 512 * 3, 255)), /Idol preview/);
  });

  test('Idol runner compares every payload byte and all four views across two builds and both repeats', t => {
    const {ply, views, payload} = fixture(pr.base.sha);
    // The shared fixture writes each arm synchronously, so one full-size PLY buffer suffices.
    const outputs = changed => {
      header(changed ? pr.head.sha : pr.base.sha).copy(ply);
      return {[required]: ply, ...views};
    };
    const receipt = capture(t, policy, required, outputs, undefined, generation);
    const {baseline, candidate} = receipt.pairs[0];
    assert.notEqual(baseline.direct.rawSha256, candidate.direct.rawSha256);
    assert.equal(baseline.direct.headerSha256, candidate.direct.headerSha256);
    assert.equal(candidate.direct.rawSha256, hash(ply));
    assert.equal(candidate.direct.payloadSha256, hash(payload));
    assert.equal(candidate.generatedBytes, payload.length);
    assert.equal(candidate.outputSha256, candidate.direct.payloadSha256);
    assert.deepEqual(candidate.direct.views, previews.map(name => hash(views[name])));

    const reject = change => {
      const bad = structuredClone(receipt);
      const arm = bad.pairs[1].candidate;
      change(arm.direct, arm, bad);
      assert.throws(() => validateReceipt(bad, pr), /Idol|repeatable|revision|runner policy/);
    };
    reject((d, arm) => { arm.commit = pr.base.sha; });
    reject((d, arm, bad) => { bad.required = 'other.ply'; });
    reject((d, arm) => { Object.assign(arm, {backend: 'cpu', backendKind: 'cpu', peakVramBytes: null}); });
    reject(d => { d.revision = pr.base.sha; });
    reject(d => { d.rawSha256 = baseline.direct.rawSha256; });
    reject(d => { d.rawSha256 = hash('different repeat'); });
    reject(d => { d.headerSha256 = hash('different header'); });
    reject(d => { d.payloadSha256 = hash('different payload'); });
    reject(d => { d.generation.fov = 40; });
    reject(d => { d.generation.up = '+Z'; });
    reject(d => { d.views.pop(); });
    for (const [i, name] of previews.entries()) {
      const pixels = views[name];
      pixels[pixels.length - 1] ^= 1;
      reject(d => { d.views[i] = hash(pixels); });
      pixels[pixels.length - 1] ^= 1;
    }
    // A different but valid coefficient in the very last splat, rehashed in the candidate manifest.
    assert.throws(() => capture(t, policy, required, outputs, files => {
      files[required].writeFloatLE(0.125, ply.length - stride + 8 * 4);
    }, generation), /value \d+ differs/);
  });
}
