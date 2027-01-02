import {digest, hash, matches, requireValue} from './validation.mjs';

const splats = 262144;
const properties = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2',
  'opacity', 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3'];
const payloadBytes = splats * properties.length * 4;
const settings = {model: 'idol-turbo', seed: 41, steps: 5, splatCount: splats, frame: 'Native', framing: 'Object',
  renderer: 'gsplat1.5.3', width: 512, height: 512, yaws: [0, 90, 180, 270], up: '-Y', elevation: 15, fov: 45, background: 'white'};
const versionPattern = /^\d{1,4}\.\d{1,4}\.\d{1,4}-alpha\.[1-9]\d{0,5}$/;
const revision = /^[a-f0-9]{40}$/;

function checkSettings(generation) {
  requireValue(generation && Object.keys(generation).length === Object.keys(settings).length
    && Object.entries(settings).every(([key, expected]) => key === 'yaws'
      ? Array.isArray(generation.yaws) && generation.yaws.length === 4 && expected.every((yaw, i) => generation.yaws[i] === yaw)
      : generation[key] === expected), 'Idol settings and fixed cameras');
}

// MeshResultFinisher.Describe uses System.Text.Json's escaped plus. Only the verified revision may vary.
function header(version, commit) {
  const override = value => ({value: String(value), source: 'UserOverride'});
  const {model, seed, frame, steps, framing} = settings;
  const meta = {generator: 'HartsyInference ' + version + '+' + commit, model, seed, frame, settings: {
    Steps: override(steps), Seed: override(seed), SplatCount: override(splats), Framing: {value: framing, source: 'RecipeDefault'}}};
  return ['ply', 'format binary_little_endian 1.0', 'comment hartsyinference ' + JSON.stringify(meta).replace('+', '\\u002B'),
    'comment HartsyInference.ThreeD', 'element vertex ' + splats,
    ...properties.map(name => 'property float ' + name), 'end_header', ''].join('\n');
}

// IdolGaussianDecoder clamps probability in F32 before taking the logit. LogScale uses a 0.0009 filter floor.
const logit = p => Math.fround(Math.log(Math.fround(p / Math.fround(1 - p))));
const minOpacity = logit(Math.fround(1e-6)), maxOpacity = logit(Math.fround(1 - 1e-6));
const minScale = Math.fround(Math.log(Math.fround(0.0009))), maxScale = Math.fround(Math.log(3.4028234663852886e38) / 2);

function checkSplats(payload) {
  const row = new Float64Array(properties.length);
  let origin, direction, normal, volume = false;
  for (let offset = 0; offset < payload.length; offset += row.length * 4) {
    for (let i = 0; i < row.length; i++) {
      row[i] = payload.readFloatLE(offset + i * 4);
      requireValue(Number.isFinite(row[i]), 'Idol finite splat attributes');
    }
    requireValue(Object.is(row[3], 0) && Object.is(row[4], 0) && Object.is(row[5], 0), 'Idol normal padding');
    requireValue(row[9] >= minOpacity && row[9] <= maxOpacity, 'Idol opacity logit');
    for (let i = 10; i < 13; i++) requireValue(row[i] >= minScale && row[i] <= maxScale, 'Idol scale');
    const norm2 = row[13] ** 2 + row[14] ** 2 + row[15] ** 2 + row[16] ** 2;
    requireValue(Math.abs(norm2 - 1) <= 1e-6, 'Idol rotation quaternion');
    // Every finite float32 is an integer multiple of 2^-149. Convert before subtraction
    // so rounding cannot turn four coplanar centres into a nonzero volume.
    if (volume) continue;
    const point = [BigInt(row[0] * 2 ** 149), BigInt(row[1] * 2 ** 149), BigInt(row[2] * 2 ** 149)];
    if (!origin) {
      origin = point;
      continue;
    }
    const x = point[0] - origin[0], y = point[1] - origin[1], z = point[2] - origin[2];
    if (!direction) {
      if (x || y || z) direction = [x, y, z];
    } else if (!normal) {
      const [a, b, c] = direction;
      const i = b * z - c * y, j = c * x - a * z, k = a * y - b * x;
      if (i || j || k) normal = [i, j, k];
    } else {
      volume = normal[0] * x + normal[1] * y + normal[2] * z !== 0n;
    }
  }
  requireValue(volume, 'Idol geometry with nonzero volume');
}

function preview(bytes) {
  requireValue(bytes.length === settings.width * settings.height * 3
    && bytes.some((value, index) => value !== bytes[index % 3]), 'Idol preview RGB size or spatial variation');
  return hash(bytes);
}

function checkViews(views) {
  requireValue(Array.isArray(views) && views.length === 4 && views.every(view => matches(view, digest))
    && new Set(views).size === 4, 'Idol preview digests for four distinct views');
}

export function idolCapture(bytes, read, generation, d, commit) {
  checkSettings(generation);
  const version = /"generator":"HartsyInference ([^\\"]+)\\u002B/.exec(bytes.toString('latin1', 0, 160))?.[1];
  requireValue(matches(commit, revision) && matches(version, versionPattern), 'Idol header generator');
  const expected = header(version, commit);
  requireValue(bytes.toString('latin1', 0, expected.length) === expected, 'Idol header schema, metadata or revision');
  requireValue(bytes.length === expected.length + payloadBytes, 'Idol payload byte count');
  const values = bytes.subarray(expected.length);
  checkSplats(values);
  const views = ['yaw000.rgb', 'yaw090.rgb', 'yaw180.rgb', 'yaw270.rgb'].map(name => preview(read(name)));
  checkViews(views);
  const payloadSha256 = hash(values);
  Object.assign(d, {count: splats, version, revision: commit, headerSha256: hash(header(version, '0'.repeat(40))),
    generation: {...settings, yaws: [...settings.yaws]}, payloadSha256, views});
  return {values, output: {generatedBytes: payloadBytes, generatedSha256: payloadSha256, outputSha256: payloadSha256}};
}

export function idolIdentity(arm, builds) {
  const d = arm.direct;
  requireValue(arm.backendKind === 'cuda', 'Idol CUDA generation');
  checkSettings(d.generation);
  checkViews(d.views);
  requireValue(matches(d.version, versionPattern) && d.headerSha256 === hash(header(d.version, '0'.repeat(40))),
    'Idol header digest');
  requireValue(d.count === splats && arm.generatedBytes === payloadBytes && matches(d.payloadSha256, digest)
    && d.payloadSha256 === arm.generatedSha256 && arm.outputSha256 === d.payloadSha256, 'Idol payload size or digest');
  const fileKey = 'idol-file-' + arm.commit, revisionKey = 'idol-revision-' + d.rawSha256;
  requireValue(matches(arm.commit, revision) && d.revision === arm.commit && matches(d.rawSha256, digest)
    && d.rawSha256 !== d.payloadSha256 && (!builds.has(fileKey) || builds.get(fileKey) === d.rawSha256)
    && (!builds.has(revisionKey) || builds.get(revisionKey) === arm.commit), 'Idol revision and whole PLY digest');
  builds.set(fileKey, d.rawSha256);
  builds.set(revisionKey, arm.commit);
  return [d.headerSha256, ...d.views];
}
