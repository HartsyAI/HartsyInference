// Local only. Run against retained captures on the machine that generated them.
import {spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import path from 'node:path';
import {validateReceipt} from './receipt.mjs';

const [, , planPath, comparator] = process.argv;
if (!planPath || !comparator) throw new Error('Usage: node create.mjs PLAN.json PATH_TO_HARTSY_GENCAPTURE');
const {baseline, candidate, required, modelSha256, inputsSha256, evidence, pairs} = JSON.parse(readFileSync(planPath, 'utf8'));
const directory = arm => path.resolve(path.dirname(planPath), arm.dir);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');

function capture(arm) {
  const bytes = readFileSync(path.join(directory(arm), 'manifest.json'));
  const manifestSha256 = hash(bytes);
  const {commit, recordedUtc, backend, backendKind, device, settingsSha256, modelSha256, inputsSha256, fileHashes} = JSON.parse(bytes);
  const text = required.toLowerCase().endsWith('.tsv');
  const generated = text ? 'reply.txt' : required;
  const output = readFileSync(path.join(directory(arm), generated));
  if (!output.length || hash(output) !== fileHashes[generated]) throw new Error('Missing or changed generated artifact.');
  let decode, commandSha256;
  if (text) {
    if (!output.toString('utf8').trim()) throw new Error('Empty decoded reply.');
    const bytes = readFileSync(directory(arm) + '.command');
    const args = JSON.parse(bytes);
    if (!Array.isArray(args) || !args.every(arg => typeof arg === 'string') || !args.includes('text')
      || !args.some(arg => /^--scores-out(?:=|$)/.test(arg))) throw new Error('Missing scored text command.');
    decode = args.some(arg => /^--teacher-force(?:=|$)/.test(arg)) ? 'teacher' : 'free';
    commandSha256 = hash(bytes);
  }
  const {wallMs, peakRamBytes, peakVramBytes} = arm;
  return {commit, recordedUtc, backend, backendKind, device, settingsSha256, modelSha256, inputsSha256,
    generatedSha256: fileHashes[generated], generatedBytes: output.length, decode, commandSha256,
    manifestSha256, outputSha256: fileHashes[required], wallMs, peakRamBytes, peakVramBytes};
}

function compare(pair) {
  const result = spawnSync(comparator, [
    'compare', '--baseline', directory(pair.baseline), '--candidate', directory(pair.candidate),
    '--require', required, '--baseline-commit', baseline, '--candidate-commit', candidate,
    '--logprob-tol', '0', '--max-abs', '0', '--max-rel', '0', '--png-levels', '0', '--pcm-lsb', '0',
  ], {encoding: 'utf8', maxBuffer: 4 * 1024 * 1024, timeout: 600000});
  if (result.status !== 0) throw new Error('GenCapture failed. ' + (result.error ?? (result.stderr + result.stdout)));
  const lines = result.stdout.trimEnd().split(/\r?\n/);
  const prefix = '  ' + required + ': ok ';
  const summaries = lines.filter(line => line.startsWith(prefix));
  if (summaries.length !== 1 || !/^PASS \([1-9]\d* file\(s\)\)$/.test(lines.at(-1)))
    throw new Error('GenCapture did not report a successful required comparison.');
  return {baseline: capture(pair.baseline), candidate: capture(pair.candidate), summary: summaries[0].slice(prefix.length)};
}

const receipt = {version: 1, baseline, candidate, required, modelSha256, inputsSha256, evidence, pairs: pairs.map(compare)};
validateReceipt(receipt, {state: 'open', base: {ref: 'main', sha: baseline}, head: {sha: candidate}});
console.log(JSON.stringify(receipt));
