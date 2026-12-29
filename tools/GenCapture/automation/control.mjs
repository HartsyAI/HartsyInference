// Run on trusted main only. Event fields and receipt data are never shell commands, filenames or checkout refs.
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {appendFileSync, readFileSync, writeFileSync} from 'node:fs';
import {context, needsReview, review, withLiveBase, workloads} from './receipt.mjs';

const repository = 'HartsyAI/HartsyInference';
const {GITHUB_REPOSITORY, GITHUB_REF, GITHUB_EVENT_NAME, GITHUB_EVENT_PATH, GITHUB_RUN_ID, GITHUB_STEP_SUMMARY} = process.env;
if (GITHUB_REPOSITORY !== repository || GITHUB_REF !== 'refs/heads/main') throw new Error('Requires trusted main.');
const event = JSON.parse(readFileSync(GITHUB_EVENT_PATH, 'utf8'));
const root = 'repos/' + repository;
const gh = (args, input) => execFileSync('gh', ['api', ...args], {encoding: 'utf8', input, maxBuffer: 8 * 1024 * 1024});
const api = route => JSON.parse(gh([root + route]));
const url = 'https://github.com/' + repository + '/actions/runs/' + GITHUB_RUN_ID;

function publish(sha, state, description) {
  if (!/^[0-9a-f]{40}$/.test(sha)) throw new Error('Invalid head.');
  gh([root + '/statuses/' + sha, '--method', 'POST', '--input', '-'],
    JSON.stringify({context, state, description, target_url: url}));
}

function pull(number, withFiles = false) {
  if (!/^[1-9]\d*$/.test(String(number))) throw new Error('Invalid PR number.');
  const pr = api('/pulls/' + number);
  if (withFiles) {
    const names = gh([root + '/pulls/' + number + '/files?per_page=100', '--paginate', '--jq', '.[].filename | @json']);
    pr.files = names.trim().split(/\r?\n/).map(name => JSON.parse(name));
    if (pr.files.length !== pr.changed_files) throw new Error('Incomplete changed file list.');
  }
  return withLiveBase(pr, api('/git/ref/heads/main').object.sha);
}

function invalidate(pr) {
  if (pr.state !== 'open' || pr.base.ref !== 'main') return;
  const sha = pr.head.sha;
  const latest = api('/commits/' + sha + '/status?per_page=100').statuses.find(status => status.context === context);
  if (needsReview(latest, pr.base.sha)) publish(sha, 'pending', 'Awaiting matched generations and output review');
}

function record(data) {
  const json = JSON.stringify(data);
  const hash = createHash('sha256').update(json).digest('hex');
  if (readFileSync('generation-receipt.json', 'utf8') !== json) throw new Error('Archived receipt mismatch.');
  const entries = workloads(data);
  appendFileSync(GITHUB_STEP_SUMMARY, [
    '## Generation review', '', 'Baseline ' + entries[0].baseline, '', 'Candidate ' + entries[0].candidate,
    '', 'Receipt SHA-256 ' + hash,
    ...entries.flatMap(receipt => ['', '### ' + receipt.coverage.policy, '', 'Checkpoint SHA-256 ' + receipt.modelSha256,
      '', 'Inputs SHA-256 ' + receipt.inputsSha256, '', 'Affected path evidence SHA-256 ' + receipt.coverage.proofSha256,
      '', ...receipt.pairs.map((pair, i) => '- Pair ' + (i + 1) + ' — ' + pair.summary)]),
  ].join('\n') + '\n');
}

switch (GITHUB_EVENT_NAME) {
  case 'pull_request_target':
    if (event.action !== 'edited' || event.changes?.base) invalidate(pull(event.number));
    break;
  case 'push': {
    // A new baseline invalidates evidence even if the candidate branch has not moved.
    const numbers = gh([root + '/pulls?state=open&base=main&per_page=100', '--paginate', '--jq', '.[].number']);
    for (const number of numbers.trim().split(/\s+/).filter(Boolean)) invalidate(pull(number));
    break;
  }
  case 'workflow_dispatch': {
    const current = () => pull(event.inputs.pr);
    if (process.argv[2] === 'prepare') {
      const pr = current();
      publish(pr.head.sha, 'pending', 'Archiving generation receipt for review');
      if (Buffer.byteLength(event.inputs.receipt) > 48000) throw new Error('Oversized receipt.');
      writeFileSync('generation-receipt.json', JSON.stringify(JSON.parse(event.inputs.receipt)), {flag: 'wx'});
    } else {
      review(current(), event.inputs.outputs_reviewed, event.inputs.receipt, () => pull(event.inputs.pr, true), publish, record);
    }
    break;
  }
  default: throw new Error('Unsupported event.');
}
