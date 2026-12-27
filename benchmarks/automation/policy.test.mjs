import {test} from 'node:test';
import assert from 'node:assert/strict';
import {submissionIdFor, matchesMergedHead, hasSubmissionChanges} from './policy.mjs';
import {pullFiles} from './pull-files.mjs';
const id = 'a'.repeat(64);
const files = ['campaign', 'submission'].map(name => ({status: 'added', filename: `benchmarks/submissions/${id}/${name}.json`}));
test('accepts one data-only campaign', () => assert.equal(submissionIdFor(files), id));
test('rejects executable code, mixed changes and deletion', () => {
  assert.throws(() => submissionIdFor([...files, {status:'added',filename:'payload.sh'}]));
  assert.throws(() => submissionIdFor([{...files[0],status:'modified'}, files[1]]));
  assert.throws(() => submissionIdFor([{...files[0],status:'removed'}, files[1]]));
  assert.throws(() => submissionIdFor([{...files[0],filename:files[0].filename.replace(id,'../escape')},files[1]]));
});
test('rejects duplicate and multiple campaigns', () => {
  assert.throws(() => submissionIdFor([files[0],files[0]]));
  assert.throws(() => submissionIdFor([files[0],{...files[1],filename:files[1].filename.replace(id,'b'.repeat(64))}]));
});
test('approval is valid only for the exact merged PR head', () => {
  const review = {verifiedHead:'a'.repeat(40)};
  assert.equal(matchesMergedHead({merged:true,head:{sha:review.verifiedHead}},review),true);
  assert.equal(matchesMergedHead({merged:false,head:{sha:review.verifiedHead}},review),false);
  assert.equal(matchesMergedHead({merged:true,head:{sha:'b'.repeat(40)}},review),false);
});

test('merge gate distinguishes code-only PRs from any result mutation', () => {
  assert.equal(hasSubmissionChanges([{filename:'src/engine.cs'}]),false);
  assert.equal(hasSubmissionChanges(files),true);
  assert.equal(hasSubmissionChanges([{filename:files[0].filename,status:'removed'}]),true);
  assert.equal(hasSubmissionChanges([{filename:'archived/campaign.json',
    previous_filename:files[0].filename,status:'renamed'}]),true);
});

const endpoint = 'repos/owner/project/pulls/7';
const pr = {head: {sha: 'head'}, base: {sha: 'base'}, changed_files: 2};

function fixture(files, current = pr) {
  return (command, url, ...options) => {
    assert.equal(command, 'api');
    if (url === endpoint) return JSON.stringify(current);
    assert.equal(url, endpoint + '/files?per_page=100');
    assert.deepEqual(options, ['--paginate', '--jq', 'map({filename, previous_filename, status, sha}) | @json']);
    const pages = [];
    for (let i = 0; i < files.length; i += 100)
      pages.push(JSON.stringify(files.slice(i, i + 100).map(file => ({
        filename: file.filename, previous_filename: file.previous_filename ?? null,
        status: file.status ?? null, sha: file.sha ?? null,
      }))));
    return pages.join('\r\n') + '\r\n';
  };
}

test('large patches stay out of the buffer and a rename on the last page still triggers review', () => {
  const files = Array.from({length: 607}, (_, i) => ({
    status: 'modified', filename: `src/file\n${i}.cs`, sha: String(i), patch: 'x'.repeat(8192),
  }));
  const large = {...pr, changed_files: files.length};
  const read = () => pullFiles(fixture(files, large), endpoint, large);
  assert.ok(Buffer.byteLength(JSON.stringify(files)) > 4 * 1024 * 1024);
  const metadata = read();
  assert.equal(metadata.length, files.length);
  assert.ok(Buffer.byteLength(JSON.stringify(metadata)) < 100_000);
  assert.equal(hasSubmissionChanges(metadata), false);
  files.at(-1).previous_filename = `benchmarks/submissions/${id}/campaign.json`;
  files.at(-1).status = 'renamed';
  assert.equal(hasSubmissionChanges(read()), true);
});

test('submission metadata retains blob identifiers and the two-file validation contract', () => {
  const files = ['campaign', 'submission'].map(name => ({
    filename: `benchmarks/submissions/${id}/${name}.json`, status: 'added', sha: name, previous_filename: null,
  }));
  const metadata = pullFiles(fixture(files), endpoint, pr);
  assert.deepEqual(metadata, files);
  assert.equal(submissionIdFor(metadata), id);
});

test('truncated, duplicated or changing file lists cannot pass scope', () => {
  const files = [{filename: 'a'}, {filename: 'b'}];
  assert.throws(() => pullFiles(fixture(files.slice(1)), endpoint, pr), /Incomplete/);
  assert.throws(() => pullFiles(fixture([files[0], files[0]]), endpoint, pr), /duplicate/);
  for (const ref of ['base', 'head']) {
    const changed = {...pr, [ref]: {sha: 'changed'}};
    assert.throws(() => pullFiles(fixture(files, changed), endpoint, pr), /PR changed/);
  }
});
