import {test} from 'node:test';
import assert from 'node:assert/strict';
import {pullFiles} from './pull-files.mjs';
import {hasSubmissionChanges, submissionIdFor} from './policy.mjs';

const endpoint = 'repos/owner/project/pulls/7';
const id = 'a'.repeat(64);
const pr = {head: {sha: 'head'}, base: {sha: 'base'}, changed_files: 2};

function fixture(files, current = pr) {
  return (command, url, ...options) => {
    assert.equal(command, 'api');
    if (url === endpoint) return JSON.stringify(current);
    assert.equal(url, endpoint + '/files?per_page=100');
    assert.deepEqual(options, ['--paginate', '--jq', 'map({filename, previous_filename, status, sha})']);
    const pages = [];
    for (let i = 0; i < files.length; i += 100)
      pages.push(JSON.stringify(files.slice(i, i + 100).map(({patch, ...metadata}) => metadata)));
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
    filename: `benchmarks/submissions/${id}/${name}.json`, status: 'added', sha: name,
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
