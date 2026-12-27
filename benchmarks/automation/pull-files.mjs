// Only metadata enters the trusted process. Patch bodies can exceed its bounded stdout buffer
// even on a code-only PR. gh evaluates --jq once per page and emits one JSON array per line.
export function pullFiles(gh, endpoint, pr) {
  const output = gh('api', endpoint + '/files?per_page=100', '--paginate', '--jq',
    'map({filename, previous_filename, status, sha}) | @json');
  const files = output.trim().split(/\r?\n/).flatMap(line => {
    const page = JSON.parse(line);
    if (!Array.isArray(page)) throw new Error('Expected a page of PR files');
    return page;
  });
  // The API may truncate a large list. An incomplete list cannot establish that no results changed.
  if (files.length !== pr.changed_files || new Set(files.map(file => file.filename)).size !== files.length)
    throw new Error('Incomplete or duplicate PR file list');
  const current = JSON.parse(gh('api', endpoint));
  if (current.head.sha !== pr.head.sha || current.base.sha !== pr.base.sha)
    throw new Error('PR changed while listing files');
  return files;
}
