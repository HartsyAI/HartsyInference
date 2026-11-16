"""Eligibility gate for timing analyses.

A process record enters a paired timing analysis only when its own recorded evidence allows it: exit status 0,
acceptance mode on the public boundary, the harness's timing_eligible flag, an acceptance-reviewed fixture, quality
passed, telemetry disabled, the registered branch, the pinned fixture and exactly the registered number of finite,
positive samples. A missing field is a rejection, never a default. A pair's valid flag is derived from these checks,
and a campaign with any rejected process raises EvidenceRejected and produces no pairs.
"""
import math
import statistics

# (field, required value). Booleans are compared by identity, so 1 or "true" do not pass.
REQUIRED = (
    ('measurement_mode', 'acceptance'),
    ('boundary', 'public'),
    ('timing_eligible', True),
    ('acceptance_reviewed', True),
    ('quality_passed', True),
    ('telemetry', 'disabled'),
)
ROLES = ('cand', 'ref')
SESSIONS = (1, 2, 3, 4)  # sessions 1-3 are inferential, session 4 is the confirmation session
PAIRS = (1, 2, 3, 4, 5)


class EvidenceRejected(ValueError):
    """Raised when any process cannot enter the analysis. The message lists every reason."""


def _equal(value, expected):
    return value is expected if isinstance(expected, bool) else value == expected


def rejection_reasons(record, *, name, exit_code, expected_branch, fixture_sha256, trials):
    """Return the list of reasons this process cannot count; an empty list means it passes every check."""
    reasons = []
    if exit_code is None:
        reasons.append(f'{name}: no exit status recorded')
    elif exit_code != 0:
        reasons.append(f'{name}: exit status {exit_code}')
    for field, expected in REQUIRED:
        if field not in record:
            reasons.append(f'{name}: {field} is missing')
        elif not _equal(record[field], expected):
            reasons.append(f'{name}: {field} is {record[field]!r}, required {expected!r}')
    if 'branch' not in record:
        reasons.append(f'{name}: branch is missing')
    elif record['branch'] != expected_branch:
        reasons.append(f'{name}: branch is {record["branch"]!r}, registered {expected_branch!r}')
    if 'fixture_sha256' not in record:
        reasons.append(f'{name}: fixture_sha256 is missing')
    elif record['fixture_sha256'] != fixture_sha256:
        reasons.append(f'{name}: fixture is not the pinned fixture')
    samples = record.get('milliseconds')
    if not isinstance(samples, list):
        reasons.append(f'{name}: milliseconds is missing')
    elif len(samples) != trials:
        reasons.append(f'{name}: {len(samples)} samples, registered {trials}')
    elif not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples):
        reasons.append(f'{name}: a sample is not a finite positive latency')
    return reasons


def process_value(record, statistic):
    """The per-process statistic that enters a pair: the arithmetic mean (gating) or the median (secondary)."""
    samples = record['milliseconds']
    if statistic == 'mean':
        return statistics.fmean(samples)
    if statistic == 'median':
        return statistics.median(samples)
    raise ValueError(f'unknown statistic {statistic!r}')


def campaign_pairs(processes, *, statistic, expected_branch, fixture_sha256, trials=200):
    """Build (inferential_sessions, confirmation) for statistics_protocol.analyze, or raise EvidenceRejected.

    processes maps 's{session}-p{pair}-{role}' to (record, exit_code) for sessions 1-4, pairs 1-5 and roles cand/ref.
    Every process is checked before any pair is formed, so a single rejection stops the whole campaign.
    """
    reasons, verified, values = [], {}, {}
    for session in SESSIONS:
        for pair in PAIRS:
            for role in ROLES:
                name = f's{session}-p{pair}-{role}'
                if name not in processes:
                    reasons.append(f'{name}: process is missing')
                    continue
                record, exit_code = processes[name]
                found = rejection_reasons(record, name=name, exit_code=exit_code, expected_branch=expected_branch,
                                          fixture_sha256=fixture_sha256, trials=trials)
                reasons.extend(found)
                verified[name] = not found
                if not found:
                    values[name] = process_value(record, statistic)
    if reasons:
        raise EvidenceRejected('; '.join(reasons))

    def session_pairs(session):
        out = []
        for pair in PAIRS:
            cand, ref = f's{session}-p{pair}-cand', f's{session}-p{pair}-ref'
            out.append({'candidate_ms': values[cand], 'reference_ms': values[ref],
                        'valid': verified[cand] and verified[ref]})
        return out

    return [session_pairs(1), session_pairs(2), session_pairs(3)], session_pairs(4)
