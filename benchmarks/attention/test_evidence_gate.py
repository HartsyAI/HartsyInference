import unittest

from evidence_gate import EvidenceRejected, campaign_pairs, process_value, rejection_reasons
from statistics_protocol import analyze

FIXTURE = 'a' * 64
BRANCH = 'S.15'
ABSENT = object()


def make(**changes):
    record = {
        'measurement_mode': 'acceptance', 'boundary': 'public', 'timing_eligible': True,
        'acceptance_reviewed': True, 'quality_passed': True, 'telemetry': 'disabled',
        'branch': BRANCH, 'fixture_sha256': FIXTURE,
        'milliseconds': [0.15 + index * 1e-6 for index in range(200)],
    }
    for field, value in changes.items():
        if value is ABSENT:
            record.pop(field)
        else:
            record[field] = value
    return record


def reasons(record, exit_code=0, trials=200):
    return rejection_reasons(record, name='p', exit_code=exit_code, expected_branch=BRANCH,
                             fixture_sha256=FIXTURE, trials=trials)


def full_campaign(**overrides):
    processes = {}
    for session in (1, 2, 3, 4):
        for pair in (1, 2, 3, 4, 5):
            for role in ('cand', 'ref'):
                processes[f's{session}-p{pair}-{role}'] = (make(), 0)
    processes.update(overrides)
    return processes


def build(processes, statistic='mean'):
    return campaign_pairs(processes, statistic=statistic, expected_branch=BRANCH, fixture_sha256=FIXTURE)


class ProcessRejectionTests(unittest.TestCase):
    def test_eligible_record_has_no_reasons(self):
        self.assertEqual([], reasons(make()))

    def test_each_evidence_field_is_checked(self):
        cases = {'timing_eligible': False, 'acceptance_reviewed': False, 'measurement_mode': 'diagnostic-trace',
                 'boundary': 'observe', 'quality_passed': False, 'telemetry': 'enabled'}
        for field, value in cases.items():
            with self.subTest(field=field):
                found = reasons(make(**{field: value}))
                self.assertEqual(1, len(found))
                self.assertIn(field, found[0])

    def test_missing_field_is_rejected_and_never_defaulted(self):
        for field in ('timing_eligible', 'acceptance_reviewed', 'quality_passed', 'telemetry', 'measurement_mode',
                      'boundary', 'branch', 'fixture_sha256', 'milliseconds'):
            with self.subTest(field=field):
                self.assertTrue(reasons(make(**{field: ABSENT})))

    def test_booleans_must_be_true_not_truthy(self):
        self.assertTrue(reasons(make(timing_eligible=1)))
        self.assertTrue(reasons(make(acceptance_reviewed='true')))

    def test_branch_fixture_and_sample_count_are_pinned(self):
        self.assertTrue(reasons(make(branch='S.14')))
        self.assertTrue(reasons(make(fixture_sha256='b' * 64)))
        self.assertTrue(reasons(make(milliseconds=[0.15] * 199)))

    def test_samples_must_be_finite_and_positive(self):
        self.assertTrue(reasons(make(milliseconds=[0.15] * 199 + [0.0])))
        self.assertTrue(reasons(make(milliseconds=[0.15] * 199 + [float('nan')])))

    def test_exit_status_must_be_recorded_and_zero(self):
        self.assertTrue(reasons(make(), exit_code=1))
        self.assertTrue(reasons(make(), exit_code=None))

    def test_v31_shaped_record_is_rejected_for_both_reasons(self):
        found = reasons(make(timing_eligible=False, acceptance_reviewed=False))
        self.assertEqual(2, len(found))


class CampaignTests(unittest.TestCase):
    def test_all_eligible_campaign_builds_pairs_the_frozen_analysis_accepts(self):
        sessions, confirmation = build(full_campaign())
        self.assertEqual(3, len(sessions))
        self.assertTrue(all(len(session) == 5 for session in sessions))
        self.assertEqual(5, len(confirmation))
        self.assertTrue(all(pair['valid'] is True for session in sessions for pair in session))
        self.assertAlmostEqual(1.0, analyze(sessions, confirmation, 'noninferiority')['ratio'], places=9)

    def test_one_ineligible_process_stops_the_campaign_and_names_it(self):
        processes = full_campaign(**{'s2-p3-ref': (make(timing_eligible=False), 0)})
        with self.assertRaises(EvidenceRejected) as caught:
            build(processes)
        self.assertIn('s2-p3-ref', str(caught.exception))
        self.assertIn('timing_eligible', str(caught.exception))

    def test_missing_process_is_rejected(self):
        processes = full_campaign()
        del processes['s4-p5-cand']
        with self.assertRaises(EvidenceRejected) as caught:
            build(processes)
        self.assertIn('s4-p5-cand: process is missing', str(caught.exception))

    def test_unreviewed_v31_style_campaign_produces_no_pairs(self):
        processes = {name: (make(timing_eligible=False, acceptance_reviewed=False), 0) for name in full_campaign()}
        with self.assertRaises(EvidenceRejected):
            build(processes)

    def test_median_statistic_and_unknown_statistic(self):
        self.assertTrue(build(full_campaign(), statistic='median')[1][0]['valid'])
        with self.assertRaises(ValueError):
            process_value(make(), 'mode')


if __name__ == '__main__':
    unittest.main()
