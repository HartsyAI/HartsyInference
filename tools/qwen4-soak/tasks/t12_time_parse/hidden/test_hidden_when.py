import unittest
from datetime import datetime, timedelta, timezone

from when.parse import parse_when

UTC = timezone.utc
NOW = datetime(2026, 3, 1, 0, 0, tzinfo=UTC)


def utc(*args):
    return datetime(*args, tzinfo=UTC)


class HiddenWhenTests(unittest.TestCase):
    def check(self, text, expected):
        got = parse_when(text, NOW)
        self.assertEqual(got, expected, text)
        self.assertIs(got.tzinfo, UTC, text)

    def test_dates_and_times(self):
        self.check("2026-03-01", utc(2026, 3, 1))
        self.check("2026-03-01T12:30", utc(2026, 3, 1, 12, 30))
        self.check("2026-03-01 12:30:15", utc(2026, 3, 1, 12, 30, 15))
        self.check("  2024-02-29T23:59:59Z ", utc(2024, 2, 29, 23, 59, 59))

    def test_offsets(self):
        self.check("2026-03-01T12:30:00+05:30", utc(2026, 3, 1, 7, 0))
        self.check("2026-03-01T00:15-0100", utc(2026, 3, 1, 1, 15))
        self.check("2026-03-01 23:00-02:00", utc(2026, 3, 2, 1, 0))
        self.check("2026-01-01T00:30+01:00", utc(2025, 12, 31, 23, 30))
        self.check("2026-03-01T12:00Z", utc(2026, 3, 1, 12))

    def test_epoch(self):
        self.check("@0", utc(1970, 1, 1))
        self.check("@1772323200", datetime.fromtimestamp(1772323200, UTC))

    def test_relative(self):
        self.check("now", NOW)
        self.check("now-90m", NOW - timedelta(minutes=90))
        self.check("now+1d-2h", NOW + timedelta(hours=22))
        self.check("now+30s+2m", NOW + timedelta(seconds=150))
        later = datetime(2026, 7, 4, 12, tzinfo=timezone(timedelta(hours=-4)))
        got = parse_when("now+1h", later)
        self.assertEqual(got, utc(2026, 7, 4, 17))
        self.assertIs(got.tzinfo, UTC)

    def test_rejected(self):
        for bad in ["", "tomorrow", "2026-13-01", "2026-02-30", "2026-03-01T25:00", "2026-03-01T12:60", "2026-03-01T12",
                    "2026-03-01T12:00+24:00", "2026-03-01T12:00+5", "@abc", "@-5", "@1.5", "now-5x", "now-", "now 5m",
                    "26-03-01", "2026/03/01", "2026-03-01T12:00:00ZZ"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                parse_when(bad, NOW)


if __name__ == "__main__":
    unittest.main()
