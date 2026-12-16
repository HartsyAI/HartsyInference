import unittest
from datetime import datetime, timedelta, timezone

from when.parse import parse_when

NOW = datetime(2026, 3, 1, tzinfo=timezone.utc)


class ParseWhenTests(unittest.TestCase):
    def test_offset(self):
        self.assertEqual(parse_when("2026-03-01T12:30:00+05:30", NOW), datetime(2026, 3, 1, 7, 0, tzinfo=timezone.utc))

    def test_relative(self):
        self.assertEqual(parse_when("now+1d-2h", NOW), NOW + timedelta(hours=22))

    def test_bad(self):
        with self.assertRaises(ValueError):
            parse_when("2026-02-30", NOW)


if __name__ == "__main__":
    unittest.main()
