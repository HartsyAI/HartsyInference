"""Timestamp parsing for the scheduler."""
from datetime import datetime


def parse_when(text: str, now: datetime) -> datetime:
    """Parse ``text`` into an aware datetime in UTC (``tzinfo`` is ``datetime.timezone.utc``).

    Accepted forms (surrounding whitespace is ignored):

    - ``YYYY-MM-DD``: midnight UTC of that date.
    - ``YYYY-MM-DDTHH:MM`` or ``YYYY-MM-DD HH:MM``, with optional ``:SS``, then an optional offset: ``Z``,
      ``+HH:MM``, ``-HH:MM``, ``+HHMM`` or ``-HHMM``. No offset means UTC. The result is converted to UTC, e.g.
      ``2026-03-01T12:30:00+05:30`` -> 2026-03-01 07:00:00 UTC.
    - ``@<n>``: Unix time, ``n`` a non-negative integer number of seconds.
    - ``now``, optionally followed by one or more ``+<n><unit>`` / ``-<n><unit>`` terms, ``n`` a non-negative
      integer and ``unit`` one of ``s``, ``m``, ``h``, ``d``; relative to ``now`` (an aware datetime). Examples:
      ``now-90m``, ``now+1d-2h``.

    Anything else raises ValueError, including impossible dates and times (``2026-02-30``, ``25:00``), offsets of
    24 hours or more, and a ``now`` term with an unknown unit.
    """
    raise NotImplementedError
