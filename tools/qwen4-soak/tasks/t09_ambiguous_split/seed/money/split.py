"""Bill splitting."""


def split_bill(total_cents, people):
    """Split ``total_cents`` between ``people`` participants as evenly as possible.

    Returns a list of ``people`` integer shares (in cents) that add up to ``total_cents`` and differ from each other by
    at most one cent. ``total_cents`` must be an int >= 0 and ``people`` an int >= 1; otherwise ValueError.
    """
    raise NotImplementedError
