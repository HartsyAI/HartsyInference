"""Bill splitting."""


def split_bill(total_cents, people):
    """Split ``total_cents`` between ``people``; the last participants pay the leftover cents (see DECISIONS.md)."""
    if type(total_cents) is not int or type(people) is not int or total_cents < 0 or people < 1:
        raise ValueError("total_cents must be an int >= 0 and people an int >= 1")
    base, leftover = divmod(total_cents, people)
    return [base + 1 if i >= people - leftover else base for i in range(people)]
