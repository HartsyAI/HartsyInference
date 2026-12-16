"""Slug helpers for the blog exporter."""
import re
import unicodedata


def slugify(text: str, max_len: int = 40) -> str:
    """Turn ``text`` into a URL slug (see the task for the rules)."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", folded.lower()).strip("-")
    if len(slug) > max_len:
        cut = slug.rfind("-", 0, max_len + 1)
        slug = slug[:cut] if cut > 0 else slug[:max_len]
    return slug.strip("-")
