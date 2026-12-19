import hashlib
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tools.announcements.announcementExtraction import get_latest_announcement_content, get_source_link

SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_PATH = SCRIPT_DIR / "announcements.md"
REFRESH_INTERVAL = timedelta(hours=1)

FRONTMATTER_PATTERN = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?", re.DOTALL)

logger = logging.getLogger(__name__)


def calculate_hash(content: str) -> str:
    """Calculate SHA-256 hash of announcement content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def parse_cache() -> tuple[dict[str, str], str]:
    """Read the cache file once and return (frontmatter metadata, body content).

    Returns ({}, "") if the cache is missing or unreadable.
    """
    if not CACHE_PATH.exists():
        return {}, ""

    try:
        raw = CACHE_PATH.read_text(encoding="utf-8")
    except OSError:
        logger.exception("Failed to read announcement cache")
        return {}, ""

    match = FRONTMATTER_PATTERN.match(raw)
    if not match:
        return {}, raw.strip()

    metadata = {}
    for line in match.group(1).splitlines():
        key, separator, value = line.partition(":")
        if separator:
            metadata[key.strip()] = value.strip()

    return metadata, raw[match.end():].strip()


def build_cache_file(
    content: str,
    content_hash: str,
    extracted_at: str,
    checked_at: str,
) -> str:
    """Build the cache file text.

    extracted_at: when the current content was first seen (changes only when content changes).
    checked_at:   when the source was last fetched and verified (changes on every refresh).
    """
    return (
        "---\n"
        f"extracted_at: {extracted_at}\n"
        f"checked_at: {checked_at}\n"
        f"source: {get_source_link()}\n"
        f"content_hash: {content_hash}\n"
        "---\n\n"
        f"{content}"
    )


def atomic_write(content: str) -> None:
    """Atomically replace the announcement cache."""
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = CACHE_PATH.with_suffix(".tmp")

    try:
        with temp_path.open("w", encoding="utf-8") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, CACHE_PATH)
    finally:
        if temp_path.exists():
            temp_path.unlink()


def refresh_announcements() -> None:
    """Fetch announcements and rewrite the cache.

    The file is always rewritten after a successful fetch so checked_at advances.
    extracted_at is only advanced when the content itself changed.
    """
    try:
        content = get_latest_announcement_content()
        if not content or not content.strip():
            logger.warning("Announcement fetch returned empty content")
            return

        new_hash = calculate_hash(content)
        now = datetime.now(timezone.utc).isoformat()
        metadata, _ = parse_cache()

        if metadata.get("content_hash") == new_hash:
            extracted_at = metadata.get("extracted_at") or now
            logger.info("Announcements unchanged; updating checked_at only")
        else:
            extracted_at = now
            logger.info("Announcements changed; updating cache content")

        atomic_write(build_cache_file(content, new_hash, extracted_at, now))
        logger.info("Announcement cache successfully updated")
    except Exception:
        logger.exception("Announcement refresh failed")


def cache_needs_refresh() -> bool:
    """Return whether the cache is missing or was last checked longer ago than the refresh interval."""
    if not CACHE_PATH.exists():
        print("Refreshing: cache path doesn't exist")
        return True

    metadata, _ = parse_cache()
    # Fall back to extracted_at so caches written by the old version still work.
    last_checked = metadata.get("checked_at") or metadata.get("extracted_at")
    if not last_checked:
        print("Refreshing: no checked_at/extracted_at metadata")
        return True

    try:
        cache_time = datetime.fromisoformat(last_checked)
    except ValueError:
        logger.warning("Announcement cache has an invalid timestamp")
        print("Refreshing: invalid timestamp")
        return True

    if cache_time.tzinfo is None:
        cache_time = cache_time.replace(tzinfo=timezone.utc)

    age = datetime.now(timezone.utc) - cache_time
    if age > REFRESH_INTERVAL:
        print(f"Refreshing: out of date cache (age: {age})")
        return True
    return False


def get_cached_announcements_content() -> dict[str, dict[str, str] | str]:
    """Refresh stale cache, then return its frontmatter and announcement text."""
    if cache_needs_refresh():
        refresh_announcements()
        print("Refreshed announcements")
    else:
        print("Using cached announcements")

    metadata, content = parse_cache()
    return {"metadata": metadata, "content": content}


if __name__ == "__main__":
    print(get_cached_announcements_content())