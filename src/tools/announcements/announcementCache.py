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

logger = logging.getLogger(__name__)


def calculate_hash(content: str) -> str:
    """Calculate SHA-256 hash of announcement content."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def read_cached_hash() -> str | None:
    """Read the content hash from existing cache frontmatter."""
    if not CACHE_PATH.exists():
        return None

    try:
        content = CACHE_PATH.read_text(encoding="utf-8")
        match = re.search(
            r"^content_hash:\s*([a-f0-9]{64})\s*$",
            content,
            re.MULTILINE,
        )
        return match.group(1) if match else None
    except OSError:
        logger.exception("Failed to read announcement cache")
        return None


def read_cached_metadata() -> dict[str, str]:
    """Read the existing YAML frontmatter fields from the cache."""
    if not CACHE_PATH.exists():
        return {}

    try:
        content = CACHE_PATH.read_text(encoding="utf-8")
        match = re.match(r"\A---\s*\n(.*?)\n---\s*\n?", content, re.DOTALL)
        if not match:
            return {}

        metadata = {}
        for line in match.group(1).splitlines():
            key, separator, value = line.partition(":")
            if separator:
                metadata[key.strip()] = value.strip()
        return metadata
    except OSError:
        logger.exception("Failed to read announcement cache metadata")
        return {}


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
    """Fetch announcements and update the cache only when content changes."""
    try:
        content = get_latest_announcement_content()
        if not content or not content.strip():
            logger.warning("Announcement fetch returned empty content")
            return

        new_hash = calculate_hash(content)
        existing_hash = read_cached_hash()
        if existing_hash == new_hash:
            logger.info("Announcements unchanged; skipping cache update")
            return

        extracted_at = datetime.now(timezone.utc).isoformat()
        cached_content = (
            "---\n"
            f"extracted_at: {extracted_at}\n"
            f"source: {get_source_link()}\n"
            f"content_hash: {new_hash}\n"
            "---\n\n"
            f"{content}"
        )
        atomic_write(cached_content)
        logger.info("Announcement cache successfully updated")
    except Exception:
        logger.exception("Announcement refresh failed")


def cache_needs_refresh() -> bool:
    """Return whether the cache is missing or older than the refresh interval."""
    if not CACHE_PATH.exists():
        return True

    metadata = read_cached_metadata()
    extracted_at = metadata.get("extracted_at")
    if not extracted_at:
        return True

    try:
        cache_time = datetime.fromisoformat(extracted_at)
        if cache_time.tzinfo is None:
            cache_time = cache_time.replace(tzinfo=timezone.utc)
        return datetime.now(timezone.utc) - cache_time > REFRESH_INTERVAL
    except ValueError:
        logger.warning("Announcement cache has an invalid extracted_at timestamp")
        return True


def get_cached_announcements_content() -> dict[str, dict[str, str] | str]:
    """Refresh stale cache, then return its frontmatter and announcement text."""
    if cache_needs_refresh():
        refresh_announcements()
        print("Refreshed announcements")

    if not CACHE_PATH.exists():
        return {"metadata": {}, "content": ""}

    try:
        cached_content = CACHE_PATH.read_text(encoding="utf-8")
        match = re.match(
            r"\A---\s*\n(.*?)\n---\s*\n?",
            cached_content,
            re.DOTALL,
        )

        if match:
            metadata = {}
            for line in match.group(1).splitlines():
                key, separator, value = line.partition(":")
                if separator:
                    metadata[key.strip()] = value.strip()
            content = cached_content[match.end():].strip()
        else:
            metadata = {}
            content = cached_content.strip()

        return {"metadata": metadata, "content": content}
    except OSError:
        logger.exception("Failed to read announcement cache")
        return {"metadata": {}, "content": ""}


if __name__ == "__main__":
    print(get_cached_announcements_content())
