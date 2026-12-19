#!/usr/bin/env python3
"""
Simple same-site web crawler.

The output dir is wiped before being populated.

Crawls every reachable page on a site (staying on the starting host), extracts
the visible text from each HTML page (minus nav, footer, and
div.mobile-nav/breadcrumbs/sidebar), and writes it to a .txt file whose name
resembles the URL path. Each file begins with a YAML frontmatter block (readable
by python-frontmatter) recording where and when the page was extracted:

    ---
    source: "https://example.com/docs/intro"
    last_updated: "2026-11-21T14:03:22-06:00"
    ---

    <page text>

last_updated is the host system's local time (ISO 8601, with UTC offset).

News pages: pages at or beneath NEWS_URL (https://example.com/news) get a
publish_date field INSTEAD of last_updated. Its value is the text of the page's
<h2 class="post__content--date"> element (null if the page has no such element).

    ---
    source: "https://example.com/news/some-story"
    publish_date: "November 3, 2026"
    ---

Links inside the page text are kept: the text of every <a> tag is followed by
its target in the form  link text (link='https://example.com/target')  using the
absolute URL (relative hrefs are resolved against the page URL).

Ignore list: any URL in IGNORE_PATHS is skipped, along
with every URL beneath it. "https://site.com/news" skips /news and
/news/anything, but not /newsletter. Ignored pages are never requested, so no
text or links are taken from them.

Crawl tracking: every saved page is recorded in crawled_pages.json inside the
output directory. A page that has already been saved is never requested again,
including on later runs (its stored links are reused so the crawl can still
reach the rest of the site). Use --fresh to start over.

Requires:
    pip install requests beautifulsoup4
    pip install python-frontmatter   # only needed to read the saved files back
"""

import hashlib
import json
import re
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.robotparser import RobotFileParser
import shutil

import requests
from bs4 import BeautifulSoup

USER_AGENT = "SimpleTextCrawler/1.0"

# URLs (or bare paths like "/news") to ignore, along with everything beneath them.
IGNORE_PATHS = [
    "https://fhu.edu/events",
    "https://fhu.edu/about/campus-directory/"
]

# Pages at or beneath this URL get a publish_date (scraped from the page)
# in their frontmatter instead of last_updated.
NEWS_URL = "https://fhu.edu/news"

# Name of the file (inside the output directory) that tracks saved pages.
MANIFEST_NAME = "crawled_pages.json"

# File extensions that are obviously not HTML pages; skipped without a request.
SKIP_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".svg", ".webp", ".ico", ".bmp",
    ".pdf", ".zip", ".gz", ".tar", ".rar", ".7z",
    ".mp3", ".mp4", ".avi", ".mov", ".wav", ".webm",
    ".css", ".js", ".json", ".xml", ".woff", ".woff2", ".ttf", ".eot",
    ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".exe", ".dmg",
}

# Tags whose contents are never visible page text.
NON_TEXT_TAGS = ["script", "style", "noscript", "template", "svg", "iframe"]


def normalize_url(url: str) -> str:
    """Drop the fragment and normalize an empty path to '/'."""
    url, _ = urldefrag(url)
    parsed = urlparse(url)
    path = parsed.path or "/"
    return parsed._replace(path=path).geturl()


def is_ignored(url: str, ignore_paths) -> bool:
    """
    True if the URL is one of the ignored paths or lies beneath one.

    Each rule may be a full URL (host must match) or a bare path ("/news").
    Matching is on whole path segments, so "/news" matches "/news" and
    "/news/story" but not "/newsletter". Query strings are ignored.
    """
    parsed = urlparse(url)
    path = parsed.path.rstrip("/")

    for rule in ignore_paths:
        rule = rule.strip()
        if not rule:
            continue
        rule_parsed = urlparse(rule)
        if rule_parsed.netloc and rule_parsed.netloc.lower() != parsed.netloc.lower():
            continue
        rule_path = rule_parsed.path.rstrip("/")
        if not rule_path:
            continue  # a bare host would match the whole site; ignore such rules
        if path == rule_path or path.startswith(rule_path + "/"):
            return True
    return False


def is_under(url: str, base_url: str) -> bool:
    """
    True if url is base_url or lies beneath it (whole path segments, same host).

    "https://example.com/news" matches /news and /news/story, not /newsletter.
    """
    return is_ignored(url, [base_url])


def extract_publish_date(soup: BeautifulSoup):
    """Return the text of <h2 class="post__content--date">, or None if absent."""
    tag = soup.select_one("h2.post__content--date")
    if tag is None:
        return None
    return tag.get_text(" ", strip=True) or None


def url_to_filename(url: str, used: dict) -> str:
    """
    Turn a URL into a filename that resembles its path.

        https://site.com/                    -> index.txt
        https://site.com/docs/intro          -> docs_intro.txt
        https://site.com/docs/intro/         -> docs_intro.txt
        https://site.com/blog/post.html      -> blog_post.txt
        https://site.com/search?q=cats       -> search_q-cats.txt

    If two different URLs map to the same name, a short hash is appended.
    """
    parsed = urlparse(url)
    path = parsed.path.strip("/")

    # Remove a trailing .html / .htm / .php etc. so names stay readable
    path = re.sub(r"\.(html?|php|aspx?|jsp)$", "", path, flags=re.IGNORECASE)

    name = path.replace("/", "_") if path else "index"

    if parsed.query:
        name += "_" + parsed.query.replace("=", "-").replace("&", "_")

    # Keep only filesystem-safe characters
    name = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-_.") or "index"
    name = name[:150]  # avoid overly long filenames

    # Handle collisions between distinct URLs
    if name in used and used[name] != url:
        name += "_" + hashlib.md5(url.encode()).hexdigest()[:8]
    used[name] = url

    return name + ".txt"


def build_frontmatter(source_url: str, is_news: bool = False,
                      publish_date=None) -> str:
    """
    Return a YAML frontmatter block for a saved page.

    Regular pages get last_updated (local extraction time). News pages
    (is_news=True) get publish_date instead; it is null if no date was found.

    Values are written as double-quoted strings (JSON strings are valid YAML),
    so URLs containing characters like '#', ':' or '&' can never break parsing,
    and the timestamp stays a plain string instead of being auto-converted.
    """
    if is_news:
        date_line = f"publish_date: {json.dumps(publish_date)}\n"
    else:
        extracted = datetime.now().astimezone().isoformat(timespec="seconds")
        date_line = f"last_updated: {json.dumps(extracted)}\n"
    return (
        "---\n"
        f"source: {json.dumps(source_url)}\n"
        f"{date_line}"
        "---\n"
    )


def annotate_links(soup: BeautifulSoup, base_url: str) -> None:
    """
    Append " (link='<url>')" right after the text of every <a href> tag.

    The suffix is added to the anchor's last non-blank text node so it stays on
    the same line as the link text. Anchors with no visible text (e.g. image-only
    links) and non-navigational hrefs (javascript:, data:) are left alone.
    """
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.lower().startswith(("javascript:", "data:")):
            continue
        target = urljoin(base_url, href).replace("'", "%27")

        for node in reversed(a.find_all(string=True)):
            text = str(node)
            stripped = text.rstrip()
            if stripped:
                trailing = text[len(stripped):]
                node.replace_with(f"{stripped} (link='{target}'){trailing}")
                break


def extract_text(soup: BeautifulSoup, base_url: str) -> str:
    """Return the visible text of a page (without nav/footer) with tidy whitespace."""
    for tag in soup(NON_TEXT_TAGS + ["nav", "footer"]):
        tag.decompose()
    # Also catch nav/footer regions declared via ARIA roles
    for tag in soup.select('[role="navigation"], [role="contentinfo"]'):
        tag.decompose()
    # Remove mobile navigation menus, breadcrumbs and sidebars
    for tag in soup.select("div.mobile-nav, div.breadcrumbs, div.sidebar"):
        tag.decompose()

    annotate_links(soup, base_url)

    text = soup.get_text(separator="\n")

    lines = (line.strip() for line in text.splitlines())
    # Drop empty lines and collapse runs of internal whitespace
    cleaned = [re.sub(r"[ \t\u00a0]+", " ", line) for line in lines if line]
    return "\n".join(cleaned)


def extract_links(soup: BeautifulSoup, base_url: str):
    """Yield absolute, normalized http(s) links found on the page."""
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.lower().startswith(("mailto:", "tel:", "javascript:", "data:")):
            continue
        absolute = urljoin(base_url, href)
        if urlparse(absolute).scheme in ("http", "https"):
            yield normalize_url(absolute)


def should_skip(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in SKIP_EXTENSIONS)


def load_robots(start_url: str) -> RobotFileParser:
    parsed = urlparse(start_url)
    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    rp = RobotFileParser()
    rp.set_url(robots_url)
    try:
        rp.read()
    except Exception:
        # If robots.txt can't be read, RobotFileParser defaults to allowing all
        pass
    return rp


def load_manifest(path: Path) -> dict:
    """Load the record of already-saved pages (empty if none or unreadable)."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def crawl(start_url, output_dir, delay=0.5, max_pages=None, respect_robots=True,
          timeout=15, ignore_paths=None, fresh=False):
    ignore_paths = list(IGNORE_PATHS if ignore_paths is None else ignore_paths)
    start_url = normalize_url(start_url)
    host = urlparse(start_url).netloc

    out = Path(__file__).parent / Path(output_dir)
    if out.exists():
        shutil.rmtree(out)
        print('deleted output dir')
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / MANIFEST_NAME

    # manifest: url -> {"file": "x.txt", "links": [...]} for every saved page.
    # URLs that redirected to a saved page are recorded too, with "alias_of".
    manifest = {} if fresh else load_manifest(manifest_path)
    used_names = {
        entry["file"][:-4]: url
        for url, entry in manifest.items()
        if "alias_of" not in entry
    }

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    robots = load_robots(start_url) if respect_robots else None

    queue = deque([start_url])
    seen = {start_url}
    saved = 0
    reused = 0
    last_request = 0.0

    def enqueue(link):
        if (link in seen
                or urlparse(link).netloc != host
                or should_skip(link)
                or is_ignored(link, ignore_paths)):
            return
        seen.add(link)
        queue.append(link)

    if manifest:
        print(f"Loaded {len(manifest)} previously saved page(s) from {manifest_path}")

    while queue:
        if max_pages is not None and saved >= max_pages:
            print(f"Reached max pages ({max_pages}).")
            break

        url = queue.popleft()

        if is_ignored(url, ignore_paths):
            print(f"[ignored] {url}")
            continue

        # Already saved: don't request it again, just reuse the links we stored
        if url in manifest:
            reused += 1
            print(f"[have]   {url} (already saved, not requested)")
            for link in manifest[url].get("links", []):
                enqueue(link)
            continue

        if robots and not robots.can_fetch(USER_AGENT, url):
            print(f"[robots] skipped {url}")
            continue

        # Politeness delay between actual requests
        wait = delay - (time.monotonic() - last_request)
        if wait > 0:
            time.sleep(wait)
        last_request = time.monotonic()

        try:
            resp = session.get(url, timeout=timeout)
        except requests.RequestException as exc:
            print(f"[error]  {url} ({exc})")
            continue

        # Treat redirects that leave the site (or enter an ignored path) as out of scope
        final_url = normalize_url(resp.url)
        if urlparse(final_url).netloc != host:
            continue
        if is_ignored(final_url, ignore_paths):
            print(f"[ignored] {url} (redirects to {final_url})")
            continue

        # A redirect landed on a page we've already saved: don't save it twice
        if final_url != url and final_url in manifest:
            seen.add(final_url)
            manifest[url] = {
                "file": manifest[final_url]["file"],
                "links": manifest[final_url].get("links", []),
                "alias_of": final_url,
            }
            save_manifest(manifest_path, manifest)
            print(f"[have]   {url} -> {final_url} (already saved)")
            for link in manifest[final_url].get("links", []):
                enqueue(link)
            continue

        content_type = resp.headers.get("Content-Type", "")
        if resp.status_code != 200 or "html" not in content_type.lower():
            print(f"[skip]   {url} ({resp.status_code}, {content_type or 'no type'})")
            continue

        soup = BeautifulSoup(resp.text, "html.parser")

        # Collect links before extract_text() removes tags from the soup
        links = sorted({l for l in extract_links(soup, final_url)
                        if urlparse(l).netloc == host and not should_skip(l)})
        for link in links:
            enqueue(link)

        # News pages: grab the publish date before extract_text() mutates the soup
        is_news = is_under(final_url, NEWS_URL)
        publish_date = extract_publish_date(soup) if is_news else None
        if is_news and publish_date is None:
            print(f"[warn]   no post__content--date found on {final_url}")

        text = extract_text(soup, final_url)

        filename = url_to_filename(final_url, used_names)
        (out / filename).write_text(
            f"{build_frontmatter(final_url, is_news, publish_date)}\n{text}\n",
            encoding="utf-8")
        saved += 1
        seen.add(final_url)

        manifest[final_url] = {"file": filename, "links": links}
        if final_url != url:
            manifest[url] = {"file": filename, "links": links, "alias_of": final_url}
        save_manifest(manifest_path, manifest)

        print(f"[saved]  {final_url} -> {filename}")

    print(f"\nDone. Saved {saved} new page(s) to '{out}' "
          f"({reused} already-saved page(s) not re-requested).")


def build_webscrape_dir():
    crawl(start_url="https://fhu.edu", output_dir="webscrape_result", delay=0.7, max_pages=None, respect_robots=False, fresh=True)


if __name__ == "__main__":
    build_webscrape_dir()