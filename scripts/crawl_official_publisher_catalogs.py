"""Discover and crawl public novel metadata from official publisher sitemaps.

The crawler only visits URLs declared by the publishers' own sitemaps.  Raw
sitemaps and detail responses are written atomically before parsing, so a run
can resume without losing successful intermediate data.  It does not fetch
chapter text, guess numeric IDs, log in, solve CAPTCHAs, or bypass challenge
pages.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crawl_official_novel_metadata as metadata

DEFAULT_CACHE = ROOT / "data/external/official_publisher_catalogs"
PARSER_VERSION = "official-publisher-catalog-v1.0"


class Source(NamedTuple):
    name: str
    language: str
    roots: tuple[str, ...]
    child_pattern: re.Pattern[str]
    book_pattern: re.Pattern[str]


SOURCES = {
    "tapread": Source(
        name="tapread",
        language="en",
        roots=("https://www.tapread.com/sitemap.xml",),
        child_pattern=re.compile(
            r"https://www\.tapread\.com/xmldetail/book_[^/]+\.xml$", re.IGNORECASE
        ),
        book_pattern=re.compile(
            r"https://www\.tapread\.com/detail/(\d+)-[^?#]+\.html$", re.IGNORECASE
        ),
    ),
    "wuxiaworld": Source(
        name="wuxiaworld",
        language="en",
        roots=("https://www.wuxiaworld.com/sitemap-novels.xml",),
        child_pattern=re.compile(
            r"https://www\.wuxiaworld\.com/sitemap-novels\.xml$", re.IGNORECASE
        ),
        book_pattern=re.compile(
            r"https://www\.wuxiaworld\.com/novel/([a-z0-9-]+)$", re.IGNORECASE
        ),
    ),
    "17k": Source(
        name="17k",
        language="zh-CN",
        roots=("https://www.17k.com/sitemap.xml",),
        child_pattern=re.compile(
            r"https://www\.17k\.com/sitemap/[^/]+\.xml$", re.IGNORECASE
        ),
        book_pattern=re.compile(
            r"https://www\.17k\.com/book/(\d+)\.html$", re.IGNORECASE
        ),
    ),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_name(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def unpack(content: bytes) -> bytes:
    return gzip.decompress(content) if content.startswith(b"\x1f\x8b") else content


def request_bytes(url: str, timeout: int, accept: str) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": metadata.USER_AGENT,
            "Accept": accept,
            "Accept-Encoding": "identity",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_cached(
    url: str,
    path: Path,
    *,
    timeout: int,
    refresh: bool,
    accept: str,
) -> tuple[bytes, str]:
    if path.exists() and not refresh:
        return path.read_bytes(), "reused"
    content = request_bytes(url, timeout, accept)
    atomic_write(path, content)
    return content, "fetched"


def xml_locations(content: bytes) -> list[str]:
    root = ET.fromstring(unpack(content))
    return [
        node.text.strip()
        for node in root.iter()
        if node.tag.rsplit("}", 1)[-1] == "loc" and node.text and node.text.strip()
    ]


def discover_source(
    source: Source,
    *,
    cache_dir: Path,
    timeout: int,
    refresh: bool,
    max_sitemaps: int,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    queue = list(source.roots)
    seen: set[str] = set()
    books: dict[str, dict[str, str]] = {}
    failures: dict[str, str] = {}
    while queue and len(seen) < max_sitemaps:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        raw_path = cache_dir / "raw/sitemaps" / source.name / f"{stable_name(url)}.xml"
        try:
            content, cache_status = fetch_cached(
                url,
                raw_path,
                timeout=timeout,
                refresh=refresh,
                accept="application/xml,text/xml;q=0.9,*/*;q=0.5",
            )
            for location in xml_locations(content):
                match = source.book_pattern.fullmatch(location)
                if match:
                    source_id = match.group(1)
                    books.setdefault(
                        source_id,
                        {
                            "source": source.name,
                            "source_id": source_id,
                            "source_url": location,
                            "language": source.language,
                            "discovered_from": str(raw_path.resolve()),
                        },
                    )
                elif source.child_pattern.fullmatch(location) and location not in seen:
                    queue.append(location)
            append_jsonl(
                cache_dir / "logs/discovery.jsonl",
                {
                    "source": source.name,
                    "url": url,
                    "status": "success",
                    "cache_status": cache_status,
                    "raw_path": str(raw_path.resolve()),
                    "discovered_books": len(books),
                    "at": utc_now(),
                },
            )
        except (OSError, TimeoutError, ValueError, ET.ParseError, urllib.error.URLError) as error:
            failures[url] = str(error)
            append_jsonl(
                cache_dir / "logs/discovery.jsonl",
                {"source": source.name, "url": url, "status": "error", "error": str(error), "at": utc_now()},
            )
    return books, failures


def clean(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        value = value.get("name") or value.get("url") or ""
    if isinstance(value, list):
        return " | ".join(filter(None, (clean(item) for item in value)))
    return re.sub(r"\s+", " ", html.unescape(str(value))).strip()


def keyword_genres(keywords: str, title: str) -> str:
    ignored = {
        title.casefold(),
        "chinese webnovel",
        "korean webnovel",
        "wuxiaworld",
        "tapread",
    }
    values = [clean(value) for value in keywords.split(",")]
    return " | ".join(value for value in values if value and value.casefold() not in ignored)


def json_ld_objects(blocks: list[str]) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for block in blocks:
        try:
            payload = json.loads(block.strip())
        except (json.JSONDecodeError, TypeError):
            continue
        candidates = payload if isinstance(payload, list) else [payload]
        for candidate in candidates:
            if isinstance(candidate, dict) and isinstance(candidate.get("@graph"), list):
                candidates.extend(candidate["@graph"])
            elif isinstance(candidate, dict):
                objects.append(candidate)
    return objects


def object_of_type(objects: list[dict[str, Any]], kind: str) -> dict[str, Any]:
    for item in objects:
        kinds = item.get("@type", [])
        kinds = kinds if isinstance(kinds, list) else [kinds]
        if any(str(value).casefold() == kind.casefold() for value in kinds):
            return item
    return {}


def parse_detail(
    source: Source,
    seed: dict[str, str],
    content: bytes,
    raw_path: Path,
) -> dict[str, Any]:
    page_bytes = unpack(content)
    page = page_bytes.decode("utf-8-sig", errors="replace")
    if "aliyunwaf" in page.casefold() or "document.cookie" in page and "arg1=" in page:
        raise ValueError("JavaScript challenge page returned; no bypass attempted")
    parser = metadata.MetadataHTMLParser()
    parser.feed(page)
    objects = json_ld_objects(parser.json_ld_blocks)
    book = object_of_type(objects, "Book")
    product = object_of_type(objects, "Product")
    if not book and parser.meta.get("og:type") != "book":
        raise ValueError("Not a book detail page (removed, error, or challenge)")
    canonical = clean(book.get("url") or parser.meta.get("og:url"))
    canonical_match = source.book_pattern.fullmatch(canonical) if canonical else None
    if canonical_match and canonical_match.group(1) != seed["source_id"]:
        raise ValueError("Canonical book ID differs from requested ID")
    title = clean(book.get("name") or product.get("name") or parser.meta.get("og:title"))
    title = re.sub(
        r"\s*[|｜]\s*(TapRead|Wuxiaworld).*?$", "", title, flags=re.IGNORECASE
    )
    title = re.sub(r"(?<=\w)\ufffd{1,2}(?=s\b)", "'", title)
    if source.name == "tapread" and not book.get("name"):
        title = re.sub(r"\s+by\s+.+?$", "", title, flags=re.IGNORECASE)
    author = clean(book.get("author"))
    if not author and source.name == "tapread":
        og_title = clean(parser.meta.get("og:title"))
        match = re.search(r"\s+by\s+(.+?)\s*\|\s*TapRead", og_title, re.IGNORECASE)
        author = clean(match.group(1)) if match else ""
    synopsis = clean(product.get("description") or book.get("description") or parser.meta.get("og:description"))
    genre = clean(book.get("genre")) or keyword_genres(
        clean(parser.meta.get("keywords")), title
    )
    if not title:
        raise ValueError("official detail page has no parseable title")
    image = book.get("image") or product.get("image") or parser.meta.get("og:image")
    return {
        **seed,
        "canonical_url": clean(book.get("url") or parser.meta.get("og:url")) or seed["source_url"],
        "title": title,
        "author": author,
        "genre": genre,
        "synopsis": synopsis,
        "cover_url": clean(image),
        "published_at": clean(book.get("datePublished")),
        "raw_path": str(raw_path.resolve()),
        "raw_sha256": hashlib.sha256(content).hexdigest(),
        "parser_version": PARSER_VERSION,
    }


def sort_key(seed: dict[str, str]) -> tuple[int, str]:
    source_id = seed["source_id"]
    return (int(source_id), "") if source_id.isdigit() else (sys.maxsize, source_id)


def write_queue(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["source", "source_id", "source_url", "language", "discovered_from"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))


def crawl_details(
    source: Source,
    seeds: list[dict[str, str]],
    *,
    cache_dir: Path,
    timeout: int,
    attempts: int,
    delay: float,
    refresh: bool,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    records: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    for index, seed in enumerate(seeds, 1):
        source_id = seed["source_id"]
        raw_path = cache_dir / "raw/books" / source.name / f"{source_id}.html"
        error_text = ""
        for attempt in range(1, attempts + 1):
            try:
                content, cache_status = fetch_cached(
                    seed["source_url"],
                    raw_path,
                    timeout=timeout,
                    refresh=refresh,
                    accept="text/html,application/xhtml+xml;q=0.9,*/*;q=0.5",
                )
                record = parse_detail(source, seed, content, raw_path)
                record["cache_status"] = cache_status
                record["fetched_at"] = datetime.fromtimestamp(raw_path.stat().st_mtime, tz=timezone.utc).isoformat(timespec="seconds")
                records.append(record)
                append_jsonl(cache_dir / "logs/details.jsonl", {"source": source.name, "source_id": source_id, "status": "success", "attempt": attempt, "cache_status": cache_status, "at": utc_now()})
                break
            except (OSError, TimeoutError, ValueError, urllib.error.URLError) as error:
                error_text = str(error)
                append_jsonl(cache_dir / "logs/details.jsonl", {"source": source.name, "source_id": source_id, "status": "error", "attempt": attempt, "error": error_text, "at": utc_now()})
                if attempt < attempts:
                    time.sleep(2 ** (attempt - 1) + random.uniform(0, 0.25))
        else:
            failures[source_id] = error_text
        if index % 10 == 0 or index == len(seeds):
            print(f"{source.name}: {index}/{len(seeds)} success={len(records)} failures={len(failures)}", flush=True)
        if index < len(seeds):
            time.sleep(delay + random.uniform(0, max(0.05, delay * 0.2)))
    return records, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", choices=tuple(SOURCES), default=[])
    parser.add_argument(
        "--details-source",
        action="append",
        choices=tuple(SOURCES),
        default=[],
        help="crawl details only for these discovered sources; defaults to every --source",
    )
    parser.add_argument("--target-total", type=int, default=10_000)
    parser.add_argument("--detail-limit", type=int, default=0, help="metadata pages per source; 0 means all selected IDs")
    parser.add_argument("--discovery-only", action="store_true")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--max-sitemaps", type=int, default=500)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--attempts", type=int, default=2)
    parser.add_argument("--delay", type=float, default=0.75)
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target_total <= 0 or args.detail_limit < 0:
        raise SystemExit("targets must be non-negative and --target-total must be positive")
    source_names = list(dict.fromkeys(args.source or list(SOURCES)))
    detail_source_names = list(dict.fromkeys(args.details_source or source_names))
    unknown_detail_sources = set(detail_source_names) - set(source_names)
    if unknown_detail_sources:
        raise SystemExit("--details-source must also be included in --source")
    discovered: dict[str, dict[str, dict[str, str]]] = {}
    discovery_failures: dict[str, dict[str, str]] = {}
    for name in source_names:
        discovered[name], discovery_failures[name] = discover_source(
            SOURCES[name],
            cache_dir=args.cache_dir,
            timeout=args.timeout,
            refresh=args.refresh,
            max_sitemaps=args.max_sitemaps,
        )
        print(f"{name}: discovered={len(discovered[name])}", flush=True)

    all_rows = [row for name in source_names for row in discovered[name].values()]
    all_rows.sort(key=lambda row: (source_names.index(row["source"]), sort_key(row)))
    selected = all_rows[: args.target_total]
    queue_path = args.cache_dir / "discovery/crawl_queue.csv"
    write_queue(queue_path, selected)

    success_counts: dict[str, int] = {}
    detail_failures: dict[str, dict[str, str]] = {}
    if not args.discovery_only:
        for name in detail_source_names:
            seeds = [row for row in selected if row["source"] == name]
            if args.detail_limit:
                seeds = seeds[: args.detail_limit]
            records, failures = crawl_details(
                SOURCES[name],
                seeds,
                cache_dir=args.cache_dir,
                timeout=args.timeout,
                attempts=args.attempts,
                delay=args.delay,
                refresh=args.refresh,
            )
            records.sort(key=sort_key)
            write_jsonl(args.cache_dir / "normalized" / f"{name}.jsonl", records)
            success_counts[name] = len(records)
            detail_failures[name] = failures

    manifest = {
        "version": PARSER_VERSION,
        "sources": source_names,
        "detail_sources": [] if args.discovery_only else detail_source_names,
        "target_total": args.target_total,
        "discovered_counts": {name: len(discovered[name]) for name in source_names},
        "selected_count": len(selected),
        "selected_counts": {name: sum(row["source"] == name for row in selected) for name in source_names},
        "success_counts": success_counts,
        "detail_failure_counts": {name: len(rows) for name, rows in detail_failures.items()},
        "detail_failures": detail_failures,
        "discovery_failure_counts": {name: len(rows) for name, rows in discovery_failures.items()},
        "discovery_failures": discovery_failures,
        "queue_path": str(queue_path.resolve()),
        "generated_at": utc_now(),
        "scope": "official sitemap URLs and public book metadata only; no chapters, login, CAPTCHA solving, challenge bypass, or ID guessing",
    }
    atomic_write(
        args.cache_dir / "manifest.json",
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
