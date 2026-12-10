"""Build and crawl a resumable official-metadata queue, targeting 10,000 IDs.

Discovery inputs may be CSV, JSON, JSONL, TXT, XML, XML.GZ, or an official
WebNovel sitemap URL.  The script never solves CAPTCHAs or searches by guessing
numeric IDs.  Every downloaded sitemap and book response is saved before it is
parsed, and existing successful cache entries are reused on later runs.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crawl_official_novel_metadata as metadata

DEFAULT_PAIRED_SEED = ROOT / "data/external/bilingual_novel_pairs_10000/golem/bookList.csv"
DEFAULT_CACHE = ROOT / "data/external/official_novel_metadata"
DEFAULT_SITEMAP = "https://www.webnovel.com/sitemap/sitemap.xml"
QIDIAN_URL_RE = re.compile(r"https?://(?:m\.)?qidian\.com/book/(\d+)", re.IGNORECASE)
WEBNOVEL_URL_RE = re.compile(
    r"https?://(?:www\.|m\.)?webnovel\.com/book/(?:[^\s/_]+_)?(\d+)", re.IGNORECASE
)
QIDIAN_ID_KEYS = {"qidianbookid", "qidian_book_id", "qidianid", "qidian_id"}
WEBNOVEL_ID_KEYS = {"webnovelbookid", "webnovel_book_id", "webnovelid", "webnovel_id"}
MANIFEST_VERSION = "official-catalog-crawler-v1.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def stable_name(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:20]


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def add_value(
    value: Any,
    *,
    key: str,
    provenance: str,
    ids: dict[str, dict[str, set[str]]],
    source_hint: str = "",
) -> None:
    text = str(value or "").strip()
    if not text:
        return
    for match in QIDIAN_URL_RE.finditer(text):
        ids["qidian"][match.group(1)].add(provenance)
    for match in WEBNOVEL_URL_RE.finditer(text):
        ids["webnovel"][match.group(1)].add(provenance)
    normalized_key = key.casefold()
    if text.isdigit() and normalized_key in QIDIAN_ID_KEYS:
        ids["qidian"][text].add(provenance)
    if text.isdigit() and normalized_key in WEBNOVEL_ID_KEYS:
        ids["webnovel"][text].add(provenance)
    if text.isdigit() and source_hint in ids and normalized_key in {"", "bookid", "book_id"}:
        ids[source_hint][text].add(provenance)


def walk_json(
    value: Any,
    *,
    key: str,
    provenance: str,
    ids: dict[str, dict[str, set[str]]],
    source_hint: str = "",
) -> None:
    if isinstance(value, dict):
        for child_key, child in value.items():
            walk_json(
                child,
                key=str(child_key),
                provenance=provenance,
                ids=ids,
                source_hint=source_hint,
            )
    elif isinstance(value, list):
        for child in value:
            walk_json(
                child,
                key=key,
                provenance=provenance,
                ids=ids,
                source_hint=source_hint,
            )
    else:
        add_value(
            value,
            key=key,
            provenance=provenance,
            ids=ids,
            source_hint=source_hint,
        )


def read_input(
    path: Path,
    ids: dict[str, dict[str, set[str]]],
    source_hint: str = "",
) -> list[dict[str, str]]:
    provenance = str(path.resolve())
    suffixes = [suffix.casefold() for suffix in path.suffixes]
    content = path.read_bytes()
    if suffixes[-2:] == [".xml", ".gz"] or suffixes[-1:] == [".gz"]:
        content = gzip.decompress(content)
    text = content.decode("utf-8-sig", errors="strict")
    pairs: list[dict[str, str]] = []
    if path.suffix.casefold() == ".csv":
        rows = list(csv.DictReader(io.StringIO(text)))
        for row in rows:
            for key, value in row.items():
                add_value(
                    value,
                    key=key,
                    provenance=provenance,
                    ids=ids,
                    source_hint=source_hint,
                )
            qidian_id = next(
                (str(row.get(key, "")).strip() for key in row if key.casefold() in QIDIAN_ID_KEYS),
                "",
            )
            webnovel_id = next(
                (
                    str(row.get(key, "")).strip()
                    for key in row
                    if key.casefold() in WEBNOVEL_ID_KEYS
                ),
                "",
            )
            if qidian_id.isdigit() and webnovel_id.isdigit():
                pairs.append({"qidianBookId": qidian_id, "webnovelBookId": webnovel_id})
        return pairs
    if path.suffix.casefold() == ".jsonl":
        for line in text.splitlines():
            if line.strip():
                walk_json(
                    json.loads(line),
                    key="",
                    provenance=provenance,
                    ids=ids,
                    source_hint=source_hint,
                )
        return pairs
    if path.suffix.casefold() == ".json":
        walk_json(
            json.loads(text),
            key="",
            provenance=provenance,
            ids=ids,
            source_hint=source_hint,
        )
        return pairs
    for line in text.splitlines():
        add_value(
            line,
            key="",
            provenance=provenance,
            ids=ids,
            source_hint=source_hint,
        )
    return pairs


def fetch_sitemap(url: str, cache_dir: Path, timeout: int) -> tuple[bytes, Path]:
    parsed = urllib.parse.urlparse(url)
    suffix = ".xml.gz" if parsed.path.casefold().endswith(".gz") else ".xml"
    raw_path = cache_dir / "raw/discovery/webnovel_sitemaps" / f"{stable_name(url)}{suffix}"
    if raw_path.exists():
        return raw_path.read_bytes(), raw_path
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": metadata.USER_AGENT,
            "Accept": "application/xml,text/xml;q=0.9,*/*;q=0.5",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content = response.read()
    except urllib.error.HTTPError as error:
        content = error.read()
        failure_path = raw_path.with_suffix(raw_path.suffix + f".http-{error.code}.html")
        atomic_write(failure_path, content)
        raise RuntimeError(
            f"official sitemap returned HTTP {error.code}; response saved to {failure_path}"
        ) from error
    if b"cf-chl" in content or b"Just a moment" in content:
        failure_path = raw_path.with_suffix(raw_path.suffix + ".challenge.html")
        atomic_write(failure_path, content)
        raise RuntimeError(
            f"official sitemap requires human verification; response saved to {failure_path}"
        )
    atomic_write(raw_path, content)
    return content, raw_path


def parse_sitemap(content: bytes, url: str) -> tuple[list[str], list[str]]:
    if url.casefold().endswith(".gz"):
        content = gzip.decompress(content)
    root = ET.fromstring(content)
    locations = [
        element.text.strip()
        for element in root.iter()
        if element.tag.rsplit("}", 1)[-1] == "loc" and element.text
    ]
    child_sitemaps = [
        location for location in locations if location.casefold().endswith((".xml", ".xml.gz"))
    ]
    book_urls = [location for location in locations if WEBNOVEL_URL_RE.search(location)]
    return child_sitemaps, book_urls


def discover_sitemaps(
    roots: list[str],
    *,
    cache_dir: Path,
    timeout: int,
    max_sitemaps: int,
    ids: dict[str, dict[str, set[str]]],
) -> dict[str, str]:
    queue = list(dict.fromkeys(roots))
    seen: set[str] = set()
    failures: dict[str, str] = {}
    while queue and len(seen) < max_sitemaps:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        try:
            content, raw_path = fetch_sitemap(url, cache_dir, timeout)
            children, book_urls = parse_sitemap(content, url)
            queue.extend(child for child in children if child not in seen)
            for book_url in book_urls:
                add_value(
                    book_url,
                    key="",
                    provenance=str(raw_path.resolve()),
                    ids=ids,
                    source_hint="webnovel",
                )
        except (OSError, RuntimeError, ValueError, ET.ParseError, urllib.error.URLError) as error:
            failures[url] = str(error)
    return failures


def write_queue(
    path: Path, ids: dict[str, dict[str, set[str]]], target: int
) -> dict[str, list[str]]:
    selected = {source: sorted(values, key=int)[:target] for source, values in ids.items()}
    rows = []
    for source in ("qidian", "webnovel"):
        for source_id in selected[source]:
            rows.append(
                {
                    "source": source,
                    "source_id": source_id,
                    "provenance": " | ".join(sorted(ids[source][source_id])),
                }
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("source", "source_id", "provenance"))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)
    return selected


def write_pairs(path: Path, pairs: list[dict[str, str]]) -> None:
    unique = {(row["qidianBookId"], row["webnovelBookId"]): row for row in pairs}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("qidianBookId", "webnovelBookId", "qidianUrl", "webnovelUrl"),
        )
        writer.writeheader()
        for qidian_id, webnovel_id in sorted(unique, key=lambda pair: (int(pair[0]), int(pair[1]))):
            writer.writerow(
                {
                    "qidianBookId": qidian_id,
                    "webnovelBookId": webnovel_id,
                    "qidianUrl": metadata.QIDIAN_URL.format(book_id=qidian_id),
                    "webnovelUrl": f"https://www.webnovel.com/book/{webnovel_id}",
                }
            )
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=10_000, help="maximum IDs per source")
    parser.add_argument("--paired-seed", type=Path, action="append", default=[])
    parser.add_argument("--qidian-input", type=Path, action="append", default=[])
    parser.add_argument("--webnovel-input", type=Path, action="append", default=[])
    parser.add_argument("--webnovel-sitemap", action="append", default=[])
    parser.add_argument(
        "--no-webnovel-sitemap",
        action="store_true",
        help="skip live sitemap discovery and use only supplied ID files",
    )
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--source", choices=("all", "qidian", "webnovel"), default="all")
    parser.add_argument("--max-sitemaps", type=int, default=500)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--delay", type=float, default=0.75)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--discovery-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.target <= 0:
        raise SystemExit("--target must be positive")
    ids: dict[str, dict[str, set[str]]] = {
        "qidian": defaultdict(set),
        "webnovel": defaultdict(set),
    }
    pairs: list[dict[str, str]] = []
    paired_seeds = args.paired_seed or [DEFAULT_PAIRED_SEED]
    for path in dict.fromkeys(paired_seeds):
        pairs.extend(read_input(path, ids))
    for path in dict.fromkeys(args.qidian_input):
        pairs.extend(read_input(path, ids, source_hint="qidian"))
    for path in dict.fromkeys(args.webnovel_input):
        pairs.extend(read_input(path, ids, source_hint="webnovel"))
    sitemap_roots = [] if args.no_webnovel_sitemap else (args.webnovel_sitemap or [DEFAULT_SITEMAP])
    sitemap_failures = (
        discover_sitemaps(
            sitemap_roots,
            cache_dir=args.cache_dir,
            timeout=args.timeout,
            max_sitemaps=args.max_sitemaps,
            ids=ids,
        )
        if sitemap_roots
        else {}
    )
    queue_path = args.cache_dir / "discovery/crawl_queue.csv"
    selected = write_queue(queue_path, ids, args.target)
    pair_path = args.cache_dir / "discovery/paired_seed.csv"
    write_pairs(pair_path, pairs)

    requested = ("qidian", "webnovel") if args.source == "all" else (args.source,)
    success_counts: dict[str, int] = {}
    failures: dict[str, dict[str, str]] = {}
    if not args.discovery_only:
        for source in requested:
            records, source_failures = metadata.crawl_source(
                source=source,
                source_ids=selected[source],
                cache_dir=args.cache_dir,
                refresh=args.refresh,
                attempts=args.attempts,
                timeout=args.timeout,
                delay=args.delay,
            )
            records.sort(key=lambda item: int(item["source_id"]))
            metadata.write_jsonl(args.cache_dir / f"normalized/{source}.jsonl", records)
            success_counts[source] = len(records)
            failures[source] = source_failures

    manifest = {
        "version": MANIFEST_VERSION,
        "target_per_source": args.target,
        "discovered_counts": {source: len(values) for source, values in ids.items()},
        "selected_counts": {source: len(values) for source, values in selected.items()},
        "paired_seed_count": len({(row["qidianBookId"], row["webnovelBookId"]) for row in pairs}),
        "success_counts": success_counts,
        "failure_counts": {source: len(values) for source, values in failures.items()},
        "failures": failures,
        "sitemap_failures": sitemap_failures,
        "queue_path": str(queue_path.resolve()),
        "paired_seed_path": str(pair_path.resolve()),
        "generated_at": utc_now(),
        "scope": "public book metadata only; no login, CAPTCHA solving, chapter text, or numeric-ID guessing",
    }
    metadata.atomic_write_text(
        args.cache_dir / "catalog_manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
