"""Fetch public novel metadata from Qidian and WebNovel with resumable caches.

Only public book metadata is requested.  The crawler does not log in, solve
captchas, or request chapter content.  Every successful source response is
stored before normalized JSONL files are rebuilt, so interrupted runs can be
resumed without losing completed work.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = ROOT / "data/external/bilingual_novel_pairs_10000/golem/bookList.csv"
DEFAULT_CACHE = ROOT / "data/external/official_novel_metadata"
QIDIAN_URL = "https://m.qidian.com/book/{book_id}/"
WEBNOVEL_URL = "https://idruid.webnovel.com/app/api/book/get-book?bookId={book_id}"
USER_AGENT = (
    "Mozilla/5.0 (compatible; webnovel-title-localization-lab/2.0; "
    "public metadata research)"
)
PARSER_VERSION = "official-metadata-v1.0"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)


def atomic_write_text(path: Path, content: str) -> None:
    atomic_write_bytes(path, content.encode("utf-8"))


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        for key in ("name", "Name", "AuthorName", "TranslatorName"):
            if value.get(key):
                return clean_text(value[key])
        return ""
    return re.sub(r"[ \t]+", " ", html.unescape(str(value))).strip()


class MetadataHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.meta: dict[str, str] = {}
        self.json_ld_blocks: list[str] = []
        self._in_json_ld = False
        self._json_ld_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = {key.lower(): value or "" for key, value in attrs}
        if tag.lower() == "meta":
            key = attributes.get("property") or attributes.get("name")
            if key and attributes.get("content"):
                self.meta[key.lower()] = attributes["content"]
        if tag.lower() == "script" and attributes.get("type", "").lower() == "application/ld+json":
            self._in_json_ld = True
            self._json_ld_parts = []

    def handle_data(self, data: str) -> None:
        if self._in_json_ld:
            self._json_ld_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script" and self._in_json_ld:
            self.json_ld_blocks.append("".join(self._json_ld_parts))
            self._in_json_ld = False
            self._json_ld_parts = []


def find_book_json_ld(blocks: list[str]) -> dict[str, Any]:
    for block in blocks:
        try:
            payload = json.loads(block.strip())
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(payload, dict) and isinstance(payload.get("@graph"), list):
            candidates = payload["@graph"]
        elif isinstance(payload, list):
            candidates = payload
        else:
            candidates = [payload]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            kinds = candidate.get("@type", [])
            if not isinstance(kinds, list):
                kinds = [kinds]
            if any(str(kind).lower() == "book" for kind in kinds):
                return candidate
    return {}


def parse_qidian_html(content: bytes, source_url: str, raw_path: Path) -> dict[str, Any]:
    page = content.decode("utf-8-sig", errors="strict")
    parser = MetadataHTMLParser()
    parser.feed(page)
    book = find_book_json_ld(parser.json_ld_blocks)
    identifier = book.get("identifier", {}) if isinstance(book.get("identifier"), dict) else {}
    book_id = clean_text(identifier.get("value"))
    if not book_id:
        match = re.search(r"/book/(\d+)", source_url)
        book_id = match.group(1) if match else ""
    title = clean_text(book.get("name") or parser.meta.get("og:novel:book_name"))
    author = clean_text(book.get("author") or parser.meta.get("og:novel:author"))
    synopsis = clean_text(book.get("description") or parser.meta.get("og:description"))
    genre = clean_text(book.get("genre") or parser.meta.get("og:novel:category"))
    if not book_id or not title:
        raise ValueError("Qidian response does not contain a valid Book JSON-LD record")
    meta_description = parser.meta.get("description", "")
    chapter_match = re.search(r"已更新\s*([\d,]+)\s*章", meta_description)
    chapter_count = int(chapter_match.group(1).replace(",", "")) if chapter_match else None
    status = parser.meta.get("og:novel:status", "")
    return {
        "source": "qidian",
        "source_id": book_id,
        "source_url": clean_text(book.get("url")) or source_url,
        "canonical_url": clean_text(book.get("sameAs")) or f"https://www.qidian.com/book/{book_id}/",
        "language": clean_text(book.get("inLanguage")) or "zh-CN",
        "title": title,
        "author": author,
        "genre": genre,
        "synopsis": synopsis,
        "status": status,
        "chapter_count": chapter_count,
        "published_at": clean_text(book.get("datePublished")),
        "modified_at": clean_text(book.get("dateModified")),
        "cover_url": clean_text(book.get("image") or parser.meta.get("og:image")),
        "translators": [],
        "editors": [],
        "raw_path": str(raw_path.resolve()),
        "raw_sha256": sha256_bytes(content),
        "parser_version": PARSER_VERSION,
    }


def person_names(value: Any, field: str) -> list[str]:
    if not isinstance(value, list):
        return []
    names: list[str] = []
    for item in value:
        name = clean_text(item.get(field)) if isinstance(item, dict) else clean_text(item)
        if name and name not in names:
            names.append(name)
    return names


def parse_webnovel_json(content: bytes, source_url: str, raw_path: Path) -> dict[str, Any]:
    payload = json.loads(content.decode("utf-8-sig"))
    data = payload.get("Data") if isinstance(payload, dict) else None
    if payload.get("Result") != 0 or not isinstance(data, dict):
        raise ValueError(f"WebNovel API failure: {clean_text(payload.get('Message')) or 'invalid data'}")
    book_id = clean_text(data.get("BookId"))
    title = clean_text(data.get("BookName"))
    if not book_id or not title:
        raise ValueError("WebNovel response does not contain BookId and BookName")
    trans_info = data.get("TransInfo") if isinstance(data.get("TransInfo"), dict) else {}
    status_code = data.get("Status")
    return {
        "source": "webnovel",
        "source_id": book_id,
        "source_url": f"https://www.webnovel.com/book/{book_id}",
        "metadata_api_url": source_url,
        "language": clean_text(data.get("LanguageName")) or "en",
        "title": title,
        "author": clean_text(data.get("AuthorInfo")),
        "genre": clean_text(data.get("CategoryName")),
        "synopsis": clean_text(data.get("Description")),
        "status": "completed" if status_code == 50 else "ongoing",
        "status_code": status_code,
        "chapter_count": data.get("ChapterNum"),
        "published_at": "",
        "modified_at": "",
        "cover_url": f"https://book-pic.webnovel.com/bookcover/{book_id}",
        "translators": person_names(trans_info.get("Translators"), "TranslatorName"),
        "editors": person_names(trans_info.get("Editors"), "TranslatorName"),
        "is_mtl": bool(data.get("MTL")),
        "raw_path": str(raw_path.resolve()),
        "raw_sha256": sha256_bytes(content),
        "parser_version": PARSER_VERSION,
    }


def fetch_bytes(url: str, timeout: int) -> bytes:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json,text/html;q=0.9,*/*;q=0.5",
            "Accept-Encoding": "identity",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code != 403 or "idruid.webnovel.com" not in url:
            raise

    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("WebNovel returned HTTP 403 and curl is unavailable")
    completed = subprocess.run(
        [curl, "-sS", "-L", "--compressed", "--max-time", str(timeout), "-A", USER_AGENT, url],
        check=False,
        capture_output=True,
    )
    if completed.returncode:
        message = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl failed with exit code {completed.returncode}: {message}")
    return completed.stdout


def append_log(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def acquire_one(
    *,
    source: str,
    source_id: str,
    url: str,
    raw_path: Path,
    parser: Callable[[bytes, str, Path], dict[str, Any]],
    log_path: Path,
    refresh: bool,
    attempts: int,
    timeout: int,
    delay: float,
) -> tuple[dict[str, Any] | None, str]:
    if raw_path.exists() and not refresh:
        try:
            record = parser(raw_path.read_bytes(), url, raw_path)
            record["fetched_at"] = datetime.fromtimestamp(
                raw_path.stat().st_mtime, tz=timezone.utc
            ).isoformat(timespec="seconds")
            record["cache_status"] = "reused"
            return record, ""
        except (ValueError, UnicodeError, json.JSONDecodeError):
            pass

    last_error = ""
    for attempt in range(1, attempts + 1):
        started_at = utc_now()
        try:
            content = fetch_bytes(url, timeout)
            atomic_write_bytes(raw_path, content)
            record = parser(content, url, raw_path)
            record["fetched_at"] = utc_now()
            record["cache_status"] = "fetched"
            append_log(
                log_path,
                {
                    "source": source,
                    "source_id": source_id,
                    "url": url,
                    "attempt": attempt,
                    "status": "success",
                    "started_at": started_at,
                    "finished_at": utc_now(),
                    "bytes": len(content),
                    "sha256": sha256_bytes(content),
                },
            )
            time.sleep(delay + random.uniform(0, max(0.05, delay * 0.2)))
            return record, ""
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, UnicodeError, json.JSONDecodeError) as error:
            last_error = str(error)
            append_log(
                log_path,
                {
                    "source": source,
                    "source_id": source_id,
                    "url": url,
                    "attempt": attempt,
                    "status": "error",
                    "error": last_error,
                    "started_at": started_at,
                    "finished_at": utc_now(),
                },
            )
            if attempt < attempts:
                time.sleep((2 ** (attempt - 1)) + random.uniform(0, 0.25))
    return None, last_error


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    content = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    atomic_write_text(path, content)


def load_seed(path: Path) -> tuple[list[str], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    qidian_ids = sorted({row.get("qidianBookId", "").strip() for row in rows if row.get("qidianBookId", "").strip()})
    webnovel_ids = sorted({row.get("webnovelBookId", "").strip() for row in rows if row.get("webnovelBookId", "").strip()})
    return qidian_ids, webnovel_ids


def crawl_source(
    *,
    source: str,
    source_ids: list[str],
    cache_dir: Path,
    refresh: bool,
    attempts: int,
    timeout: int,
    delay: float,
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if source == "qidian":
        template, suffix, parser = QIDIAN_URL, ".html", parse_qidian_html
    else:
        template, suffix, parser = WEBNOVEL_URL, ".json", parse_webnovel_json
    log_path = cache_dir / "logs" / f"requests-{datetime.now(timezone.utc):%Y%m%d}.jsonl"
    records: list[dict[str, Any]] = []
    failures: dict[str, str] = {}
    for index, source_id in enumerate(source_ids, 1):
        raw_path = cache_dir / "raw" / source / f"{source_id}{suffix}"
        record, error = acquire_one(
            source=source,
            source_id=source_id,
            url=template.format(book_id=source_id),
            raw_path=raw_path,
            parser=parser,
            log_path=log_path,
            refresh=refresh,
            attempts=attempts,
            timeout=timeout,
            delay=delay,
        )
        if record:
            records.append(record)
        else:
            failures[source_id] = error
        if index % 10 == 0 or index == len(source_ids):
            print(f"{source}: {index}/{len(source_ids)} success={len(records)} failures={len(failures)}", flush=True)
    return records, failures


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=Path, default=DEFAULT_SEED)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--source", choices=("all", "qidian", "webnovel"), default="all")
    parser.add_argument("--limit", type=int, default=0, help="optional per-source seed limit")
    parser.add_argument("--delay", type=float, default=0.45)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--refresh", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    qidian_ids, webnovel_ids = load_seed(args.seed)
    if args.limit:
        qidian_ids = qidian_ids[: args.limit]
        webnovel_ids = webnovel_ids[: args.limit]
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    all_records: dict[str, list[dict[str, Any]]] = {"qidian": [], "webnovel": []}
    all_failures: dict[str, dict[str, str]] = {"qidian": {}, "webnovel": {}}
    requested_sources = ("qidian", "webnovel") if args.source == "all" else (args.source,)
    source_ids = {"qidian": qidian_ids, "webnovel": webnovel_ids}
    for source in requested_sources:
        records, failures = crawl_source(
            source=source,
            source_ids=source_ids[source],
            cache_dir=args.cache_dir,
            refresh=args.refresh,
            attempts=args.attempts,
            timeout=args.timeout,
            delay=args.delay,
        )
        all_records[source] = sorted(records, key=lambda item: int(item["source_id"]))
        all_failures[source] = failures
        write_jsonl(args.cache_dir / "normalized" / f"{source}.jsonl", all_records[source])

    manifest = {
        "seed_path": str(args.seed.resolve()),
        "seed_sha256": sha256_file(args.seed),
        "cache_dir": str(args.cache_dir.resolve()),
        "requested_sources": list(requested_sources),
        "seed_counts": {"qidian": len(qidian_ids), "webnovel": len(webnovel_ids)},
        "success_counts": {source: len(all_records[source]) for source in requested_sources},
        "failure_counts": {source: len(all_failures[source]) for source in requested_sources},
        "failures": {source: all_failures[source] for source in requested_sources},
        "generated_at": utc_now(),
        "parser_version": PARSER_VERSION,
        "scope": "public book metadata only; no login, captcha solving, or chapter content",
    }
    atomic_write_text(
        args.cache_dir / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
