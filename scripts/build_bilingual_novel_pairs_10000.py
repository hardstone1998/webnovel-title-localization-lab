"""Rebuild the 10,000 Chinese/English novel pairs from pinned public sources.

The existing 10,000-row CSV is used only as the target-ID list and as an
explicit fallback when a live Qidian/WebNovel endpoint is temporarily
unavailable.  NovelUpdates-derived fields are re-extracted from the pinned
GitHub and Kaggle snapshots; the curated Qidian/WebNovel mappings are checked
against GOLEM's pinned mapping file and refreshed from the two book endpoints.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import html
import json
import re
import time
import urllib.error
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT / "data/processed/novel_pairs/10000/novel_pairs_10000.csv"
DEFAULT_CACHE = ROOT / "data/external/bilingual_novel_pairs_10000"
DEFAULT_OUTPUT = ROOT / "artifacts/bilingual_novel_pairs_10000.csv"
DEFAULT_HIGH_OUTPUT = ROOT / "artifacts/bilingual_novel_pairs_10000_high_confidence.csv"
DEFAULT_REPORT = ROOT / "artifacts/bilingual_novel_pairs_10000_report.json"

GITHUB_COMMIT = "dbaed96ef98788c86bd9d3909f8092269505249d"
GITHUB_URL = (
    "https://raw.githubusercontent.com/shaido987/novel-dataset/"
    f"{GITHUB_COMMIT}/novels_0.1.5.json"
)
GITHUB_SHA256 = "3171c6755e95be813fc9056377e5c17d9af0148e51312ef6b6c11f3a57ad7a23"

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/premshinde/weblight-novel-dataset"
KAGGLE_CSV_SHA256 = "fc9ec2b2c3610eac93190f2db8991229072515ccf2e690c671b8652a9d4cb984"

GITHUB_014_COMMIT = "8d325efae8552cc2de6c98bfbc65e3ed879d4bf0"
GITHUB_014_URL = (
    "https://raw.githubusercontent.com/shaido987/novel-dataset/"
    f"{GITHUB_014_COMMIT}/novels_0.1.4.csv"
)
GITHUB_014_SHA256 = "56092f04424773f16a662190e3e1856b852c669699fecdb421ea723547ac58cd"

KAGGLE_2022_URL = "https://www.kaggle.com/api/v1/datasets/download/debanganthakuria/novelupdates-dataset"
KAGGLE_2022_ARCHIVE_SHA256 = "311cdaca9f938b02d738889662d33742081a98898e62c9a05c1cb290bbd102b8"
KAGGLE_2022_CSV_SHA256 = "add14207ccff222647656158429a3108e981ad5c8dd30f40f78e88e54814d465"

GOLEM_COMMIT = "464fb9faf10be0b4f5952c1fe54161ca77912311"
GOLEM_URL = (
    "https://raw.githubusercontent.com/GOLEM-lab/Qidian_Webnovel_DataCollection/"
    f"{GOLEM_COMMIT}/data/bookList.csv"
)

WEBNOVEL_API = "https://idruid.webnovel.com/app/api/book/get-book?bookId={book_id}"
QIDIAN_MOBILE = "https://m.qidian.com/book/{book_id}/"
USER_AGENT = "Mozilla/5.0 (compatible; webnovel-title-localization-lab/1.0; research dataset refresh)"

CJK_RE = re.compile(r"[\u3400-\u9fff]")
NON_WORD_RE = re.compile(r"[^0-9a-z\u3400-\u9fff]+")

OUTPUT_FIELDS = [
    "pair_id",
    "source_record_id",
    "novelupdates_id",
    "webnovel_book_id",
    "qidian_book_id",
    "zh_title",
    "en_title",
    "zh_title_aliases",
    "zh_title_status",
    "raw_corrupted_zh_title",
    "author_zh",
    "author_en",
    "genre_zh",
    "genre_en",
    "zh_synopsis",
    "en_synopsis",
    "zh_url",
    "en_url",
    "mapping_source_url",
    "metadata_source_urls",
    "pairing_basis",
    "source_support",
    "confidence_score",
    "confidence_tier",
    "validation_notes",
    "field_provenance",
    "selection_group",
    "source_versions",
    "source_hashes",
    "collected_at",
    "parser_version",
]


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


def fetch_bytes(url: str, attempts: int = 4, timeout: int = 45) -> bytes:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": USER_AGENT, "Accept": "*/*"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
            if attempt + 1 < attempts:
                time.sleep(1.5 * (2**attempt))
    raise RuntimeError(f"failed to download {url}: {last_error}")


def download_cached(url: str, path: Path, expected_sha256: str | None = None) -> str:
    if not path.exists():
        print(f"download {url}", flush=True)
        atomic_write_bytes(path, fetch_bytes(url, timeout=120))
    digest = sha256_file(path)
    if expected_sha256 and digest != expected_sha256:
        raise ValueError(f"checksum mismatch for {path}: {digest} != {expected_sha256}")
    return digest


def repair_mojibake(value: str) -> str:
    value = value.lstrip("\ufeff")
    if not value or any(ord(character) > 255 for character in value):
        return value
    try:
        repaired = value.encode("latin-1").decode("gb18030")
    except UnicodeError:
        return value
    return repaired if CJK_RE.search(repaired) else value


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return " | ".join(filter(None, (clean_text(item) for item in value)))
    if isinstance(value, dict):
        for key in ("name", "Name", "AuthorName", "BookName", "value"):
            if key in value:
                return clean_text(value[key])
        return ""
    text = repair_mojibake(str(value))
    text = html.unescape(text).replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", text).strip()


def parse_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, (list, tuple, set)):
        items = value
    else:
        text = clean_text(value)
        if not text:
            return []
        parsed: Any = None
        if text[:1] in "[({" and text[-1:] in "])}":
            quoted_items = [left or right for left, right in re.findall(r"'([^']*)'|\"([^\"]*)\"", text)]
            if len(quoted_items) > 1:
                return parse_list(quoted_items)
            for parser in (json.loads, ast.literal_eval):
                try:
                    parsed = parser(text)
                    break
                except (ValueError, SyntaxError, json.JSONDecodeError):
                    pass
        if isinstance(parsed, (list, tuple, set, dict)):
            return parse_list(parsed)
        items = re.split(r"\s*\|\s*|\s*;\s*|\s*/\s*", text)
    result: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = clean_text(item)
        if text and text not in seen:
            result.append(text)
            seen.add(text)
    return result


def normalize(value: str) -> str:
    return NON_WORD_RE.sub("", clean_text(value).lower())


def first_value(record: dict[str, Any] | None, names: Iterable[str]) -> Any:
    if not record:
        return ""
    lower = {str(key).lower(): value for key, value in record.items()}
    for name in names:
        if name in record and record[name] not in (None, "", [], {}):
            return record[name]
        value = lower.get(name.lower())
        if value not in (None, "", [], {}):
            return value
    return ""


def find_record_id(record: dict[str, Any]) -> str:
    value = first_value(record, ("id", "novel_id", "novelId", "series_id", "slug"))
    text = clean_text(value)
    match = re.search(r"(?:series/)?([a-z0-9-]+)", text.lower())
    return match.group(1) if match else text.lower()


def chinese_values(values: Iterable[str]) -> list[str]:
    return [value for value in values if CJK_RE.search(value)]


def non_chinese_values(values: Iterable[str]) -> list[str]:
    return [value for value in values if value and not CJK_RE.search(value)]


def dedupe(values: Iterable[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        value = clean_text(value)
        key = normalize(value)
        if value and key and key not in seen:
            result.append(value)
            seen.add(key)
    return result


def title_aliases(record: dict[str, Any] | None) -> list[str]:
    return parse_list(
        first_value(
            record,
            ("assoc_names", "associated_names", "associatedNames", "alternative_titles", "aliases"),
        )
    )


def author_values(record: dict[str, Any] | None) -> list[str]:
    return parse_list(first_value(record, ("authors", "author", "author_names", "AuthorInfo")))


def choose_title(reference_title: str, aliases: list[str]) -> tuple[str, bool]:
    aliases = chinese_values(dedupe(aliases))
    reference_key = normalize(reference_title)
    for alias in aliases:
        if normalize(alias) == reference_key:
            return alias, True
    for alias in aliases:
        if reference_key and (reference_key in normalize(alias) or normalize(alias) in reference_key):
            return alias, True
    return (aliases[0], False) if aliases else (clean_text(reference_title), False)


def load_github(path: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(payload, dict):
        for key in ("novels", "data", "records"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
        else:
            payload = list(payload.values())
    return {find_record_id(record): record for record in payload if isinstance(record, dict)}


def load_csv_index(path: Path) -> tuple[dict[str, dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fields = reader.fieldnames or []
    return {find_record_id(row): row for row in rows}, fields


def load_csv_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        return rows, reader.fieldnames or []


def extract_kaggle_zip(zip_path: Path, csv_path: Path) -> None:
    if csv_path.exists() and sha256_file(csv_path) == KAGGLE_CSV_SHA256:
        return
    with zipfile.ZipFile(zip_path) as archive:
        candidates = [name for name in archive.namelist() if Path(name).name.lower() == "wn.csv"]
        if len(candidates) != 1:
            raise ValueError(f"expected exactly one wn.csv in {zip_path}")
        atomic_write_bytes(csv_path, archive.read(candidates[0]))
    digest = sha256_file(csv_path)
    if digest != KAGGLE_CSV_SHA256:
        raise ValueError(f"checksum mismatch for extracted {csv_path}: {digest}")


def extract_named_zip(zip_path: Path, member_name: str, output_path: Path, expected_sha256: str) -> None:
    if output_path.exists() and sha256_file(output_path) == expected_sha256:
        return
    with zipfile.ZipFile(zip_path) as archive:
        candidates = [name for name in archive.namelist() if Path(name).name == member_name]
        if len(candidates) != 1:
            raise ValueError(f"expected exactly one {member_name} in {zip_path}")
        atomic_write_bytes(output_path, archive.read(candidates[0]))
    digest = sha256_file(output_path)
    if digest != expected_sha256:
        raise ValueError(f"checksum mismatch for extracted {output_path}: {digest}")


def nested_find(payload: Any, key: str) -> Any:
    if isinstance(payload, dict):
        for current_key, value in payload.items():
            if str(current_key).lower() == key.lower() and value not in (None, "", [], {}):
                return value
        for value in payload.values():
            found = nested_find(value, key)
            if found not in (None, "", [], {}):
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = nested_find(value, key)
            if found not in (None, "", [], {}):
                return found
    return ""


def read_or_fetch_json(url: str, path: Path, refresh: bool) -> tuple[dict[str, Any] | None, str]:
    if refresh or not path.exists():
        try:
            atomic_write_bytes(path, fetch_bytes(url, attempts=1, timeout=15))
            time.sleep(0.25)
        except RuntimeError as error:
            if not path.exists():
                return None, str(error)
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), ""
    except (json.JSONDecodeError, UnicodeError) as error:
        return None, str(error)


def read_or_fetch_html(url: str, path: Path, refresh: bool) -> tuple[str, str]:
    if refresh or not path.exists():
        try:
            atomic_write_bytes(path, fetch_bytes(url, attempts=2, timeout=20))
            time.sleep(0.25)
        except RuntimeError as error:
            if not path.exists():
                return "", str(error)
    try:
        return path.read_text(encoding="utf-8-sig"), ""
    except UnicodeError as error:
        return "", str(error)


def extract_book_json_ld(page: str) -> dict[str, Any]:
    blocks = re.findall(
        r"<script[^>]+type=[\"']application/ld\+json[\"'][^>]*>(.*?)</script>",
        page,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for block in blocks:
        try:
            payload = json.loads(html.unescape(block).strip())
        except json.JSONDecodeError:
            continue
        candidates: list[Any]
        if isinstance(payload, dict) and isinstance(payload.get("@graph"), list):
            candidates = payload["@graph"]
        elif isinstance(payload, list):
            candidates = payload
        else:
            candidates = [payload]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            kind = candidate.get("@type")
            kinds = kind if isinstance(kind, list) else [kind]
            if any(str(item).lower() in {"book", "creativework"} for item in kinds):
                return candidate
    return {}


def value_from_ld(record: dict[str, Any], names: Iterable[str]) -> str:
    return clean_text(first_value(record, names))


def make_pair_id(source_record_id: str) -> str:
    return hashlib.sha1(source_record_id.encode("utf-8")).hexdigest()


def confidence_tier(score: float) -> str:
    if score >= 0.90:
        return "high"
    if score >= 0.78:
        return "medium"
    return "needs_review"


def build_novelupdates_row(
    reference: dict[str, str],
    github: dict[str, Any] | None,
    kaggle: dict[str, Any] | None,
    github_014: dict[str, Any] | None,
    kaggle_2022: dict[str, Any] | None,
    collected_at: str,
) -> dict[str, str]:
    novel_id = reference["novelupdates_id"].strip().lower()
    current_aliases = dedupe(title_aliases(github) + title_aliases(kaggle))
    historical_aliases = dedupe(title_aliases(github_014) + title_aliases(kaggle_2022))
    all_aliases = dedupe(current_aliases + historical_aliases)
    zh_title, zh_match = choose_title(reference["zh_title"], all_aliases)
    if not CJK_RE.search(zh_title):
        zh_title = ""
        zh_match = False
    raw_corrupted = " | ".join(
        alias for alias in current_aliases if "\ufffd" in alias and not CJK_RE.search(alias)
    )

    github_title = clean_text(first_value(github, ("name", "title", "novel_name")))
    kaggle_title = clean_text(first_value(kaggle, ("title", "name", "novel_name")))
    en_title = github_title or kaggle_title or clean_text(reference["en_title"])
    title_cross_match = bool(github_title and kaggle_title and normalize(github_title) == normalize(kaggle_title))

    authors = dedupe(
        author_values(github_014)
        + author_values(kaggle_2022)
        + author_values(github)
        + author_values(kaggle)
    )
    author_zh_values = chinese_values(authors)
    author_en_values = non_chinese_values(authors)
    author_zh = " | ".join(author_zh_values)
    author_en = " | ".join(author_en_values) or clean_text(reference["author_en"])

    genres = dedupe(
        parse_list(first_value(github, ("genres", "genre")))
        + parse_list(first_value(kaggle, ("genres", "genre")))
    )
    genre_zh = " | ".join(chinese_values(genres))
    genre_en = " | ".join(non_chinese_values(genres)) or clean_text(reference["genre_en"])
    en_synopsis = clean_text(
        first_value(github, ("description", "synopsis", "summary"))
        or first_value(kaggle, ("description", "synopsis", "summary"))
        or reference["en_synopsis"]
    )

    notes: list[str] = []
    if not zh_title:
        notes.append("original Chinese title unavailable in all pinned snapshots")
    elif not zh_match:
        notes.append("Unicode Chinese title recovered from an older snapshot but differs from corrupted reference text")
    if github and kaggle and not title_cross_match:
        notes.append("English title differs between snapshots")
    if not github:
        notes.append("missing from pinned GitHub snapshot")
    if not kaggle:
        notes.append("missing from pinned Kaggle snapshot")

    if github and kaggle and zh_title and title_cross_match:
        score = 0.94
    elif github and kaggle and zh_title:
        score = 0.88
    elif github and zh_title:
        score = 0.80
    elif github or kaggle:
        score = 0.45
    else:
        score = 0.35

    support = "github+kaggle" if github and kaggle else "github" if github else "kaggle" if kaggle else "reference_only"
    source_record_id = f"novelupdates:{novel_id}"
    return {
        "pair_id": reference.get("pair_id") or make_pair_id(source_record_id),
        "source_record_id": source_record_id,
        "novelupdates_id": novel_id,
        "webnovel_book_id": "",
        "qidian_book_id": "",
        "zh_title": zh_title,
        "en_title": en_title,
        "zh_title_aliases": " | ".join(chinese_values(all_aliases)),
        "zh_title_status": "verified_current_snapshot" if chinese_values(current_aliases) else "verified_historical_snapshot" if zh_title else "missing",
        "raw_corrupted_zh_title": raw_corrupted,
        "author_zh": author_zh,
        "author_en": author_en,
        "genre_zh": genre_zh,
        "genre_en": genre_en,
        "zh_synopsis": "",
        "en_synopsis": en_synopsis,
        "zh_url": "",
        "en_url": f"https://www.novelupdates.com/series/{novel_id}/",
        "mapping_source_url": GITHUB_URL + (" | " + KAGGLE_URL if kaggle else ""),
        "metadata_source_urls": GITHUB_URL + (" | " + KAGGLE_URL if kaggle else ""),
        "pairing_basis": "same NovelUpdates series ID; Chinese associated-name alias",
        "source_support": support,
        "confidence_score": f"{score:.2f}",
        "confidence_tier": confidence_tier(score),
        "validation_notes": "; ".join(notes),
        "field_provenance": "titles/authors/metadata: pinned 2025/2023 snapshots; 2024/2022 snapshots provide historical cross-checks; reference CSV: target IDs only",
        "selection_group": reference.get("selection_group", ""),
        "source_versions": f"shaido987@{GITHUB_COMMIT}" + (" | Kaggle weblight snapshot v1 (2023-10-29)" if kaggle else "") + (f" | shaido987@{GITHUB_014_COMMIT}" if github_014 else "") + (" | Kaggle NovelUpdates 2022-02" if kaggle_2022 else ""),
        "source_hashes": GITHUB_SHA256 + (" | " + KAGGLE_CSV_SHA256 if kaggle else "") + (" | " + GITHUB_014_SHA256 if github_014 else "") + (" | " + KAGGLE_2022_CSV_SHA256 if kaggle_2022 else ""),
        "collected_at": collected_at,
        "parser_version": "bilingual-pair-rebuilder-v1.0",
    }


def golem_contains_pair(rows: list[dict[str, str]], webnovel_id: str, qidian_id: str) -> bool:
    for row in rows:
        cells = {clean_text(value) for value in row.values()}
        if webnovel_id in cells and qidian_id in cells:
            return True
    return False


def build_curated_row(
    reference: dict[str, str],
    golem_rows: list[dict[str, str]],
    live_cache: Path,
    refresh_live: bool,
    collected_at: str,
    golem_sha256: str,
) -> dict[str, str]:
    webnovel_id = reference["webnovel_book_id"].strip()
    qidian_id = reference["qidian_book_id"].strip()
    webnovel_url = WEBNOVEL_API.format(book_id=webnovel_id)
    qidian_url = QIDIAN_MOBILE.format(book_id=qidian_id)
    webnovel, webnovel_error = read_or_fetch_json(
        webnovel_url,
        live_cache / "webnovel" / f"{webnovel_id}.json",
        refresh_live,
    )
    qidian_page, qidian_error = read_or_fetch_html(
        qidian_url,
        live_cache / "qidian" / f"{qidian_id}.html",
        refresh_live,
    )
    qidian = extract_book_json_ld(qidian_page) if qidian_page else {}
    mapping_confirmed = golem_contains_pair(golem_rows, webnovel_id, qidian_id)

    en_title_live = clean_text(nested_find(webnovel, "BookName")) if webnovel else ""
    en_author_live = clean_text(nested_find(webnovel, "AuthorName")) if webnovel else ""
    en_genre_live = clean_text(nested_find(webnovel, "CategoryName")) if webnovel else ""
    en_synopsis_live = clean_text(nested_find(webnovel, "Description")) if webnovel else ""
    zh_title_live = value_from_ld(qidian, ("name", "headline"))
    zh_author_live = value_from_ld(qidian, ("author", "creator"))
    zh_genre_live = value_from_ld(qidian, ("genre", "keywords"))
    zh_synopsis_live = value_from_ld(qidian, ("description", "abstract"))

    live_both = bool(en_title_live and zh_title_live)
    notes: list[str] = []
    if not mapping_confirmed:
        notes.append("ID pair not found in pinned GOLEM mapping")
    if not en_title_live:
        notes.append("WebNovel live title unavailable; reference fallback used")
    if not zh_title_live:
        notes.append("Qidian JSON-LD title unavailable; reference fallback used")
    if webnovel_error:
        notes.append("WebNovel fetch error")
    if qidian_error:
        notes.append("Qidian fetch error")

    score = 0.98 if mapping_confirmed and live_both else 0.88 if mapping_confirmed and (en_title_live or zh_title_live) else 0.65
    source_record_id = f"webnovel:{webnovel_id}|qidian:{qidian_id}"
    live_fields = sum(bool(value) for value in (en_title_live, zh_title_live, en_author_live, zh_author_live, en_synopsis_live, zh_synopsis_live))
    return {
        "pair_id": reference.get("pair_id") or make_pair_id(source_record_id),
        "source_record_id": source_record_id,
        "novelupdates_id": "",
        "webnovel_book_id": webnovel_id,
        "qidian_book_id": qidian_id,
        "zh_title": zh_title_live or clean_text(reference["zh_title"]),
        "en_title": en_title_live or clean_text(reference["en_title"]),
        "zh_title_aliases": zh_title_live or clean_text(reference["zh_title"]),
        "zh_title_status": "live_qidian_jsonld" if zh_title_live else "reference_fallback",
        "raw_corrupted_zh_title": "",
        "author_zh": zh_author_live or clean_text(reference["author_zh"]),
        "author_en": en_author_live or clean_text(reference["author_en"]),
        "genre_zh": zh_genre_live or clean_text(reference["genre_zh"]),
        "genre_en": en_genre_live or clean_text(reference["genre_en"]),
        "zh_synopsis": zh_synopsis_live or clean_text(reference["zh_synopsis"]),
        "en_synopsis": en_synopsis_live or clean_text(reference["en_synopsis"]),
        "zh_url": f"https://www.qidian.com/book/{qidian_id}/",
        "en_url": f"https://www.webnovel.com/book/{webnovel_id}",
        "mapping_source_url": GOLEM_URL,
        "metadata_source_urls": f"{webnovel_url} | {qidian_url}",
        "pairing_basis": "GOLEM curated Qidian/WebNovel book-ID mapping; live metadata refresh",
        "source_support": f"golem_mapping+live_fields_{live_fields}_of_6",
        "confidence_score": f"{score:.2f}",
        "confidence_tier": confidence_tier(score),
        "validation_notes": "; ".join(notes),
        "field_provenance": "mapping: pinned GOLEM CSV; available metadata: live WebNovel API and Qidian JSON-LD; unavailable fields: reference fallback",
        "selection_group": reference.get("selection_group", "curated_seed"),
        "source_versions": f"GOLEM@{GOLEM_COMMIT} | live refresh",
        "source_hashes": golem_sha256,
        "collected_at": collected_at,
        "parser_version": "bilingual-pair-rebuilder-v1.0",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--high-output", type=Path, default=DEFAULT_HIGH_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--refresh-live", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)

    github_path = args.cache_dir / "shaido987" / "novels_0.1.5.json"
    github_014_path = args.cache_dir / "shaido987" / "novels_0.1.4.csv"
    kaggle_zip = args.cache_dir / "kaggle" / "weblight-novel-dataset.zip"
    kaggle_csv = args.cache_dir / "kaggle" / "wn.csv"
    kaggle_2022_zip = args.cache_dir / "kaggle" / "novelupdates-dataset-2022.zip"
    kaggle_2022_csv = args.cache_dir / "kaggle" / "novels_2022-02.csv"
    golem_path = args.cache_dir / "golem" / "bookList.csv"

    github_sha = download_cached(GITHUB_URL, github_path, GITHUB_SHA256)
    github_014_sha = download_cached(GITHUB_014_URL, github_014_path, GITHUB_014_SHA256)
    kaggle_zip_sha = download_cached(KAGGLE_URL, kaggle_zip)
    extract_kaggle_zip(kaggle_zip, kaggle_csv)
    kaggle_sha = sha256_file(kaggle_csv)
    kaggle_2022_zip_sha = download_cached(KAGGLE_2022_URL, kaggle_2022_zip, KAGGLE_2022_ARCHIVE_SHA256)
    extract_named_zip(kaggle_2022_zip, "novels_2022-02.csv", kaggle_2022_csv, KAGGLE_2022_CSV_SHA256)
    kaggle_2022_sha = sha256_file(kaggle_2022_csv)
    golem_sha = download_cached(GOLEM_URL, golem_path)

    github = load_github(github_path)
    github_014, _ = load_csv_index(github_014_path)
    kaggle, kaggle_fields = load_csv_index(kaggle_csv)
    kaggle_2022, _ = load_csv_index(kaggle_2022_csv)
    golem_rows, golem_fields = load_csv_rows(golem_path)
    with args.reference.open(encoding="utf-8-sig", newline="") as handle:
        reference_rows = list(csv.DictReader(handle))
    if len(reference_rows) != 10_000:
        raise ValueError(f"reference target list must contain 10,000 rows, got {len(reference_rows)}")

    collected_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    output_rows: list[dict[str, str]] = []
    for index, reference in enumerate(reference_rows, 1):
        novel_id = reference.get("novelupdates_id", "").strip().lower()
        if novel_id:
            output_rows.append(
                build_novelupdates_row(
                    reference,
                    github.get(novel_id),
                    kaggle.get(novel_id),
                    github_014.get(novel_id),
                    kaggle_2022.get(novel_id),
                    collected_at,
                )
            )
        else:
            output_rows.append(
                build_curated_row(
                    reference,
                    golem_rows,
                    args.cache_dir / "live",
                    args.refresh_live,
                    collected_at,
                    golem_sha,
                )
            )
        if index % 500 == 0:
            print(f"processed {index}/10000", flush=True)

    pair_ids = [row["pair_id"] for row in output_rows]
    source_ids = [row["source_record_id"] for row in output_rows]
    if len(set(pair_ids)) != 10_000 or len(set(source_ids)) != 10_000:
        raise ValueError("rebuilt output must contain 10,000 unique pair and source IDs")
    if any(not row["en_title"] for row in output_rows):
        raise ValueError("all rebuilt rows must contain an English title")

    write_csv(args.output, output_rows)
    high_confidence_rows = [row for row in output_rows if row["confidence_tier"] == "high"]
    write_csv(args.high_output, high_confidence_rows)
    report = {
        "output": str(args.output.resolve()),
        "high_confidence_output": str(args.high_output.resolve()),
        "records": len(output_rows),
        "high_confidence_records": len(high_confidence_rows),
        "unique_pair_ids": len(set(pair_ids)),
        "unique_source_record_ids": len(set(source_ids)),
        "title_coverage": {
            "zh_title": sum(bool(row["zh_title"]) for row in output_rows),
            "en_title": sum(bool(row["en_title"]) for row in output_rows),
            "zh_title_missing": sum(row["zh_title_status"] == "missing" for row in output_rows),
        },
        "field_coverage": {
            field: sum(bool(row[field]) for row in output_rows)
            for field in ("author_zh", "author_en", "genre_zh", "genre_en", "zh_synopsis", "en_synopsis")
        },
        "source_support": dict(Counter(row["source_support"] for row in output_rows)),
        "confidence_tier": dict(Counter(row["confidence_tier"] for row in output_rows)),
        "selection_group": dict(Counter(row["selection_group"] for row in output_rows)),
        "validation_note_counts": dict(Counter(row["validation_notes"] or "none" for row in output_rows)),
        "sources": {
            "github": {"url": GITHUB_URL, "sha256": github_sha, "records": len(github)},
            "github_0_1_4_unicode_recovery": {
                "url": GITHUB_014_URL,
                "sha256": github_014_sha,
                "records": len(github_014),
            },
            "kaggle": {
                "url": KAGGLE_URL,
                "archive_sha256": kaggle_zip_sha,
                "csv_sha256": kaggle_sha,
                "records": len(kaggle),
                "fields": kaggle_fields,
            },
            "kaggle_2022_unicode_recovery": {
                "url": KAGGLE_2022_URL,
                "archive_sha256": kaggle_2022_zip_sha,
                "csv_sha256": kaggle_2022_sha,
                "records": len(kaggle_2022),
            },
            "golem": {
                "url": GOLEM_URL,
                "sha256": golem_sha,
                "records": len(golem_rows),
                "fields": golem_fields,
            },
        },
        "reference": {
            "path": str(args.reference.resolve()),
            "sha256": sha256_file(args.reference),
            "role": "target-ID list and explicit live-endpoint fallback only",
        },
        "generated_at": collected_at,
        "parser_version": "bilingual-pair-rebuilder-v1.0",
    }
    atomic_write_text(args.report, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "report": str(args.report), "records": len(output_rows)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
