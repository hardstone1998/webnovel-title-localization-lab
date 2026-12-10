"""Build an audited, synopsis-repaired inventory without generating or training.

Uses local official caches only. Run with an environment containing BeautifulSoup
(the existing recover_catalog_synopses parser dependency).
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlparse

try:
    from scripts.clean_catalog_reward_data import clean, key
    from scripts.export_catalog_reward_pairs import exclusion_keys, source_digest
    from scripts.recover_catalog_synopses import recover
except ModuleNotFoundError:
    from clean_catalog_reward_data import clean, key
    from export_catalog_reward_pairs import exclusion_keys, source_digest
    from recover_catalog_synopses import recover


ROOT = Path(__file__).resolve().parents[1]
DOMAINS = {"webnovel": "webnovel.com", "tapread": "tapread.com",
           "wuxiaworld": "wuxiaworld.com", "17k": "17k.com", "qidian": "qidian.com"}


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def work_id(row):
    return f"{row['source']}:{row['source_id']}"


def recover_chinese_body(row, path):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_text(encoding="utf-8-sig"), "html.parser")
    canonical = soup.find("link", rel="canonical")
    og = soup.find("meta", property="og:url")
    url = canonical.get("href", "") if canonical else og.get("content", "") if og else ""
    expected = urlparse(row["source_url"])
    actual = urlparse(url)
    domain = DOMAINS[row["source"]]
    if (not actual.hostname or not (actual.hostname == domain or actual.hostname.endswith("." + domain))
            or actual.path.rstrip("/") != expected.path.rstrip("/")):
        return None, "canonical_identity_not_verified"
    nodes = (soup.select("p.intro") if row["source"] == "17k" else
             soup.find_all("div", class_=lambda c: c and c.startswith("_bookDesc_")))
    prefix = key(clean(row["synopsis"]).rstrip(".…"))[:80]
    matches = {clean(n.get_text(" ", strip=True)) for n in nodes
               if prefix and key(clean(n.get_text(" ", strip=True))).startswith(prefix)}
    if len(matches) != 1:
        return None, "no_unique_prefix_matched_body_section"
    text = matches.pop()
    if len(text) < len(clean(row["synopsis"]).rstrip(".…")):
        return None, "body_section_shorter_than_existing"
    return text, "prefix_matched_visible_body_section"


def repair_source(row):
    """Return a derivative, retaining the old synopsis and all repair evidence."""
    updated = dict(row)
    old = str(row.get("synopsis") or "")
    synopsis = clean(old)
    path = Path(row["raw_path"])
    domain = DOMAINS[row["source"]]
    host = (urlparse(row["source_url"]).hostname or "").lower()
    blockers = []
    method = "normalize_existing_official_snapshot"
    verified = False
    reason = "not_a_supported_body_recovery_platform"
    if not (host == domain or host.endswith("." + domain)):
        blockers.append("official_domain_mismatch")
    elif not path.is_file():
        blockers.append("missing_raw_cache")
    elif file_sha(path) != row.get("raw_sha256"):
        blockers.append("raw_cache_hash_mismatch")
    else:
        verified = True
        if row["source"] == "webnovel":
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
            data = payload.get("Data", {})
            if (payload.get("Result") != 0 or
                    str(data.get("BookId")) != str(row["source_id"]) or
                    key(data.get("BookName")) != key(row["title"])):
                blockers.append("webnovel_cache_identity_mismatch")
            elif not isinstance(data.get("Description"), str) or not data["Description"].strip():
                blockers.append("webnovel_cache_missing_description")
            else:
                synopsis = clean(data["Description"])
                method = "verified_webnovel_api_description"
                reason = "official_api_description_rebuilt"
        elif row["source"] in ("tapread", "wuxiaworld"):
            result, reason = recover(row)
            if result:
                repaired = clean(result["synopsis"])
                # Never replace an existing longer synopsis with a shorter one.
                if len(repaired) >= len(synopsis.rstrip(".…")):
                    synopsis = repaired
                    method = "verified_official_visible_body_section"
                else:
                    blockers.append("body_section_shorter_than_existing")
            elif synopsis.endswith(("...", "…")):
                blockers.append("unresolved_shortened_synopsis")
        elif synopsis.endswith(("...", "…")) or len(synopsis) < 40:
            result, reason = recover_chinese_body(row, path)
            if result is not None:
                synopsis = result
                method = "verified_official_visible_body_section"
    if synopsis.endswith(("...", "…")):
        blockers.append("terminal_ellipsis_needs_review")
    if len(synopsis) < 40:
        blockers.append("synopsis_under_40_characters")
    if "\ufffd" in synopsis:
        blockers.append("replacement_character")
    updated["title"] = clean(row["title"])
    updated["synopsis"] = synopsis
    updated["genre"] = clean(row.get("genre"))
    updated["work_id"] = work_id(row)
    updated["record_origin"] = "official_platform_metadata"
    updated["synopsis_audit"] = {
        "original_synopsis": old, "original_normalized_sha256": text_sha(clean(old)),
        "current_synopsis_sha256": text_sha(synopsis), "method": method,
        "recovery_result": reason, "raw_cache_hash_verified": verified,
        "normalized_text_changed": synopsis != clean(old), "raw_text_changed": synopsis != old,
        "expanded": len(key(synopsis)) > len(key(old.rstrip(".…"))),
        "old_characters": len(clean(old)), "current_characters": len(synopsis),
        "semantic_completeness_reviewed": False, "review_reasons": sorted(set(blockers)),
    }
    return updated


def current_context(row):
    synopsis = row["synopsis"]
    if row.get("language", "").startswith("en") and row["title"]:
        synopsis = re.sub(re.escape(row["title"]), "[this novel]", synopsis, flags=re.I)
    return {"synopsis": synopsis, "genre": row["genre"]}


def candidate_records(run, official):
    """Keep generated titles distinct from official titles; never infer a winner."""
    context = current_context(official)
    original = run.get("context", {})
    changed = clean(original.get("synopsis")) != context["synopsis"]
    state = "requires_reassessment_after_synopsis_change" if changed else "original_context_matches_current"
    result = []
    for candidate in run.get("candidates", []):
        result.append({
            "work_id": work_id(run), "source_platform": run["source"],
            "record_origin": "model_generated_title", "generator": run["model_id"],
            "candidate_id": candidate["candidate_id"], "title": candidate["title"],
            "original_label": candidate.get("label"), "preference": None,
            "human_reviewed": False, "generation_prompt_version": run.get("prompt_version"),
            "generation_created_at": run.get("created_at"),
            "generation_context_sha256": source_digest(original),
            "current_context_sha256": source_digest(context),
            "synopsis_context_status": state,
            "original_generation_status": run["status"],
            "current_source_review_reasons": official["synopsis_audit"]["review_reasons"],
            "frozen_title_overlap": official["frozen_title_overlap"],
        })
    return result


def build(root, out):
    if out.exists():
        raise ValueError("Use a new output directory; existing inventory is protected")
    source_files = [root / "data/external/official_novel_metadata/normalized" / f"{p}.jsonl"
                    for p in ("webnovel", "qidian")]
    source_files += [root / "data/external/official_publisher_catalogs/complete" / f"{p}.jsonl"
                     for p in ("tapread", "wuxiaworld", "17k")]
    generated_file = root / "artifacts/catalog_qwen3_20260919_remote/results.jsonl"
    frozen_file = root / "data/processed/novel_pairs/100/novel_pairs_100.jsonl"
    pair_folder = root / "data/processed/reward/catalog_rm_v2/training_release/training"
    pair_files = [pair_folder / f"{s}.jsonl" for s in ("train", "dev")]
    reference = root / "data/processed/novel_pairs/10000/novel_pairs_10000.jsonl"
    inputs = source_files + [generated_file, frozen_file, reference] + pair_files
    before = {str(p.relative_to(root)): file_sha(p) for p in inputs}
    frozen = exclusion_keys(read(frozen_file))
    official = {}
    for path in source_files:
        for original in read(path):
            row = repair_source(original)
            row["frozen_title_overlap"] = key(row["title"]) in frozen
            if row["work_id"] in official:
                raise ValueError("Duplicate official source work ID")
            official[row["work_id"]] = row
    runs = read(generated_file)
    if len({work_id(r) for r in runs}) != len(runs):
        raise ValueError("Duplicate Qwen work runs")
    candidates = []
    by_work = {}
    for run in runs:
        identifier = work_id(run)
        row = official[identifier]
        # Verify generated titles belong to this exact original source snapshot.
        if identifier not in by_work:
            by_work[identifier] = run
        if clean(run["published_title"]) != row["title"]:
            raise ValueError(f"Generation/official title mismatch: {identifier}")
        candidates.extend(candidate_records(run, row))
    source_originals = {work_id(r): r for p in source_files for r in read(p)}
    for run in runs:
        if run["source_sha256"] != source_digest(source_originals[work_id(run)]):
            raise ValueError(f"Generation source hash mismatch: {work_id(run)}")
    splits = defaultdict(set)
    for p in pair_files:
        for pair in read(p):
            splits[pair["metadata"]["work_id"]].add(pair["metadata"]["split"])
    if any(len(v) != 1 for v in splits.values()):
        raise ValueError("Existing weak pairs have cross-split work overlap")
    out.mkdir(parents=True)
    for platform in DOMAINS:
        write(out / "official" / f"{platform}.jsonl",
              [r for r in official.values() if r["source"] == platform])
    # Original contexts/prompts are immutable provenance, never replaced with repaired text.
    write(out / "generated/qwen_original_runs.jsonl", runs)
    write(out / "generated/qwen_title_candidates.jsonl", candidates)
    review = [r for r in official.values() if r["synopsis_audit"]["review_reasons"]]
    write(out / "review/synopsis_review.jsonl", review)
    registry = []
    cc = Counter(c["work_id"] for c in candidates)
    changed = Counter(c["work_id"] for c in candidates
                      if c["synopsis_context_status"] == "requires_reassessment_after_synopsis_change")
    for identifier, row in official.items():
        run = by_work.get(identifier)
        registry.append({"work_id": identifier, "platform": row["source"],
                         "published_title": row["title"], "source_url": row["source_url"],
                         "official_file": f"official/{row['source']}.jsonl",
                         "role": "target_platform" if row["source"] == "webnovel" else
                         "source_platform" if row.get("language", "").startswith("en") else
                         "chinese_context_support",
                         "synopsis_method": row["synopsis_audit"]["method"],
                         "synopsis_review_reasons": row["synopsis_audit"]["review_reasons"],
                         "frozen_title_overlap": row["frozen_title_overlap"],
                         "qwen_candidates": cc[identifier],
                         "qwen_candidates_needing_reassessment": changed[identifier],
                         "original_generation_status": run["status"] if run else None,
                         "existing_v2_weak_split": next(iter(splits[identifier]), None),
                         "training_ready": False})
    write(out / "work_registry.jsonl", registry)
    platform_summary = {}
    for platform in DOMAINS:
        rows = [r for r in official.values() if r["source"] == platform]
        cr = [r for r in candidates if r["source_platform"] == platform]
        platform_summary[platform] = {
            "official_works": len(rows),
            "raw_cache_verified": sum(r["synopsis_audit"]["raw_cache_hash_verified"] for r in rows),
            "synopsis_normalized_text_changed": sum(r["synopsis_audit"]["normalized_text_changed"] for r in rows),
            "synopsis_expanded": sum(r["synopsis_audit"]["expanded"] for r in rows),
            "synopsis_methods": dict(Counter(r["synopsis_audit"]["method"] for r in rows)),
            "synopsis_review_works": sum(bool(r["synopsis_audit"]["review_reasons"]) for r in rows),
            "review_reasons": dict(Counter(x for r in rows for x in r["synopsis_audit"]["review_reasons"])),
            "frozen_exact_title_overlap": sum(r["frozen_title_overlap"] for r in rows),
            "qwen_generated_works": len({r["work_id"] for r in cr}), "qwen_candidates": len(cr),
            "qwen_candidates_needing_reassessment": sum(r["synopsis_context_status"] ==
                                                         "requires_reassessment_after_synopsis_change" for r in cr),
        }
    refs = read(reference)
    reference_summary = {
        "records": len(refs), "with_webnovel_id": sum(bool(r.get("webnovel_book_id")) for r in refs),
        "with_en_synopsis": sum(bool(r.get("en_synopsis")) for r in refs),
        "with_zh_synopsis": sum(bool(r.get("zh_synopsis")) for r in refs),
        "english_url_hosts": dict(Counter(urlparse(r.get("en_url") or "").hostname or "missing" for r in refs)),
        "role": "mapping_reference_not_additional_official_or_generated_records"}
    input_unchanged = all(file_sha(root / p) == h for p, h in before.items())
    if not input_unchanged:
        raise ValueError("Inputs changed during inventory creation")
    manifest = {"version": "platform-reward-data-inventory-v1", "created_at": datetime.now(timezone.utc).isoformat(),
                "script_sha256": file_sha(Path(__file__)),
                "platforms": platform_summary, "official_total_works": len(official),
                "qwen_original_runs": len(runs), "qwen_total_candidates": len(candidates),
                "qwen_statuses": dict(Counter(r["status"] for r in runs)),
                "mapping_reference": reference_summary, "input_sha256": before,
                "input_files_unchanged": input_unchanged, "candidates_regenerated": False,
                "training_executed": False, "new_training_pairs_exported": False,
                "limitations": ["Cache verification does not certify semantic completeness",
                                "Frozen exclusion is exact normalized title/alias only; series review remains",
                                "Existing generator exclusions are retained, not promoted",
                                "Generated candidates have no newly assigned preference labels",
                                "Use repaired official synopsis; retain original context for generation provenance"],
                "output_sha256": {str(p.relative_to(out)): file_sha(p) for p in sorted(out.rglob("*")) if p.is_file()}}
    (out / "USAGE.txt").write_text(
        "本目录是简介修复与来源整理版本，不是可直接训练的数据发布。\n"
        "official/webnovel.jsonl 是 120 部目标平台官方作品；其他 official 文件按平台保存。\n"
        "使用 official/*.jsonl 的 synopsis 作为当前简介；synopsis_audit 保留旧简介和修复证据。\n"
        "generated/qwen_title_candidates.jsonl 只有模型候选标题，source_platform 表示作品平台，generator 表示模型。\n"
        "generated/qwen_original_runs.jsonl 保留生成时真实上下文，不能把它当作当前修复后的简介。\n"
        "work_registry.jsonl 通过 work_id 关联上述来源，列出旧 split 与待复核状态。\n"
        "review/synopsis_review.jsonl 需人工检查；无复核标记也不表示语义完整性已经确认。\n"
        "简介变化后的 Qwen 候选标记 requires_reassessment_after_synopsis_change；不得声称已重新生成。\n"
        "保留旧排除状态；冻结标题重合、别名和系列关系应在正式数据发布前继续检查。\n"
        "不要混合旧训练文件与本目录重新随机分割，不要将映射库数量算作新增平台作品数量。\n",
        encoding="utf-8")
    manifest["output_sha256"]["USAGE.txt"] = file_sha(out / "USAGE.txt")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build(ROOT, args.output_dir)
    print(json.dumps({"official_total_works": result["official_total_works"],
                      "qwen_total_candidates": result["qwen_total_candidates"],
                      "platforms": result["platforms"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
