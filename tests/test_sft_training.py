import json

import pytest
from training.prepare_sft import export_sft, select_candidates
from training.train_sft import (
    CompletionCollator,
    check_no_leakage,
    encode_sft_example,
    load_sft_rows,
    parse_args,
)


def _make_work(work_id: str, group_id: str, split: str, candidates: list[tuple[str, str, str, dict]]):
    scores = {d: {} for d in ("F", "GM", "A", "N", "C1", "D1")}
    f_gate = {}
    cand_list = []
    for cid, title, gate, dim_map in candidates:
        cand_list.append({"candidate_id": cid, "title": title})
        f_gate[cid] = gate
        for d, val in dim_map.items():
            scores[d][cid] = {"score": val}
    return {
        "work_id": work_id,
        "group_id": group_id,
        "split": split,
        "context": {
            "source_title": "玩家凶猛",
            "source_language": "zh-CN",
            "target_language": "en-US",
            "genre": "诸天",
            "synopsis": "超越维度的真实游戏。",
        },
        "candidates": cand_list,
        "scores": scores,
        "F_gate": f_gate,
    }


def test_select_candidates_filters_gate_format_and_scores():
    work = _make_work(
        "w1",
        "g1",
        "train",
        [
            # High score but failed F_gate -> excluded
            ("t1", "Best Failed Gate", "excluded_critical", {"F": 9, "GM": 9, "A": 9, "N": 9, "C1": 9, "D1": 9}),
            # High score but bad format (quoted) -> excluded
            ("t2", '"Quoted Title"', "passed_F_gate", {"F": 9, "GM": 9, "A": 9, "N": 9, "C1": 9, "D1": 9}),
            # Valid passing top candidate
            ("t3", "The Multiverse Game", "passed_F_gate", {"F": 7, "GM": 8, "A": 8, "N": 9, "C1": 8, "D1": 8}),
            # Valid passing second candidate (lower score)
            ("t4", "Fierce Players", "passed_F_gate", {"F": 7, "GM": 6, "A": 6, "N": 8, "C1": 7, "D1": 7}),
            # Low F score -> excluded by min_f=6
            ("t5", "Low Faithfulness", "passed_F_gate", {"F": 4, "GM": 9, "A": 9, "N": 9, "C1": 9, "D1": 9}),
        ],
    )
    top1 = select_candidates(work, min_weighted=6.5, min_f=6.0, min_n=6.0, top_k=1)
    assert len(top1) == 1
    assert top1[0]["candidate_id"] == "t3"
    assert top1[0]["title"] == "The Multiverse Game"

    top2 = select_candidates(work, min_weighted=6.5, min_f=6.0, min_n=6.0, top_k=2)
    assert [c["candidate_id"] for c in top2] == ["t3", "t4"]


def test_export_sft_writes_manifest_and_detects_leakage(tmp_path):
    src = tmp_path / "works"
    src.mkdir()
    good_scores = {"F": 7, "GM": 8, "A": 8, "N": 8, "C1": 8, "D1": 8}
    w_train = _make_work("w1", "g1", "train", [("t1", "The Multiverse Game", "passed_F_gate", good_scores)])
    w_dev = _make_work("w2", "g2", "dev", [("t1", "Fierce Players", "passed_F_gate", good_scores)])
    (src / "train.jsonl").write_text(json.dumps(w_train, ensure_ascii=False) + "\n", encoding="utf8")
    (src / "dev.jsonl").write_text(json.dumps(w_dev, ensure_ascii=False) + "\n", encoding="utf8")

    out = tmp_path / "sft_out"
    manifest = export_sft(src, out, directions=["default"])
    assert manifest["splits"]["train"]["kept_works"] == 1
    assert manifest["splits"]["dev"]["kept_works"] == 1
    assert (out / "manifest.json").exists()
    train_rows = load_sft_rows(out / "train.jsonl", expected_split="train")
    dev_rows = load_sft_rows(out / "dev.jsonl", expected_split="dev")
    assert train_rows[0]["target"] == "The Multiverse Game"
    assert train_rows[0]["chat_template_kwargs"] == {"enable_thinking": False}
    check_no_leakage(train_rows, dev_rows)

    # Leakage on group_id must fail
    w_leak = _make_work("w3", "g1", "dev", [("t1", "Leaked Title", "passed_F_gate", good_scores)])
    (src / "dev.jsonl").write_text(json.dumps(w_leak, ensure_ascii=False) + "\n", encoding="utf8")
    with pytest.raises(ValueError, match="leakage"):
        export_sft(src, tmp_path / "sft_leak", directions=["default"])


class FakeTokenizer:
    eos_token_id = 99
    pad_token_id = 0

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kwargs):
        assert add_generation_prompt is True
        assert kwargs.get("enable_thinking") is False
        # Return deterministic token ids proportional to user content length
        content = messages[-1]["content"]
        return [10, 11, 12] + [20] * len(content)

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [30 + i for i in range(len(text.split()))]


def test_encode_sft_example_masks_prompt_and_appends_eos():
    tok = FakeTokenizer()
    row = {
        "work_id": "w1",
        "prompt": [{"role": "system", "content": "sys"}, {"role": "user", "content": "abc"}],
        "target": "Fierce Players",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    item, err, prompt_len = encode_sft_example(row, tok, max_prompt_length=32, max_completion_length=16)
    assert err is None
    assert prompt_len == 6  # [10, 11, 12, 20, 20, 20]
    assert item["input_ids"] == [10, 11, 12, 20, 20, 20, 30, 31, 99]
    assert item["labels"] == [-100, -100, -100, -100, -100, -100, 30, 31, 99]
    assert item["attention_mask"] == [1] * 9

    # Over-length prompt is dropped cleanly
    dropped, reason, _ = encode_sft_example(row, tok, max_prompt_length=4, max_completion_length=16)
    assert dropped is None and reason == "prompt_too_long"


def test_completion_collator_pads_right():
    pytest.importorskip("torch")
    collator = CompletionCollator(pad_token_id=0)
    batch = collator(
        [
            {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1], "labels": [-100, 2, 3]},
            {"input_ids": [4, 5], "attention_mask": [1, 1], "labels": [-100, 5]},
        ]
    )
    assert batch["input_ids"].tolist() == [[1, 2, 3], [4, 5, 0]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
    assert batch["labels"].tolist() == [[-100, 2, 3], [-100, 5, -100]]


def test_train_sft_args_smoke_and_validation():
    base = ["--train-data", "t.jsonl", "--model", "m", "--output", "o"]
    args = parse_args(base + ["--smoke"])
    assert (args.limit, args.dev_limit, args.max_steps, args.save_steps) == (8, 4, 2, 1)
    with pytest.raises(SystemExit):
        parse_args(base + ["--micro-batch", "0"])


def test_prepare_sft_sol_uses_genre_zh_excludes_eval_and_splits_by_work(tmp_path):
    from training.prepare_sft_sol import export_sol_sft

    batch = tmp_path / "batch_sol"
    works_dir = batch / "gpt-6.2-sol" / "works"
    reqs = []
    for idx in range(1, 5):
        wid = f"qidian:{idx}"
        reqs.append(
            {
                "source": {
                    "sample_id": wid,
                    "source_title": f"原名{idx}",
                    "source_language": "zh-CN",
                    "target_language": "en-US",
                    "genre": "Fantasy",
                    "genre_zh": "东方玄幻",
                    "synopsis": f"简介{idx}",
                }
            }
        )
        wdir = works_dir / f"{idx:02d}"
        wdir.mkdir(parents=True)
        cset = {
            "sample_id": wid,
            "candidates": [
                {
                    "candidate_id": f"c{idx}_1",
                    "ordinal": 1,
                    "strategy": "source_title",
                    "title": f"Canonical Title {idx}",
                    "provenance": {"coverage_slot": "short_canonical_translation"},
                },
                {
                    "candidate_id": f"c{idx}_2",
                    "ordinal": 1,
                    "strategy": "market_localized",
                    "title": f"Market Title {idx}",
                    "provenance": {"coverage_slot": "anchor_preserving_market_title"},
                },
                {
                    "candidate_id": f"c{idx}_bad",
                    "ordinal": 2,
                    "strategy": "source_title",
                    "title": "1. Invalid Numbered Title",
                    "provenance": {"coverage_slot": "controlled_market_localization"},
                },
            ],
        }
        (wdir / "candidate_set.json").write_text(json.dumps(cset, ensure_ascii=False), encoding="utf8")

    (batch / "requests-4.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in reqs) + "\n", encoding="utf8"
    )
    exclude = tmp_path / "exclude.jsonl"
    exclude.write_text(json.dumps({"work_id": "qidian:4"}) + "\n", encoding="utf8")

    out = tmp_path / "sol_out"
    manifest = export_sol_sft(
        [batch],
        out,
        slots=["short_canonical_translation", "anchor_preserving_market_title"],
        exclude_paths=[exclude],
        dev_ratio=0.34,
        seed=42,
    )
    assert manifest["excluded_work_count"] == 1
    train_rows = load_sft_rows(out / "train.jsonl", expected_split="train")
    dev_rows = load_sft_rows(out / "dev.jsonl", expected_split="dev")
    check_no_leakage(train_rows, dev_rows)
    assert all(r["work_id"] != "qidian:4" for r in train_rows + dev_rows)
    assert all(r["rm_context"]["genre"] == "东方玄幻" for r in train_rows + dev_rows)
    assert len(train_rows) + len(dev_rows) == 6

