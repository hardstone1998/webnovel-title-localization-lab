import json

import pytest
from app.prompts.single_title import single_title_prompt
from training.prepare_grpo import export, records

CONTEXT = {
    "source_title": "原名",
    "synopsis": "简介",
    "genre": "奇幻",
    "source_language": "zh-CN",
    "target_language": "en-US",
    "synopsis_language": "zh-CN",
}
WORK = {
    "work_id": "w",
    "group_id": "g",
    "split": "train",
    "context": CONTEXT,
    "candidates": ["hidden"],
}


@pytest.mark.parametrize(
    "direction,fields",
    [
        ("default", {"genre", "source_title", "synopsis"}),
        ("source_title", {"genre", "source_title"}),
        ("synopsis", {"genre", "synopsis"}),
        ("market_localized", {"genre", "source_title", "synopsis"}),
    ],
)
def test_visibility(direction, fields):
    (row,) = records(WORK, [direction])
    system, user = row["prompt"]
    assert "only the title on one line" in system["content"]
    assert json.loads(user["content"]) == {k: CONTEXT[k] for k in fields}
    assert row["rm_context"] == {k: v for k, v in CONTEXT.items() if k != "synopsis_language"}
    assert "hidden" not in str(row)
    assert not row["chat_template_kwargs"]["enable_thinking"]


def test_optional_direction():
    assert single_title_prompt(CONTEXT) != single_title_prompt(CONTEXT, "market_localized")
    with pytest.raises(ValueError):
        single_title_prompt(CONTEXT, "typo")


def test_split_leak(tmp_path):
    for split in ("train", "dev", "test"):
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(dict(WORK, split=split, work_id=split)))
    with pytest.raises(ValueError, match="split"):
        export(tmp_path, tmp_path / "out", ["default"])
