import copy
import json

import pytest
from scripts.train_platform_reward_baseline import audit, difference, fit, score, sha


def row(chosen, rejected, i, split="train"):
    return {"prompt": "Platform: tapread\nSynopsis: synthetic story\nTitle:",
            "chosen": chosen, "rejected": rejected,
            "metadata": {"platform": "tapread", "work_id": str(i), "group_id": str(i),
                         "pair_id": str(i), "split": split}}


def test_pairwise_learning_and_antisymmetry():
    train = [row("bright hero", "dull hero", i) for i in range(12)]
    dev = [row("bright warrior", "dull warrior", 20, "dev")]
    model, _ = fit(train, dev, "lexical", epochs=2)
    assert score(model, dev[0]["prompt"], "bright warrior") > score(model, dev[0]["prompt"], "dull warrior")
    swapped = dict(dev[0], chosen=dev[0]["rejected"], rejected=dev[0]["chosen"])
    assert difference(swapped, "lexical") == {k: -v for k, v in difference(dev[0], "lexical").items()}
    assert fit(train, dev, "lexical", epochs=2)[0] == model


def test_metadata_cannot_enter_features():
    original = row("one", "two", 1)
    altered = copy.deepcopy(original)
    altered["metadata"] = {"official_url": "secret", "label_source": "changed"}
    assert difference(original, "platform") == difference(altered, "platform")


def test_audit_rejects_leakage_and_tampering(tmp_path):
    def write(train, dev):
        for name, rows in (("train", train), ("dev", dev)):
            (tmp_path / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
        (tmp_path / "manifest.json").write_text(json.dumps({"output_hashes": {
            f"{s}.jsonl": sha(tmp_path / f"{s}.jsonl") for s in ("train", "dev")}}), encoding="utf-8")
    train = [row("one", "two", 1)]
    dev = [row("three", "four", 2, "dev")]
    write(train, dev)
    audit(tmp_path)
    dev[0]["metadata"]["group_id"] = "1"
    write(train, dev)
    with pytest.raises(ValueError, match="group_id overlap"):
        audit(tmp_path)
    dev[0]["metadata"]["group_id"] = "2"
    dev[0]["chosen"] = "ONE!"
    write(train, dev)
    with pytest.raises(ValueError, match="title overlap"):
        audit(tmp_path)
    (tmp_path / "train.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        audit(tmp_path)
