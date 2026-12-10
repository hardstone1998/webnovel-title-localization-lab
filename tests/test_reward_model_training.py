import hashlib
import json

import pytest
from training.data import load_release, preference_metrics, training_weights
from training.train_rm import main


def write_release(folder, *, weak=False, overlapping_groups=False, rejected_validity="valid"):
    prompt = {"role": "user", "content": "Target platform: webnovel\nSynopsis: A lost city."}
    pair = {
        "chosen": [prompt, {"role": "assistant", "content": "City Beyond the Gate"}],
        "rejected": [prompt, {"role": "assistant", "content": "Seeking the Lost City"}],
    }
    hashes = {}
    for split in ("train", "dev"):
        meta = {
            "pair_id": f"{split}-pair", "work_id": f"{split}-work", "split": split,
            "group_id": "same-entity" if overlapping_groups else f"{split}-entity",
            "platform": "webnovel",
            "label_source": "weak_official_over_generated" if weak else "human_preference",
            "rubric_version": "v1", "human_reviewed": not weak, "reviewer": "reviewer",
            "evidence": "Captures the setting.", "chosen_validity": "valid",
            "rejected_validity": rejected_validity,
        }
        for name, row in ((f"{split}.jsonl", pair), (f"{split}.metadata.jsonl", meta)):
            raw = (json.dumps(row) + "\n").encode()
            (folder / name).write_bytes(raw)
            hashes[name] = hashlib.sha256(raw).hexdigest()
    (folder / "manifest.json").write_text(
        json.dumps({"output_hashes": hashes, "rubric_version": "v1"}), encoding="utf-8",
    )


def test_validate_human_release_without_model(tmp_path, capsys):
    write_release(tmp_path)
    main(["--data-dir", str(tmp_path), "--validate-only"])
    assert json.loads(capsys.readouterr().out)["splits"]["train"]["pairs"] == 1
    splits, _ = load_release(tmp_path)
    assert training_weights(splits["train"]) == [1.0]
    assert preference_metrics(splits["dev"], [0.0])["group_macro_accuracy"] == 0.5


def test_weak_release_requires_opt_in(tmp_path):
    write_release(tmp_path, weak=True)
    with pytest.raises(ValueError, match="--allow-weak-labels"):
        load_release(tmp_path)
    _, inventory = load_release(tmp_path, allow_weak=True)
    assert inventory["splits"]["dev"]["label_sources"] == {"weak_official_over_generated": 1}


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"overlapping_groups": True}, "cross-split group_id"),
        ({"rejected_validity": "uncertain"}, "incomplete human preference"),
    ],
)
def test_reject_group_leakage_and_uncertain_validity(tmp_path, options, message):
    write_release(tmp_path, **options)
    with pytest.raises(ValueError, match=message):
        load_release(tmp_path)


def test_reject_changed_input(tmp_path):
    write_release(tmp_path)
    with (tmp_path / "dev.jsonl").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="mismatched SHA256"):
        load_release(tmp_path)
