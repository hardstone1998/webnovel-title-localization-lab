import io
import json
from urllib.error import HTTPError

import pytest
from training.grpo_reward import (
    FORMAT_PENALTY,
    RewardServiceError,
    RMClient,
    TitleReward,
    check_format,
    rank_rewards,
    score_group,
)

CONTEXT = {"source_title": "原名", "source_language": "zh-CN", "target_language": "en-US",
           "genre": "奇幻", "synopsis": "简介"}
WEIGHTS = {"F": 1, "A": 3, "D2": 0}


class FakeClient:
    def __init__(self, table=None, error=None):
        self.table, self.error, self.calls = table or {}, error, []

    def score(self, context, titles, dims):
        self.calls.append((titles, dims))
        if self.error:
            raise RewardServiceError(self.error)
        return {str(i): {d: self.table.get(t, {}).get(d, 0.0) for d in dims} for i, t in enumerate(titles)}


@pytest.mark.parametrize("text,reason", [
    ("Fierce Players", None),
    ("  Fierce   Players \n", None),
    ("", "empty"),
    ("Fierce\nPlayers", "multiline"),
    ("玩家 Fierce", "cjk"),
    ("1. Fierce Players", "list_prefix"),
    ("- Fierce Players", "list_prefix"),
    ("Title: Fierce Players", "label_prefix"),
    ('"Fierce Players"', "quoted"),
    ("<think></think>Fierce", "thinking"),
    ("word " * 20, "too_long"),
    ("123", "no_letters"),
])
def test_check_format(text, reason):
    title, error = check_format(text)
    assert error == reason
    assert (title is None) == (reason is not None)


def test_truncated_is_format_error():
    assert check_format("Fierce Players", truncated=True) == (None, "truncated")


def test_rank_rewards_wins_ties_and_weights():
    scores = [{"F": 1.0, "A": 0.0}, {"F": 0.0, "A": 1.0}, {"F": 0.0, "A": 1.0}]
    rewards, ranks = rank_rewards(scores, {"F": 1, "A": 3})
    assert ranks[0] == {"F": 1.0, "A": 0.0}
    assert ranks[1] == {"F": 0.25, "A": 0.75}
    assert rewards == pytest.approx([0.25, 0.625, 0.625])
    assert rank_rewards([{"F": 9.0, "A": 9.0}], {"F": 1, "A": 3})[0] == [0.5]


def test_score_group_dedupes_penalises_format_and_skips_zero_weight():
    table = {"Good": {"F": 2.0, "A": 2.0}, "Bad": {"F": 1.0, "A": 1.0}}
    client = FakeClient(table)
    result = score_group(CONTEXT, ["Good", "Bad", "Good", "1. List"], client, WEIGHTS)
    assert client.calls == [(["Good", "Bad"], ["F", "A"])]
    assert result.rewards == [pytest.approx(0.75), 0.0, pytest.approx(0.75), FORMAT_PENALTY]
    assert result.records[3]["format_error"] == "list_prefix"
    assert result.records[0]["rm"] == {"F": 2.0, "A": 2.0}
    assert result.stats["unique_valid"] == 2 and not result.stats["zero_std"]


def test_score_group_all_invalid_or_identical_has_zero_std():
    assert score_group(CONTEXT, ["", ""], FakeClient(), WEIGHTS).stats["zero_std"]
    assert score_group(CONTEXT, ["Same", "Same"], FakeClient(), WEIGHTS).rewards == [0.5, 0.5]


def test_score_group_rm_failure_returns_none():
    result = score_group(CONTEXT, ["A title", "Another"], FakeClient(error="rm_busy"), WEIGHTS)
    assert result.rewards == [None, None] and result.stats["rm_error"] == "rm_busy"


def http_error(code):
    return HTTPError("http://x/v1/rewards", code, "err", {}, io.BytesIO(b"detail"))


def test_client_retries_busy_then_validates():
    client = RMClient(sleep=lambda _: None)
    responses = [http_error(503), http_error(503),
                 {"model_id": client.model_id, "rewards": {"0": {"F": 1, "A": 2.5}}}]

    def post(_payload):
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    client._post = post
    assert client.score(CONTEXT, ["T"], ["F", "A"]) == {"0": {"F": 1.0, "A": 2.5}}


@pytest.mark.parametrize("body,reason", [
    ({"model_id": "other", "rewards": {}}, "rm_model_mismatch"),
    ({"model_id": "skywork-4b-pairwise-v3-20261204", "rewards": {"0": {"F": float("nan")}}}, "rm_bad_response"),
    ({"model_id": "skywork-4b-pairwise-v3-20261204", "rewards": {"0": {}}}, "rm_bad_response"),
])
def test_client_rejects_bad_responses(body, reason):
    client = RMClient(sleep=lambda _: None)
    client._post = lambda _payload: body
    with pytest.raises(RewardServiceError) as exc:
        client.score(CONTEXT, ["T"], ["F"])
    assert exc.value.reason == reason


def test_client_422_and_exhausted_busy():
    client = RMClient(sleep=lambda _: None, busy_retries=1)

    def busy(_payload):
        raise http_error(503)

    client._post = busy
    with pytest.raises(RewardServiceError, match="rm_busy"):
        client.score(CONTEXT, ["T"], ["F"])

    def reject(_payload):
        raise http_error(422)

    client._post = reject
    with pytest.raises(RewardServiceError, match="rm_rejected_input"):
        client.score(CONTEXT, ["T"], ["F"])


def test_title_reward_groups_logs_and_counts(tmp_path):
    log = tmp_path / "rewards.jsonl"
    fn = TitleReward(FakeClient({"A b": {"F": 1.0, "A": 1.0}}), num_generations=2,
                     weights=WEIGHTS, max_completion_length=4, log_path=str(log))
    assert fn.__name__ == "skywork_rank_reward"
    kwargs = {"work_id": ["w1", "w1", "w2", "w2"], "direction": ["default"] * 4,
              "rm_context": [json.dumps(CONTEXT, ensure_ascii=False)] * 4}
    out = fn(["p"] * 4, [[{"role": "assistant", "content": c}] for c in ["A b", "C d", "A b", "C d"]],
             completion_ids=[[1], [1], [1], [1, 2, 3, 4]], **kwargs)
    assert out == [1.0, 0.0, 0.5, FORMAT_PENALTY]
    lines = [json.loads(line) for line in log.read_text(encoding="utf8").splitlines()]
    assert [line["work_id"] for line in lines] == ["w1", "w2"]
    assert lines[1]["samples"][1]["format_error"] == "truncated"
    counters = fn.pop_counters()
    assert counters["title/format_error_rate"] == 0.25 and fn.pop_counters() == {}


def test_title_reward_rejects_mixed_group():
    fn = TitleReward(FakeClient(), num_generations=2, weights=WEIGHTS)
    with pytest.raises(ValueError, match="mixes prompts"):
        fn(["p"] * 2, ["A", "B"], work_id=["w1", "w2"], direction=["default"] * 2,
           rm_context=[CONTEXT, CONTEXT])


def test_train_args_validation():
    from training.train_grpo import parse_args
    base = ["--data", "d", "--model", "m", "--output", "o"]
    args = parse_args(base + ["--smoke"])
    assert (args.limit, args.max_steps) == (8, 2)
    with pytest.raises(SystemExit):
        parse_args(base + ["--num-generations", "25"])
    with pytest.raises(SystemExit):
        parse_args(base + ["--micro-batch", "5"])
