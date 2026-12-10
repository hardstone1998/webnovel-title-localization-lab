"""Group-relative title rewards from the frozen Skywork Pairwise RM.

Standard library only, so the module can be copied to the GPU host alongside
``train_grpo.py``. Each GRPO group is one prompt (work + direction) sampled G
times. Every sample keeps its own slot; identical titles are scored once and
mapped back. Format failures get ``FORMAT_PENALTY`` and do not take part in the
ranking. Valid titles earn, per dimension, 1 for each other valid sample they
beat and 0.5 for each tie, divided by the number of other valid samples; the
dimension scores are combined with fixed weights. A group whose RM call fails
returns ``None`` for every sample, which TRL turns into zero advantage.
"""
from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

MODEL_ID = "skywork-4b-pairwise-v3-20261204"
# Business weights from docs/project_status_and_grpo.md, first-round reward table.
DEFAULT_WEIGHTS = {"F": 10, "GM": 25, "A": 25, "N": 15, "C1": 10, "D1": 10, "C2": 5}
FORMAT_PENALTY = -1.0
SINGLE_VALID_REWARD = 0.5
MAX_RM_CANDIDATES = 24

_CJK = re.compile(r"[　-〿぀-ヿ㐀-䶿一-鿿가-힯＀-￯]")
_LETTER = re.compile(r"[A-Za-z]")
_LIST_PREFIX = re.compile(r"^(\d+[.)、:]|[-*•#>]|\(\d+\))\s*")
_LABEL_PREFIX = re.compile(r"^(english\s+)?(title|name)\s*[:：-]", re.IGNORECASE)
_QUOTES = "\"'“”‘’«»「」『』《》*_`"
MAX_TITLE_CHARS = 100
MAX_TITLE_WORDS = 14


def normalize_title(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).strip().split())


def check_format(text: str, truncated: bool = False) -> tuple[str | None, str | None]:
    """Return ``(title, None)`` for a valid completion or ``(None, reason)``."""
    if truncated:
        return None, "truncated"
    raw = text.strip()
    if "<think" in raw or "</think" in raw:
        return None, "thinking"
    if not raw:
        return None, "empty"
    if "\n" in raw:
        return None, "multiline"
    title = normalize_title(raw)
    if _CJK.search(title):
        return None, "cjk"
    if not _LETTER.search(title):
        return None, "no_letters"
    if _LIST_PREFIX.match(title):
        return None, "list_prefix"
    if _LABEL_PREFIX.match(title):
        return None, "label_prefix"
    if title[0] in _QUOTES and title[-1] in _QUOTES:
        return None, "quoted"
    if len(title) > MAX_TITLE_CHARS or len(title.split()) > MAX_TITLE_WORDS:
        return None, "too_long"
    return title, None


def rank_rewards(
    scores: list[dict[str, float]], weights: dict[str, float]
) -> tuple[list[float], list[dict[str, float]]]:
    """Weighted within-group win rate for each valid sample (one entry per slot)."""
    n = len(scores)
    if n == 0:
        return [], []
    if n == 1:
        return [SINGLE_VALID_REWARD], [{dim: SINGLE_VALID_REWARD for dim in weights}]
    total = sum(weights.values())
    ranks = [{} for _ in scores]
    for dim in weights:
        values = [row[dim] for row in scores]
        for i, value in enumerate(values):
            points = sum((value > other) + 0.5 * (value == other) for other in values) - 0.5
            ranks[i][dim] = points / (n - 1)
    rewards = [sum(weights[d] * r[d] for d in weights) / total for r in ranks]
    return rewards, ranks


class RewardServiceError(RuntimeError):
    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass
class RMClient:
    base_url: str = "http://127.0.0.1:8765"
    model_id: str = MODEL_ID
    timeout: float = 90.0
    busy_retries: int = 40
    busy_wait: float = 3.0
    error_retries: int = 3
    sleep: Callable[[float], None] = time.sleep

    def score(self, context: dict, titles: list[str], dims: list[str]) -> dict[str, dict[str, float]]:
        payload = json.dumps({
            "context": context,
            "candidates": [{"candidate_id": str(i), "title": t} for i, t in enumerate(titles)],
            "dimensions": dims,
        }, ensure_ascii=False).encode()
        busy = errors = 0
        while True:
            try:
                return self._validate(self._post(payload), len(titles), dims)
            except HTTPError as exc:
                if exc.code == 422:
                    raise RewardServiceError("rm_rejected_input", exc.read()[:300].decode(errors="replace"))
                if exc.code == 503 and busy < self.busy_retries:
                    busy += 1
                    self.sleep(min(self.busy_wait * busy, 30.0))
                    continue
                reason = "rm_busy" if exc.code == 503 else f"rm_http_{exc.code}"
                if exc.code == 503 or errors >= self.error_retries:
                    raise RewardServiceError(reason)
            except (URLError, OSError, ValueError) as exc:
                if errors >= self.error_retries:
                    raise RewardServiceError("rm_unavailable", repr(exc))
            errors += 1
            self.sleep(2.0 * errors)

    def _post(self, payload: bytes) -> dict:
        request = Request(self.base_url + "/v1/rewards", data=payload,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=self.timeout) as response:
            return json.load(response)

    def _validate(self, body: dict, n: int, dims: list[str]) -> dict[str, dict[str, float]]:
        if not isinstance(body, dict) or body.get("model_id") != self.model_id:
            raise RewardServiceError("rm_model_mismatch", str(body.get("model_id") if isinstance(body, dict) else body))
        rewards = body.get("rewards")
        ids = {str(i) for i in range(n)}
        if not isinstance(rewards, dict) or rewards.keys() != ids:
            raise RewardServiceError("rm_bad_response", "candidate ids")
        for row in rewards.values():
            if (not isinstance(row, dict) or set(row) != set(dims) or any(
                    isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in row.values())):
                raise RewardServiceError("rm_bad_response", "dimension values")
        return {k: {d: float(v) for d, v in row.items()} for k, row in rewards.items()}

    def ready(self) -> dict:
        with urlopen(self.base_url + "/readyz", timeout=10) as response:
            body = json.load(response)
        if body.get("model_id") != self.model_id or body.get("status") != "ready":
            raise RewardServiceError("rm_not_ready", json.dumps(body))
        return body


@dataclass
class GroupResult:
    rewards: list[float | None]
    records: list[dict]
    stats: dict


def score_group(
    context: dict,
    completions: list[str],
    client: RMClient,
    weights: dict[str, float],
    truncated: list[bool] | None = None,
) -> GroupResult:
    """Score one GRPO group. ``completions`` are the G raw samples of one prompt."""
    weights = {d: w for d, w in weights.items() if w > 0}
    dims = list(weights)
    truncated = truncated or [False] * len(completions)
    checked = [check_format(text, cut) for text, cut in zip(completions, truncated, strict=True)]
    valid = [i for i, (title, _) in enumerate(checked) if title is not None]
    unique = list(dict.fromkeys(checked[i][0] for i in valid))
    records = [{"sample": i, "completion": text, "title": title, "format_error": error,
                "rm": None, "dim_rank": None, "reward": None}
               for i, (text, (title, error)) in enumerate(zip(completions, checked))]
    stats = {"samples": len(completions), "valid": len(valid), "unique_valid": len(unique),
             "format_errors": len(completions) - len(valid), "rm_error": None}
    if len(unique) > MAX_RM_CANDIDATES:
        raise ValueError(f"num_generations must keep unique titles <= {MAX_RM_CANDIDATES}")

    raw = {}
    if unique:
        try:
            raw = client.score(context, unique, dims)
        except RewardServiceError as exc:
            stats["rm_error"] = exc.reason
            for record in records:
                record["rm_error"] = exc.reason
            return GroupResult([None] * len(completions), records, stats)

    by_title = {title: raw[str(i)] for i, title in enumerate(unique)}
    valid_rewards, valid_ranks = rank_rewards([by_title[checked[i][0]] for i in valid], weights)
    rewards: list[float | None] = [FORMAT_PENALTY] * len(completions)
    for slot, reward, rank in zip(valid, valid_rewards, valid_ranks):
        rewards[slot] = reward
        records[slot].update(rm=by_title[checked[slot][0]], dim_rank=rank)
    for record, reward in zip(records, rewards):
        record["reward"] = reward
    finite = [r for r in rewards if r is not None]
    mean = sum(finite) / len(finite)
    stats["reward_std"] = math.sqrt(sum((r - mean) ** 2 for r in finite) / len(finite))
    stats["zero_std"] = stats["reward_std"] == 0.0
    return GroupResult(rewards, records, stats)


@dataclass
class TitleReward:
    """TRL reward function. Batches must hold whole groups in sampler order."""

    client: RMClient
    num_generations: int
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    max_completion_length: int | None = None
    log_path: str | None = None
    counters: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.__name__ = "skywork_rank_reward"  # TRL logs rewards under this name

    def pop_counters(self) -> dict:
        """Summaries since the last call, for the trainer log."""
        c, self.counters = self.counters, {}
        groups, samples = c.get("groups", 0), c.get("samples", 0)
        if not groups:
            return {}
        return {
            "title/format_error_rate": c.get("format_errors", 0) / samples,
            "title/unique_valid_per_group": c.get("unique_valid", 0) / groups,
            "title/zero_std_group_rate": c.get("zero_std", 0) / groups,
            "title/rm_failed_groups": c.get("rm_failed", 0),
            "title/mean_title_chars": c.get("title_chars", 0) / max(c.get("valid", 0), 1),
        }

    def _count(self, result: GroupResult) -> None:
        s, c = result.stats, self.counters
        for key in ("samples", "valid", "unique_valid", "format_errors"):
            c[key] = c.get(key, 0) + s[key]
        c["groups"] = c.get("groups", 0) + 1
        c["rm_failed"] = c.get("rm_failed", 0) + bool(s["rm_error"])
        c["zero_std"] = c.get("zero_std", 0) + bool(s.get("zero_std"))
        c["title_chars"] = c.get("title_chars", 0) + sum(
            len(r["title"]) for r in result.records if r["title"])

    def __call__(self, prompts, completions, completion_ids=None, **kwargs):
        texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        if len(texts) % self.num_generations:
            raise ValueError("Reward batch is not a whole number of groups; use a single process.")
        cut = [False] * len(texts)
        if completion_ids is not None and self.max_completion_length:
            cut = [len(ids) >= self.max_completion_length for ids in completion_ids]
        state = kwargs.get("trainer_state")
        step = getattr(state, "global_step", None)
        out: list[float | None] = []
        lines = []
        for start in range(0, len(texts), self.num_generations):
            end = start + self.num_generations
            keys = {(kwargs["work_id"][i], kwargs["direction"][i]) for i in range(start, end)}
            if len(keys) != 1:
                raise ValueError(f"Group {start}:{end} mixes prompts {sorted(keys)}")
            (work_id, direction), = keys
            context = kwargs["rm_context"][start]
            context = json.loads(context) if isinstance(context, str) else context
            result = score_group(context, texts[start:end], self.client, self.weights, cut[start:end])
            self._count(result)
            out.extend(result.rewards)
            lines.append({"step": step, "work_id": work_id, "direction": direction,
                          "stats": result.stats, "samples": result.records})
        if self.log_path:
            with open(self.log_path, "a", encoding="utf8") as stream:
                stream.writelines(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)
        return out
