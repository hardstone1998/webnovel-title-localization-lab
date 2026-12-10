"""Independent configuration for remote reward-model scoring."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from ..domain.contracts import RM_DIMENSIONS
from ..domain.errors import ValidationError
from .settings import load_project_dotenv


@dataclass(frozen=True)
class RewardConfig:
    base_url: str
    model_id: str
    timeout_seconds: int
    weights: dict[str, int]
    weight_version: str
    min_fidelity_percentile: int | None = None
    weight_total: int = 100


def load_reward_config(path: Path | None) -> RewardConfig | None:
    if path is None:
        return None
    load_project_dotenv()
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        base_url = os.getenv("RM_BASE_URL", data["base_url"]).rstrip("/")
        url = urlsplit(base_url)
        weights = data["weights"]
        timeout = data["timeout_seconds"]
        model_id = data["model_id"]
        weight_version = data["weight_version"]
        min_fidelity = data.get("min_fidelity_percentile")
        weight_total = data.get("weight_total", 100)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username is not None
            or url.query or url.fragment
            or (url.port is not None and url.port == 0)
            or not isinstance(weights, dict)
            or set(weights) != set(RM_DIMENSIONS)
            or any(type(value) is not int or value < 0 for value in weights.values())
            or type(weight_total) is not int
            or weight_total <= 0
            or sum(weights.values()) != weight_total
            or weights["D2"] != 0
            or (
                min_fidelity is not None
                and (
                    type(min_fidelity) is not int
                    or not 0 <= min_fidelity <= 100
                    or weights["F"] == 0
                )
            )
            or type(timeout) is not int or timeout < 1
            or not isinstance(model_id, str) or not model_id.strip()
            or not isinstance(weight_version, str) or not weight_version.strip()
        ):
            raise ValueError("invalid RM configuration")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValidationError(
            "无法读取 RM 配置，或配置内容无效。",
            code="INVALID_RM_CONFIGURATION",
            details={"path": str(path)},
        ) from exc
    return RewardConfig(base_url, model_id, timeout, weights, weight_version, min_fidelity, weight_total)
