"""HTTP client for the Skywork reward service."""
from __future__ import annotations

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..config.reward_config import RewardConfig
from ..domain.errors import ProviderError, ValidationError


class RewardClient:
    def __init__(self, config: RewardConfig) -> None:
        self.config = config

    def request(self, path: str, payload: dict | None = None) -> dict:
        request = Request(
            self.config.base_url + path,
            data=None if payload is None else json.dumps(payload, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            timeout = min(self.config.timeout_seconds, 3) if payload is None else self.config.timeout_seconds
            with urlopen(request, timeout=timeout) as response:
                result = json.load(response, parse_int=float)
        except HTTPError as exc:
            if exc.code == 422:
                raise ValidationError("RM 拒绝了输入，请检查简介与候选长度。", code="RM_INPUT_REJECTED") from exc
            raise ProviderError("RM 服务请求失败。", code="RM_UNAVAILABLE") from exc
        except (URLError, OSError) as exc:
            raise ProviderError("RM 服务请求失败。", code="RM_UNAVAILABLE") from exc
        except (ValueError, RecursionError) as exc:
            raise ProviderError("RM 响应无效。", code="INVALID_RM_RESPONSE") from exc
        if not isinstance(result, dict):
            raise ProviderError("RM 响应无效。", code="INVALID_RM_RESPONSE")
        if result.get("model_id") != self.config.model_id:
            raise ProviderError("RM 服务模型与配置不匹配。", code="RM_MODEL_MISMATCH")
        if payload is None and result.get("status") != "ready":
            raise ProviderError("RM 服务尚未就绪。", code="RM_UNAVAILABLE")
        return result
