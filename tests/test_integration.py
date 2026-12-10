from __future__ import annotations

import json
import logging
from decimal import Decimal

import pytest
from app.cli import main
from app.config.pipeline_config import load_config
from app.domain.contracts import SourceRecord
from app.domain.errors import ProviderError
from app.llm.adapters import DeterministicAdapter, OllamaAdapter, OpenAICompatibleAdapter
from app.pipeline.orchestration import run_pipeline, run_pipeline_for_source
from app.pipeline.scoring import ScoringRequest
from app.utils.artifacts import atomic_write_json, read_json
from jsonschema import Draft202012Validator


class StubHTTPResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        return None

    def read(self) -> bytes:
        return self.payload


def test_deterministic_pipeline_writes_schema_valid_artifacts(
    project_root,
    tmp_path,
) -> None:
    outcome = run_pipeline(
        project_root / "data/examples/sample_title_case.json",
        project_root / "configs/title_selection.default.json",
        tmp_path,
    )
    candidate_data = read_json(outcome.candidate_path)
    ranking_data = read_json(outcome.ranking_path)
    candidate_schema = read_json(project_root / "data/schemas/candidate_set.schema.json")
    ranking_schema = read_json(project_root / "data/schemas/ranking_result.schema.json")
    Draft202012Validator(candidate_schema).validate(candidate_data)
    Draft202012Validator(ranking_schema).validate(ranking_data)
    assert len(candidate_data["candidates"]) == 24
    assert len(ranking_data["scores"]) == 24
    assert ranking_data["winner_candidate_id"]
    assert outcome.report_path.read_text(encoding="utf-8").startswith("# 英文剧名生成与评分报告")


def test_in_memory_pipeline_matches_the_deterministic_candidate_contract(project_root) -> None:
    source = SourceRecord.from_dict(
        read_json(project_root / "data/examples/sample_title_case.json")
    )
    config = load_config(project_root / "configs/title_selection.default.json")

    outcome = run_pipeline_for_source(
        source,
        config,
        model_adapter=DeterministicAdapter(),
    )

    assert len(outcome.candidate_set.candidates) == 24
    assert len(outcome.ranking.scores) == 24
    assert outcome.ranking.winner_candidate_id
    assert outcome.report


def test_cli_runs_offline(project_root, tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def fail_if_network_is_used(*args, **kwargs):
        raise AssertionError("deterministic adapter attempted network access")

    monkeypatch.setattr(
        "app.llm.adapters.urllib.request.urlopen",
        fail_if_network_is_used,
    )
    exit_code = main(
        [
            "--input",
            str(project_root / "data/examples/sample_title_case.json"),
            "--config",
            str(project_root / "configs/title_selection.default.json"),
            "--output-dir",
            str(tmp_path),
            "--adapter",
            "deterministic",
        ]
    )
    output = json.loads(capsys.readouterr().out)
    assert exit_code == 0
    assert output["outcome"] == "winner_selected"


def test_openai_compatible_provider_config_loads_without_a_credential_value(
    project_root,
    monkeypatch,
) -> None:
    monkeypatch.setenv("LLM_ADAPTER", "openai-compatible")
    monkeypatch.setenv("LLM_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("LLM_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "60")
    monkeypatch.setenv("LLM_MAX_TOKENS", "16000")
    config_path = project_root / "configs/title_selection.default.json"
    raw_config = read_json(config_path)
    config = load_config(config_path)

    assert config.provider == {
        "adapter": "openai-compatible",
        "model": "gpt-4.1-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "LLM_API_KEY",
        "timeout_seconds": 60,
        "max_tokens": 16000,
        "context_window": 8192,
        "scoring_batch_size": 1,
        "thinking": False,
    }
    assert "api_key" not in raw_config["provider"]
    assert "LLM_API_KEY" in config_path.read_text(encoding="utf-8")




def test_ollama_request_uses_native_generate_contract(monkeypatch) -> None:
    captured: dict[str, object] = {}
    envelope = {
        "response": json.dumps({"titles": ["A Local Title"]}),
        "thinking": "private reasoning",
        "done": True,
        "done_reason": "stop",
    }

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return StubHTTPResponse(envelope)

    monkeypatch.setattr("app.llm.adapters.urllib.request.urlopen", fake_urlopen)
    adapter = OllamaAdapter(
        {
            "model": "qwen3:8b",
            "base_url": "http://ollama.example:11434",
            "timeout_seconds": 45,
            "max_tokens": 12000,
            "thinking": False,
        }
    )

    value, metadata = adapter._request_json('只返回 JSON：{"titles":["..."]}。')

    request = captured["request"]
    body = json.loads(request.data.decode("utf-8"))
    assert request.full_url == "http://ollama.example:11434/api/generate"
    assert request.get_header("Authorization") is None
    assert body["model"] == "qwen3:8b"
    assert body["stream"] is False
    assert body["format"] == "json"
    assert body["think"] is False
    assert body["options"] == {"num_predict": 12000}
    assert captured["timeout"] == 45
    assert value == {"titles": ["A Local Title"]}
    assert metadata == {
        "adapter": "ollama",
        "base_url": "http://ollama.example:11434",
        "done_reason": "stop",
    }
def test_openai_compatible_request_uses_json_contract(
    project_root,
    tmp_path,
    monkeypatch,
) -> None:
    sentinel_key = "test-only-provider-secret"
    captured: dict[str, object] = {}
    envelope = {
        "id": "response-test",
        "choices": [
            {
                "message": {
                    "content": json.dumps({"titles": ["A Tested Title"]}),
                }
            }
        ],
    }

    def fake_urlopen(request, timeout):
        captured["request"] = request
        captured["timeout"] = timeout
        return StubHTTPResponse(envelope)

    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example/v1")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "45")
    monkeypatch.setenv("LLM_API_KEY", sentinel_key)
    config = load_config(project_root / "configs/title_selection.default.json")
    monkeypatch.setattr(
        "app.llm.adapters.urllib.request.urlopen",
        fake_urlopen,
    )

    value, metadata = OpenAICompatibleAdapter(config.provider)._request_json(
        '只返回 JSON：{"titles":["..."]}。'
    )

    request = captured["request"]
    body = json.loads(request.data.decode("utf-8"))
    assert request.full_url == "https://llm.example/v1/chat/completions"
    assert request.get_header("Authorization") == f"Bearer {sentinel_key}"
    assert body["model"] == "test-model"
    assert "json" in body["messages"][0]["content"].lower()
    assert body["response_format"] == {"type": "json_object"}
    assert "max_tokens" not in body
    assert captured["timeout"] == 45
    assert value == {"titles": ["A Tested Title"]}
    assert metadata == {
        "adapter": "openai-compatible",
        "response_id": "response-test",
        "base_url": "https://llm.example/v1",
    }

    representative_artifact = atomic_write_json(
        tmp_path / "provider_artifact.json",
        {
            "public_config": config.public_dict(),
            "provider_metadata": metadata,
        },
    )
    assert sentinel_key not in representative_artifact.read_text(encoding="utf-8")


def test_deepseek_scoring_request_uses_default_output_budget(monkeypatch) -> None:
    captured: dict[str, object] = {}
    envelope = {
        "id": "response-score",
        "choices": [{"message": {"content": json.dumps({"scores": []})}}],
    }

    def fake_urlopen(request, timeout):
        captured["request"] = request
        return StubHTTPResponse(envelope)

    monkeypatch.setenv("LLM_API_KEY", "test-only-provider-secret")
    monkeypatch.setattr("app.llm.adapters.urllib.request.urlopen", fake_urlopen)
    adapter = OpenAICompatibleAdapter(
        {
            "model": "deepseek-v4-flash",
            "base_url": "https://llm.example/v1",
            "api_key_env": "LLM_API_KEY",
        }
    )

    adapter.score(
        ScoringRequest(
            prompt='return {"scores": []}',
            candidates=(),
            weights={},
            permutation_seed=0,
        )
    )

    body = json.loads(captured["request"].data.decode("utf-8"))
    assert body["max_tokens"] == 16000


def test_deepseek_scoring_request_honors_explicit_output_budget(monkeypatch) -> None:
    captured: dict[str, object] = {}
    envelope = {
        "id": "response-score-custom",
        "choices": [{"message": {"content": json.dumps({"scores": []})}}],
    }

    def fake_urlopen(request, timeout):
        captured["request"] = request
        return StubHTTPResponse(envelope)

    monkeypatch.setenv("LLM_API_KEY", "test-only-provider-secret")
    monkeypatch.setattr("app.llm.adapters.urllib.request.urlopen", fake_urlopen)
    adapter = OpenAICompatibleAdapter(
        {
            "model": "deepseek-v4-flash",
            "base_url": "https://llm.example/v1",
            "api_key_env": "LLM_API_KEY",
            "max_tokens": 24000,
        }
    )

    adapter.score(
        ScoringRequest(
            prompt='return {"scores": []}',
            candidates=(),
            weights={},
            permutation_seed=0,
        )
    )

    body = json.loads(captured["request"].data.decode("utf-8"))
    assert body["max_tokens"] == 24000


def test_empty_provider_content_has_safe_completion_diagnostics(monkeypatch, caplog) -> None:
    envelope = {
        "id": "response-empty",
        "usage": {"completion_tokens": 17, "prompt_tokens": 31},
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": "", "reasoning_content": "private chain of thought"},
            }
        ],
    }

    monkeypatch.setenv("LLM_API_KEY", "test-only-provider-secret")
    monkeypatch.setattr(
        "app.llm.adapters.urllib.request.urlopen",
        lambda request, timeout: StubHTTPResponse(envelope),
    )
    adapter = OpenAICompatibleAdapter(
        {
            "model": "deepseek-v4-flash",
            "base_url": "https://llm.example/v1",
            "api_key_env": "LLM_API_KEY",
        }
    )

    caplog.set_level(logging.INFO, logger="app.llm.adapters")
    with pytest.raises(ProviderError) as error:
        adapter._request_json('return {"scores": []}')

    assert error.value.code == "PROVIDER_RESPONSE_EMPTY"
    assert error.value.details == {
        "response_id": "response-empty",
        "finish_reason": "length",
        "usage": {"completion_tokens": 17, "prompt_tokens": 31},
    }
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "provider_completion_received" in messages
    assert "finish_reason=length" in messages
    assert "reasoning_content_present=True" in messages
    assert "content_empty=True" in messages
    assert "private chain of thought" not in messages


def test_completion_diagnostics_never_log_model_or_reasoning_text(monkeypatch, caplog) -> None:
    envelope = {
        "id": "response-private-content",
        "usage": {"completion_tokens": 12},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({"titles": ["private model title"]}),
                    "reasoning_content": "private chain of thought",
                },
            }
        ],
    }

    monkeypatch.setenv("LLM_API_KEY", "test-only-provider-secret")
    monkeypatch.setattr(
        "app.llm.adapters.urllib.request.urlopen",
        lambda request, timeout: StubHTTPResponse(envelope),
    )
    adapter = OpenAICompatibleAdapter(
        {
            "model": "deepseek-v4-flash",
            "base_url": "https://llm.example/v1",
            "api_key_env": "LLM_API_KEY",
        }
    )

    caplog.set_level(logging.INFO, logger="app.llm.adapters")
    value, _ = adapter._request_json('return {"titles": ["..."]}')

    assert value == {"titles": ["private model title"]}
    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "reasoning_content_present=True" in messages
    assert "private model title" not in messages
    assert "private chain of thought" not in messages


def test_openai_compatible_missing_credential_writes_safe_error(
    project_root,
    tmp_path,
    monkeypatch,
) -> None:
    sentinel_key = "test-only-provider-secret"
    monkeypatch.setenv("LLM_ADAPTER", "openai-compatible")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def fail_if_network_is_used(*args, **kwargs):
        raise AssertionError("missing credential should fail before network access")

    monkeypatch.setattr(
        "app.llm.adapters.urllib.request.urlopen",
        fail_if_network_is_used,
    )

    with pytest.raises(ProviderError) as error:
        run_pipeline(
            project_root / "data/examples/sample_title_case.json",
            project_root / "configs/title_selection.default.json",
            tmp_path,
            adapter_name="openai-compatible",
        )

    error_payload = read_json(tmp_path / "run_error.json")
    serialized_error = json.dumps(error_payload, ensure_ascii=False)
    assert error.value.code == "PROVIDER_CREDENTIAL_MISSING"
    assert error_payload["code"] == "PROVIDER_CREDENTIAL_MISSING"
    assert error_payload["details"]["environment_variable"] == "LLM_API_KEY"
    assert sentinel_key not in serialized_error


def test_provider_adapter_requires_environment_credential(
    pipeline_config,
    monkeypatch,
) -> None:
    monkeypatch.delenv(pipeline_config.provider["api_key_env"], raising=False)
    adapter = OpenAICompatibleAdapter(pipeline_config.provider)
    with pytest.raises(ProviderError) as error:
        adapter._request_json("test")
    assert error.value.code == "PROVIDER_CREDENTIAL_MISSING"


@pytest.mark.parametrize("use_distinct_fidelity", [False, True])
def test_rm_scores_entire_pool_without_calling_llm_scoring(
    project_root, tmp_path, monkeypatch, use_distinct_fidelity,
):
    from app.llm import rm_client

    class GeneratorOnly(DeterministicAdapter):
        def score(self, request):
            pytest.fail("RM mode called the legacy LLM scorer")

    def score_pool(request, timeout):
        assert request.full_url.endswith("/v1/rewards")
        payload = json.loads(request.data)
        candidates = payload["candidates"]
        assert len(candidates) == 24
        assert set(payload["context"]) == {
            "source_title", "source_language", "target_language", "genre", "synopsis",
        }
        dimensions = payload["dimensions"]
        assert set(dimensions) == {"F", "GM", "A", "N", "C1", "D1", "C2"}
        rewards = {}
        for index, item in enumerate(candidates):
            scores = dict.fromkeys(dimensions, -20)
            if use_distinct_fidelity:
                scores.update(F=index, A=-index)
            else:
                scores["A"] = -1 if index == 0 else -2
            rewards[item["candidate_id"]] = scores
        return StubHTTPResponse({
            "model_id": "skywork-4b-pairwise-v3-20261204",
            "prompt_version": "test-no-references",
            "rewards": rewards,
        })

    monkeypatch.setattr(rm_client, "urlopen", score_pool)
    outcome = run_pipeline(
        project_root / "data/examples/sample_title_case.json",
        project_root / "configs/title_selection.default.json",
        tmp_path,
        model_adapter=GeneratorOnly(),
        reward_config_path=project_root / "configs/reward.skywork_v3.json",
    )
    winner = outcome.ranking.scores[0]
    assert len(outcome.ranking.scores) == 24
    if use_distinct_fidelity:
        expected = {item.candidate_id for item in outcome.candidate_set.candidates[5:]}
        assert set(outcome.ranking.ordered_candidate_ids) == expected
        assert outcome.ranking.winner_candidate_id == outcome.candidate_set.candidates[5].candidate_id
        # The winning A score is recalculated against the retained 19 candidates.
        assert winner.dimensions["A"].score == 100
        assert winner.dimensions["F"].score == 0
        excluded = [score for score in outcome.ranking.scores if not score.eligible]
        assert len(excluded) == 5
        assert all(score.authoritative_total is None for score in excluded)
        assert all(score.dimensions["F"].score < 20 for score in excluded)
    else:
        assert outcome.ranking.winner_candidate_id == outcome.candidate_set.candidates[0].candidate_id
        assert winner.authoritative_total == Decimal(550) / 9
        assert winner.dimensions["F"].score == 50
        assert all(score.eligible for score in outcome.ranking.scores)
    schema = read_json(project_root / "data/schemas/ranking_result.schema.json")
    Draft202012Validator(schema).validate(read_json(outcome.ranking_path))
