"""Serve the trained Skywork Pairwise RM on the GPU host."""
from __future__ import annotations

import math
import os
from contextlib import asynccontextmanager
from threading import Lock

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .rm_prompts import PROMPT_VERSION, RULES, build_prompt

MODEL_ID = "skywork-4b-pairwise-v3-20261204"


class Context(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_title: str = Field(min_length=1, max_length=512)
    source_language: str = Field(min_length=1, max_length=32)
    target_language: str = Field(min_length=1, max_length=32)
    genre: str = Field(min_length=1, max_length=256)
    synopsis: str = Field(min_length=1, max_length=16384)


class CandidateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate_id: str = Field(min_length=1, max_length=128)
    title: str = Field(min_length=1, max_length=512)


class RewardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    context: Context
    candidates: list[CandidateInput] = Field(min_length=1, max_length=24)
    dimensions: list[str] = Field(min_length=1, max_length=7)

    @model_validator(mode="after")
    def validate_pool(self):
        if len({item.candidate_id for item in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate candidate ID")
        if len(set(self.dimensions)) != len(self.dimensions) or not set(self.dimensions) <= RULES.keys():
            raise ValueError("unsupported or duplicate dimension")
        return self


class SkyworkReward:
    def __init__(self) -> None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        base_path = os.environ["SKYWORK"]
        self.tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        base, info = AutoModelForSequenceClassification.from_pretrained(
            base_path, local_files_only=True, torch_dtype=torch.bfloat16,
            device_map={"": 0}, attn_implementation="sdpa", output_loading_info=True,
            num_labels=1,
        )
        if "score.weight" in info["missing_keys"]:
            raise RuntimeError("Skywork reward head is missing")
        base.config.pad_token_id = self.tokenizer.pad_token_id
        base.config.use_cache = False
        self.model = PeftModel.from_pretrained(base, os.environ["SKYWORK_PAIR_ADAPTER"]).eval()
        self.torch = torch

    def score(self, request: RewardRequest) -> dict[str, dict[str, float]]:
        context = request.context.model_dump()
        sequences = []
        for dim in request.dimensions:
            prompt = build_prompt(dim, context)
            for candidate in request.candidates:
                ids = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt},
                     {"role": "assistant", "content": candidate.title}],
                    tokenize=True, return_dict=False,
                )
                if len(ids) > 2048 or ids[-1] == self.tokenizer.pad_token_id:
                    raise HTTPException(422, "The tokenized input exceeds the model limit or ends in padding")
                sequences.append((dim, candidate.candidate_id, ids))

        rewards: dict[str, dict[str, float]] = {item.candidate_id: {} for item in request.candidates}
        # Bucket by length to reduce padding while keeping GPU memory bounded.
        sequences.sort(key=lambda item: len(item[2]))
        with self.torch.inference_mode():
            for start in range(0, len(sequences), 8):
                chunk = sequences[start:start + 8]
                inputs = self.tokenizer.pad(
                    {"input_ids": [item[2] for item in chunk]}, padding=True, return_tensors="pt"
                ).to("cuda")
                values = self.model(**inputs).logits.float().flatten().tolist()
                for (dim, candidate_id, _), value in zip(chunk, values, strict=True):
                    if not math.isfinite(value):
                        raise RuntimeError("Skywork returned a non-finite reward")
                    rewards[candidate_id][dim] = value
        return rewards


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.reward_model = SkyworkReward()
    yield


app = FastAPI(title="Skywork v3 reward API", lifespan=lifespan)
gpu_lock = Lock()


@app.get("/readyz")
def readyz():
    return {"status": "ready", "model_id": MODEL_ID, "prompt_version": PROMPT_VERSION}


@app.post("/v1/rewards")
def rewards(request: RewardRequest):
    if not gpu_lock.acquire(blocking=False):
        raise HTTPException(503, "GPU is scoring another candidate pool")
    try:
        scores = app.state.reward_model.score(request)
    finally:
        gpu_lock.release()
    return {"model_id": MODEL_ID, "prompt_version": PROMPT_VERSION, "rewards": scores}
