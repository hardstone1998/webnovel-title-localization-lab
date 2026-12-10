"""Skywork v3 training prompts with an empty WebNovel reference package."""
from __future__ import annotations

import json
from typing import Any

PROMPT_VERSION = "skywork-v3-no-references-v1"
RULES = {
    "F": "语义忠实：核对原书名最重要的对象、关系或转折，简介用于核验。只在本维扣事实错误。",
    "GM": "题材与平台适配：结合给定参照判断类型、基调及平台命名形式。",
    "A": "读者吸引：假设标题的卖点成立，评价目标读者想点开的动机。",
    "N": "英文地道度：评价语法、搭配、词序、语域及读感。",
    "C1": "首读明确度：一遍阅读能否看清对象、动作及修饰指向。",
    "D1": "易记度：看过一次后复述标题的难易；语法错误本身不加减分。",
    "C2": "无冗余程度：只有能够删除且不改变对象、关系、限定、语气或读感的片段才扣分；残缺不扣分。",
}


def build_prompt(dimension: str, context: dict[str, str]) -> str:
    intro = "按以下维度评估一个英文书名，1 分最低，10 分最高。"
    data: dict[str, Any] = {}
    if dimension == "C2":
        intro = "按以下维度比较英文书名，越好越优先。"
    if dimension in {"F", "GM"}:
        data["context"] = context
    if dimension == "GM":
        data.update(references=[], platform="WebNovel", genre=context["genre"], platform_style=[])
    if dimension == "A":
        data["reader"] = "WebNovel " + context["genre"] + " 类作品的英语读者"
    text = f"{intro}\n{RULES[dimension]}"
    if data:
        text += "\n" + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return text
