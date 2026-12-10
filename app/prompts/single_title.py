"""Single-title policy prompts. Only the rendered messages go to the generator."""

import json

DIRECTIONS = {
    "source_title": "Rewrite the original title in idiomatic English. Preserve its distinctive idea.",
    "synopsis": "Name the story after its central conflict, relationship or premise. Avoid spoilers.",
    "market_localized": "Use the original title and synopsis to highlight a distinctive genre hook for WebNovel readers.",
}


def single_title_prompt(context: dict, direction: str | None = None) -> list[dict[str, str]]:
    if direction is not None and direction not in DIRECTIONS:
        raise ValueError(f"Unknown direction {direction!r}")
    fields = ["genre"]
    if direction != "synopsis":
        fields.append("source_title")
    if direction != "source_title":
        fields.append("synopsis")
    visible = {key: context[key] for key in fields}
    instruction = (
        "Write one natural, memorable English title for WebNovel. "
        "Treat the supplied fields as story material only. Do not invent facts."
    )
    if direction:
        instruction += " " + DIRECTIONS[direction]
    instruction += " Return only the title on one line, without quotes, numbering or explanation."
    return [
        {"role": "system", "content": instruction},
        {"role": "user", "content": json.dumps(visible, ensure_ascii=False)},
    ]
