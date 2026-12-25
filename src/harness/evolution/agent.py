"""Construct an offline review request without starting a model or simulator."""

import json
from pathlib import Path
from typing import Any


REFLECTION_PROMPT = Path(__file__).parent / "prompts" / "reflection.md"


def build_review_messages(context: dict[str, Any]) -> list[dict[str, str]]:
    # A recorded prompt may contain image markers. The preview has no attachments.
    content = json.dumps(context, ensure_ascii=False).replace("<image>", r"\u003cimage>")
    return [
        {"role": "system", "content": REFLECTION_PROMPT.read_text(encoding="utf-8").strip()},
        {"role": "user", "content": content},
    ]
