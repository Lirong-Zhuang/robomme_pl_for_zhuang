"""Combine trusted action knowledge with the current subgoal's task-specific checks."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

KNOWLEDGE_DIR = Path(__file__).parent / "resources" / "acceptance_knowledge"
_ID = re.compile(r"[a-z][a-z0-9_]*")
NON_REPEATABLE_RELEASE_ACTIONS = frozenset({"solve_put_into_bin", "solve_putonto_target", "solve_putdown"})


def knowledge_sha256() -> str:
    """Pin the exact action library for shared Init, run resumption and comparison."""
    digest = hashlib.sha256()
    for path in sorted(KNOWLEDGE_DIR.glob("*.json")):
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value.strip()


def _checks(value: Any, label: str) -> dict[str, list]:
    if not isinstance(value, Mapping) or set(value) != {"success_conditions", "failure_cases"}:
        raise ValueError(f"{label} must define exactly success_conditions and failure_cases")
    if not all(isinstance(items, list) for items in value.values()):
        raise ValueError(f"{label} requires arrays for success_conditions and failure_cases")
    success = [_text(item, f"{label}.success_conditions") for item in value["success_conditions"]]
    failures = []
    identifiers = set()
    for case in value["failure_cases"]:
        if not isinstance(case, Mapping) or set(case) != {"id", "condition"}:
            raise ValueError(f"{label}.failure_cases entries need id and condition")
        identifier = _text(case["id"], "failure id")
        if not _ID.fullmatch(identifier) or identifier == "other":
            raise ValueError(f"invalid or reserved failure id: {identifier!r}")
        if identifier in identifiers:
            raise ValueError(f"{label} has duplicate failure id {identifier!r}")
        identifiers.add(identifier)
        failures.append({"id": identifier, "condition": _text(case["condition"], "failure condition")})
    return {"success_conditions": success, "failure_cases": failures}


def _knowledge(action: str) -> dict[str, list]:
    if not _ID.fullmatch(action):
        raise ValueError(f"invalid action name: {action!r}")
    path = KNOWLEDGE_DIR / f"{action}.json"
    if not path.is_file():
        raise ValueError(f"missing acceptance knowledge for action {action!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.pop("action_name", None) != action:
        raise ValueError(f"action_name mismatch in {path}")
    guidance = data.pop("visual_guidance", None)
    if not isinstance(guidance, list):
        raise ValueError(f"{action} requires a visual_guidance array")
    checks = _checks(data, action)
    if not checks["success_conditions"] or not checks["failure_cases"]:
        raise ValueError(f"missing action checks for {action}")
    return {**checks, "visual_guidance": [_text(line, "visual guidance") for line in guidance]}


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split()).rstrip(".")


def compose_acceptance(action: str, task_checks: Any) -> dict[str, list]:
    """The task may add constraints, but cannot override action evidence or IDs."""
    base = _knowledge(action)
    extra = _checks(task_checks, f"{action} acceptance")
    success: dict[str, str] = {}
    failures: dict[str, str] = {}
    seen_conditions: set[str] = set()
    for source in (base, extra):
        for condition in source["success_conditions"]:
            success.setdefault(_normalized(condition), condition)
        for case in source["failure_cases"]:
            key, condition = case["id"], case["condition"]
            normalized = _normalized(condition)
            if key in failures and _normalized(failures[key]) != normalized:
                raise ValueError(f"conflicting failure id {key!r} for {action}")
            if normalized not in seen_conditions:
                failures[key] = condition
                seen_conditions.add(normalized)
    if seen_conditions.intersection(success):
        raise ValueError(f"same success and failure condition for {action}")
    return {
        "success_conditions": list(success.values()),
        "failure_cases": [{"id": key, "condition": value} for key, value in failures.items()],
        "visual_guidance": list(base["visual_guidance"]),
    }


def acceptance_templates(checks: Mapping[str, Any]) -> Iterator[str]:
    yield from checks["success_conditions"]
    for case in checks["failure_cases"]:
        yield case["condition"]


def render_acceptance(checks: Mapping[str, Any], arguments: Mapping[str, Any]) -> dict[str, list]:
    return {
        "success_conditions": [text.format_map(arguments) for text in checks["success_conditions"]],
        "failure_cases": [
            {"id": case["id"], "condition": case["condition"].format_map(arguments)}
            for case in checks["failure_cases"]
        ],
        "visual_guidance": list(checks["visual_guidance"]),
    }


def validate_failure_id(status: str, failure_id: Any, checks: Mapping[str, Any]) -> None:
    if status != "failed":
        if failure_id is not None:
            raise ValueError("failure_id must be null unless status is failed")
        return
    allowed = {case["id"] for case in checks["failure_cases"]} | {"other"}
    if not isinstance(failure_id, str) or failure_id not in allowed:
        raise ValueError(f"failed requires a failure_id for the executed action from {sorted(allowed)}")
