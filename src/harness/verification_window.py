"""Resolve the per-view limits for an Agentic follow-up observation window."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


CAMERA_VIEWS = ("overall", "wrist")


@dataclass(frozen=True)
class VerificationWindow:
    """Limits for each view, including the final observation."""

    overall: int
    wrist: int
    interval: int

    def __post_init__(self) -> None:
        if self.overall < 1:
            raise ValueError("overall history size must be at least 1 for the live grounding view")
        if self.wrist < 0:
            raise ValueError("wrist history size must be non-negative")
        if self.interval < 1:
            raise ValueError("verification interval must be positive")

    @classmethod
    def from_task_config(
        cls,
        verification: Mapping[str, Any],
        *,
        overall_override: int | None = None,
        wrist_override: int | None = None,
    ) -> VerificationWindow:
        configured = verification.get("history_sizes", {})
        if not isinstance(configured, Mapping) or set(configured) - set(CAMERA_VIEWS):
            raise ValueError("verification.history_sizes may contain only overall and wrist")
        for view, size in configured.items():
            if type(size) is not int or size < (1 if view == "overall" else 0):
                raise ValueError(f"invalid verification.history_sizes.{view}: {size!r}")
        default = int(verification["k"])
        wrist_default = default if "wrist" in verification.get("views", ["overall"]) else 0
        return cls(
            overall=configured.get("overall", default) if overall_override is None else overall_override,
            wrist=configured.get("wrist", wrist_default) if wrist_override is None else wrist_override,
            interval=int(verification["interval"]),
        )

    @property
    def capacity(self) -> int:
        return max(self.overall, self.wrist)

    @property
    def enabled_views(self) -> tuple[str, ...]:
        return CAMERA_VIEWS if self.wrist else CAMERA_VIEWS[:1]

    def views_by_timepoint(self, sample_count: int) -> list[tuple[str, ...]]:
        """Select each view's newest samples while keeping their shared chronology."""

        if not 0 <= sample_count <= self.capacity:
            raise ValueError("sample count exceeds verification window capacity")
        return [
            tuple(
                view for view, limit in zip(CAMERA_VIEWS, (self.overall, self.wrist), strict=True)
                if remaining <= limit
            )
            for remaining in range(sample_count, 0, -1)
        ]

    def prompt_parameters(self, verification: Mapping[str, Any]) -> dict[str, Any]:
        return {
            **verification,
            "k": self.capacity,
            "views": list(self.enabled_views),
            "history_sizes": {"overall": self.overall, "wrist": self.wrist},
        }
