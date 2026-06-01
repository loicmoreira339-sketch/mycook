"""Core types for reusable agent skills."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class SkillConfig:
    name: str
    description: str
    trigger_intents: list[str] = field(default_factory=list)
    trigger_keywords: list[str] = field(default_factory=list)
    content: str = ""
    priority: int = 100
    enabled: bool = True
