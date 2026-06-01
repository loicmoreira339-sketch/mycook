"""Token-budget-aware context packer."""

from __future__ import annotations

from typing import Any

from app.diet.memory.schemas import ContextSection, PackedContext


class ContextPacker:
    def __init__(self, default_budget: int = 6000) -> None:
        self.default_budget = default_budget

    @staticmethod
    def estimate_tokens(text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // 2)

    def pack(
        self,
        *,
        static_messages: list[dict[str, Any]],
        dynamic_sections: list[ContextSection],
        recent_messages: list[dict[str, Any]],
        current_message: str,
        budget: int | None = None,
    ) -> PackedContext:
        total_budget = budget or self.default_budget
        remaining = total_budget
        final_messages = list(static_messages)
        context_sources: list[dict[str, Any]] = []
        truncated_sections: list[str] = []
        packed_parts: list[str] = []

        for message in static_messages:
            remaining -= self.estimate_tokens(str(message.get("content") or ""))

        for section in sorted(dynamic_sections, key=lambda item: item.priority):
            section_tokens = self.estimate_tokens(section.text)
            if section_tokens > remaining and remaining > 0:
                allowed_chars = max(120, remaining * 2)
                trimmed = section.text[:allowed_chars]
                packed_parts.append(f"## {section.name}\n{trimmed}")
                context_sources.append(
                    {"type": section.source_type, "section": section.name, **section.metadata}
                )
                truncated_sections.append(section.name)
                remaining = 0
                break
            if section_tokens <= 0:
                continue
            packed_parts.append(f"## {section.name}\n{section.text}")
            context_sources.append(
                {"type": section.source_type, "section": section.name, **section.metadata}
            )
            remaining -= section_tokens

        for message in reversed(recent_messages):
            tokens = self.estimate_tokens(str(message.get("content") or ""))
            if tokens > remaining:
                truncated_sections.append("recent_messages")
                break
            final_messages.append(message)
            remaining -= tokens

        dynamic_text = "\n\n".join(packed_parts).strip()
        if dynamic_text:
            final_messages.append({"role": "system", "content": dynamic_text})
        final_messages.append({"role": "user", "content": current_message})

        token_estimate = total_budget - remaining + self.estimate_tokens(current_message)
        return PackedContext(
            final_messages=final_messages,
            packed_context_text=dynamic_text,
            context_sources=context_sources,
            truncated_sections=list(dict.fromkeys(truncated_sections)),
            token_estimate=token_estimate,
        )


context_packer = ContextPacker()
