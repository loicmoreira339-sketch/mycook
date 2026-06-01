"""Formatting helpers for diet memory context."""

from __future__ import annotations

from typing import Any


class ContextFormatter:
    @staticmethod
    def format_today_summary(summary: dict[str, Any] | None) -> str:
        if not summary:
            return ""
        parts = [
            f"今日总热量: {round(summary.get('total_calories') or 0, 1)} kcal",
            f"蛋白质: {round(summary.get('total_protein') or 0, 1)} g",
            f"脂肪: {round(summary.get('total_fat') or 0, 1)} g",
            f"碳水: {round(summary.get('total_carbs') or 0, 1)} g",
        ]
        if summary.get("missing_meals"):
            parts.append(f"缺失餐次: {', '.join(summary['missing_meals'])}")
        if summary.get("summary_text"):
            parts.append(str(summary["summary_text"]))
        return "；".join(parts)

    @staticmethod
    def format_today_logs(logs: list[dict[str, Any]]) -> str:
        if not logs:
            return ""
        lines = []
        for log in logs:
            meal_type = log.get("meal_type") or "unknown"
            items = log.get("items") or []
            food_names = [item.get("food_name") or item.get("name") for item in items]
            lines.append(f"- {meal_type}: {', '.join([name for name in food_names if name])}")
        return "\n".join(lines)

    @staticmethod
    def format_week_plan(meals: list[dict[str, Any]]) -> str:
        if not meals:
            return ""
        lines = []
        for meal in meals[:12]:
            dishes = meal.get("dishes") or []
            dish_names = [dish.get("name") or dish.get("food_name") for dish in dishes]
            lines.append(
                f"- {meal.get('plan_date')} {meal.get('meal_type')}: {', '.join([name for name in dish_names if name])}"
            )
        return "\n".join(lines)

    @staticmethod
    def format_memory_events(events: list[dict[str, Any]]) -> str:
        if not events:
            return ""
        return "\n".join(
            f"- [{event.get('memory_type')}] {event.get('content')}"
            for event in events
        )

    @staticmethod
    def format_semantic_memories(items: list[dict[str, Any]]) -> str:
        if not items:
            return ""
        return "\n".join(f"- {item.get('content')}" for item in items)

    @staticmethod
    def format_trends(trends: list[dict[str, Any]]) -> str:
        if not trends:
            return ""
        lines = []
        for trend in trends[:3]:
            lines.append(
                f"- {trend.get('period_type')}: {trend.get('trend_summary') or trend.get('trend_flags')}"
            )
        return "\n".join(lines)


context_formatter = ContextFormatter()
